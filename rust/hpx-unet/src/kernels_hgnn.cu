
// ---------------------------------------------------------------------------
// Oriented HEALPix graph convolution (healpix-ai HealPixGraphConv, max
// aggregation): neighbourhood idx[N, M] (-1: padding, first then second order),
// per-edge weight ew(n, m, c) = rd[n, m] * sigmoid(oe[bin, c]) * sigmoid(he[hop, c]),
// message = Z[(b, idx), c] * ew with Z = lin_neigh(x), which is linear per
// source node, so it is computed once per node instead of once per edge.
// out = (S + max_m message) * nrm[n], with S = lin_self(x) stored in out on entry.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float sigm(float v) { return 1.f / (1.f + expf(-v)); }

__device__ __forceinline__ float hg_ew(const float* rd, const int* hop, const int* bin, const float* oe,
                                       const float* he, ll e, int c, int C) {
    float w = rd[e];
    if (oe) w *= sigm(oe[bin[e] * C + c]);
    if (he) w *= sigm(he[hop[e] * C + c]);
    return w;
}

extern "C" __global__ void hg_agg(const float* __restrict__ Z, const int* __restrict__ idx, const int* __restrict__ hop,
                                  const int* __restrict__ bin, const float* __restrict__ rd, const float* __restrict__ oe,
                                  const float* __restrict__ he, const float* __restrict__ nrm, float* out,
                                  unsigned char* __restrict__ am, int B, int N, int M, int C) {
    ll t = TID;
    if (t >= (ll)B * N * C) return;
    int c = (int)(t % C);
    ll r = t / C;
    int n = (int)(r % N);
    int b = (int)(r / N);
    float best = -INFINITY;
    int arg = 0;
    for (int m = 0; m < M; ++m) {
        ll e = (ll)n * M + m;
        int s = idx[e];
        if (s < 0) continue;
        float v = Z[((ll)b * N + s) * C + c] * hg_ew(rd, hop, bin, oe, he, e, c, C);
        if (v > best) {
            best = v;
            arg = m;
        }
    }
    if (best == -INFINITY) best = 0.f;
    out[t] = (out[t] + best) * nrm[n];
    am[t] = (unsigned char)arg;
}

// dst[r, c] = src[r, c] * nrm[r % N]
extern "C" __global__ void scale_rows(const float* __restrict__ src, const float* __restrict__ nrm, float* __restrict__ dst,
                                      ll R, int N, int C) {
    ll t = TID;
    if (t >= R * C) return;
    dst[t] = src[t] * nrm[(t / C) % N];
}

// dZ[(b, j), c] = sum over the edges (n, m) into j (transposed CSR) with
// am[(b, n), c] == m of G[(b, n), c] ew(n, m, c)
extern "C" __global__ void hg_back_dz(const float* __restrict__ G, const unsigned char* __restrict__ am,
                                      const int* __restrict__ tptr, const int* __restrict__ tn, const int* __restrict__ tm,
                                      const int* __restrict__ hop, const int* __restrict__ bin, const float* __restrict__ rd,
                                      const float* __restrict__ oe, const float* __restrict__ he, float* __restrict__ dZ,
                                      int B, int N, int M, int C) {
    ll t = TID;
    if (t >= (ll)B * N * C) return;
    int c = (int)(t % C);
    ll r = t / C;
    int j = (int)(r % N);
    int b = (int)(r / N);
    float acc = 0.f;
    for (int q = tptr[j]; q < tptr[j + 1]; ++q) {
        int n = tn[q], m = tm[q];
        ll rc = ((ll)b * N + n) * C + c;
        if (am[rc] == m) acc += G[rc] * hg_ew(rd, hop, bin, oe, he, (ll)n * M + m, c, C);
    }
    dZ[t] = acc;
}

// Embedding gradients, partial sums per chunk of rows (block = chunk, threads
// over the channels): slot bin (< nb) for the orientation embedding, slot
// nb + hop for the hop embedding.  part[chunk][nb + 3][C]
extern "C" __global__ void hg_back_emb(const float* __restrict__ G, const float* __restrict__ Z,
                                       const unsigned char* __restrict__ am, const int* __restrict__ idx,
                                       const int* __restrict__ hop, const int* __restrict__ bin, const float* __restrict__ rd,
                                       const float* __restrict__ oe, const float* __restrict__ he, float* __restrict__ part,
                                       ll R, int N, int M, int C, int nb, int chunk) {
    int ch = blockIdx.x;
    ll r0 = (ll)ch * chunk, r1 = min(R, r0 + chunk);
    int S = nb + 3;
    float* out = part + (ll)ch * S * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float acc[35];
        for (int s = 0; s < S; ++s) acc[s] = 0.f;
        for (ll r = r0; r < r1; ++r) {
            int n = (int)(r % N);
            ll b = r / N;
            ll rc = r * C + c;
            int m = am[rc];
            ll e = (ll)n * M + m;
            int src = idx[e];
            if (src < 0) continue;
            float so = oe ? sigm(oe[bin[e] * C + c]) : 1.f;
            float sh = he ? sigm(he[hop[e] * C + c]) : 1.f;
            float tv = G[rc] * Z[(b * N + src) * C + c] * rd[e] * so * sh;
            if (oe) acc[bin[e]] += tv * (1.f - so);
            if (he) acc[nb + hop[e]] += tv * (1.f - sh);
        }
        for (int s = 0; s < S; ++s) out[s * C + c] = acc[s];
    }
}

extern "C" __global__ void hg_emb_finish(const float* __restrict__ part, int nchunk, int nb, int C,
                                         float* __restrict__ grad_oe, float* __restrict__ grad_he) {
    ll t = TID;
    int S = nb + 3;
    if (t >= (ll)S * C) return;
    int s = (int)(t / C), c = (int)(t % C);
    double acc = 0.0;
    for (int ch = 0; ch < nchunk; ++ch) acc += part[((ll)ch * S + s) * C + c];
    if (s < nb) {
        if (grad_oe) grad_oe[s * C + c] = (float)acc;
    } else if (grad_he) {
        grad_he[(s - nb) * C + c] = (float)acc;
    }
}

// GELU (exact, erf): p = a (+ res); y = gelu(p)
extern "C" __global__ void gelu_fwd(const float* __restrict__ a, const float* __restrict__ res, float* __restrict__ p,
                                    float* __restrict__ y, ll n) {
    ll t = TID;
    if (t >= n) return;
    float v = a[t] + (res ? res[t] : 0.f);
    p[t] = v;
    y[t] = 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
}

// dp = dy * (derivative of gelu at p)
extern "C" __global__ void gelu_back(const float* __restrict__ dy, const float* __restrict__ p, float* __restrict__ dp, ll n) {
    ll t = TID;
    if (t >= n) return;
    float v = p[t];
    float cdf = 0.5f * (1.f + erff(v * 0.70710678118654752f));
    float pdf = 0.39894228040143268f * expf(-0.5f * v * v);
    dp[t] = dy[t] * (cdf + v * pdf);
}

// out = a + b
extern "C" __global__ void add2(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, ll n) {
    ll t = TID;
    if (t < n) out[t] = a[t] + b[t];
}

// sum of squares, partial per block of 256 (gradient clipping)
extern "C" __global__ void sumsq_partial(const float* __restrict__ g, ll n, float* __restrict__ part) {
    __shared__ float sh[256];
    float s = 0.f;
    for (ll i = (ll)blockIdx.x * 256 + threadIdx.x; i < n; i += (ll)gridDim.x * 256) s += g[i] * g[i];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) part[blockIdx.x] = sh[0];
}

// coef[0] = min(1, max_norm / (||g|| + 1e-6))   (torch.nn.utils.clip_grad_norm_)
extern "C" __global__ void clip_coef(const float* __restrict__ part, int n, float max_norm, float* __restrict__ coef) {
    __shared__ double sh[256];
    double s = 0.0;
    for (int i = threadIdx.x; i < n; i += 256) s += part[i];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double c = (double)max_norm / (sqrt(sh[0]) + 1e-6);
        coef[0] = (float)(c < 1.0 ? c : 1.0);
    }
}

// g *= coef[0]
extern "C" __global__ void scale_by(float* __restrict__ g, const float* __restrict__ coef, ll n) {
    ll t = TID;
    if (t < n) g[t] *= coef[0];
}
