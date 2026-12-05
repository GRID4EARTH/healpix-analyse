// CUDA kernels of hpx-unet, compiled at run time by NVRTC.
//
// Activations are channel-last, row-major [rows, C] with rows = (batch, cell):
// element (b, k, c) at ((b * K + k) * C + c).  Channel-last keeps every
// gather coalesced along the channels and makes each channel mixing one GEMM
// (cuBLAS) over all the rows of the batch.

typedef long long ll;

#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

#define TID ((ll)blockIdx.x * (ll)blockDim.x + (ll)threadIdx.x)

extern "C" __global__ void fill_f32(float* x, ll n, float v) {
    ll t = TID;
    if (t < n) x[t] = v;
}

// dst[r * ldd + c] = src[r * lds + c], c < C
extern "C" __global__ void copy_rows(const float* __restrict__ src, ll lds, float* __restrict__ dst, ll ldd, ll R, ll C) {
    ll t = TID;
    if (t >= R * C) return;
    ll r = t / C, c = t % C;
    dst[r * ldd + c] = src[r * lds + c];
}

// dst[i, e] = src[perm[off + i], e]: the samples of a batch (S values each)
extern "C" __global__ void gather_samples(const float* __restrict__ src, const int* __restrict__ perm, int off,
                                          float* __restrict__ dst, ll n, ll S) {
    ll t = TID;
    if (t >= n * S) return;
    ll i = t / S, e = t % S;
    dst[t] = src[(ll)perm[off + i] * S + e];
}

// ---------------------------------------------------------------------------
// Tap convolution (HEALPix gauge convolution and flat k x k convolution).
//
// The channel mixing runs first, shared by the G gauges (one GEMM):
//     Y[(b, j), p * Co + o] = sum_c x[(b, j), c] W[c, p * Co + o]
// then the stencil gathers it:
//     out[(b, k), g * Co + o] = sum_p sum_q w[p, q, g, k] Y[(b, idx[p, q, g, k]), p * Co + o]
// idx, w: [P, J, G, K] (J = 4 bilinear corners for HEALPix, 1 for the grid).
// ---------------------------------------------------------------------------
extern "C" __global__ void tap_gather(const float* __restrict__ Y, const int* __restrict__ idx,
                                      const float* __restrict__ w, float* __restrict__ out,
                                      int B, int K, int Kin, int P, int J, int G, int Co) {
    ll t = TID;
    ll total = (ll)B * K * G * Co;
    if (t >= total) return;
    int o = (int)(t % Co);
    ll r = t / Co;
    int g = (int)(r % G);
    r /= G;
    int k = (int)(r % K);
    int b = (int)(r / K);
    ll PC = (ll)P * Co;
    const float* Yb = Y + (ll)b * Kin * PC + o;
    float acc = 0.f;
    for (int p = 0; p < P; ++p) {
        const float* Yp = Yb + (ll)p * Co;
        for (int q = 0; q < J; ++q) {
            ll gi = (((ll)p * J + q) * G + g) * K + k;
            float wv = __ldg(w + gi);
            int s = __ldg(idx + gi);
            acc += wv * __ldg(Yp + (ll)s * PC);
        }
    }
    out[t] = acc;
}

// The same, 4 channels per thread (Co % 4 == 0): one load of the stencil
// entry for 4 channels and 128-bit loads of Y.
extern "C" __global__ void tap_gather4(const float* __restrict__ Y, const int* __restrict__ idx,
                                       const float* __restrict__ w, float* __restrict__ out,
                                       int B, int K, int Kin, int P, int J, int G, int Co) {
    ll t = TID;
    int C4 = Co >> 2;
    ll total = (ll)B * K * G * C4;
    if (t >= total) return;
    int o4 = (int)(t % C4);
    ll r = t / C4;
    int g = (int)(r % G);
    r /= G;
    int k = (int)(r % K);
    int b = (int)(r / K);
    ll PC = (ll)P * Co;
    const float* Yb = Y + (ll)b * Kin * PC + 4 * o4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) {
        const float* Yp = Yb + (ll)p * Co;
        for (int q = 0; q < J; ++q) {
            ll gi = (((ll)p * J + q) * G + g) * K + k;
            float wv = __ldg(w + gi);
            int s = __ldg(idx + gi);
            float4 v = __ldg(reinterpret_cast<const float4*>(Yp + (ll)s * PC));
            acc.x += wv * v.x;
            acc.y += wv * v.y;
            acc.z += wv * v.z;
            acc.w += wv * v.w;
        }
    }
    reinterpret_cast<float4*>(out)[t] = acc;
}

// Adjoint of the gather, 4 channels per thread (Co % 4 == 0).
extern "C" __global__ void tap_scatter4(const float* __restrict__ dOut, const int* __restrict__ rowptr,
                                        const int* __restrict__ col, const float* __restrict__ val,
                                        float* __restrict__ dY, int B, int K, int Kin, int P, int G, int Co) {
    ll t = TID;
    int C4 = Co >> 2;
    ll total = (ll)B * Kin * P * C4;
    if (t >= total) return;
    int o4 = (int)(t % C4);
    ll r = t / C4;
    int p = (int)(r % P);
    r /= P;
    int j = (int)(r % Kin);
    int b = (int)(r / Kin);
    int row = p * Kin + j;
    int e0 = __ldg(rowptr + row), e1 = __ldg(rowptr + row + 1);
    const float* db = dOut + (ll)b * K * G * Co + 4 * o4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int e = e0; e < e1; ++e) {
        float wv = __ldg(val + e);
        float4 v = __ldg(reinterpret_cast<const float4*>(db + (ll)__ldg(col + e) * Co));
        acc.x += wv * v.x;
        acc.y += wv * v.y;
        acc.z += wv * v.z;
        acc.w += wv * v.w;
    }
    reinterpret_cast<float4*>(dY)[t] = acc;
}

// Adjoint of the gather, on the transposed stencil (CSR, rows (p, j), columns
// k * G + g): dY[(b, j), p * Co + o] = sum_e val[e] dOut[(b, k_e), g_e * Co + o].
// No atomics: deterministic.
extern "C" __global__ void tap_scatter(const float* __restrict__ dOut, const int* __restrict__ rowptr,
                                       const int* __restrict__ col, const float* __restrict__ val,
                                       float* __restrict__ dY, int B, int K, int Kin, int P, int G, int Co) {
    ll t = TID;
    ll total = (ll)B * Kin * P * Co;
    if (t >= total) return;
    int o = (int)(t % Co);
    ll r = t / Co;
    int p = (int)(r % P);
    r /= P;
    int j = (int)(r % Kin);
    int b = (int)(r / Kin);
    int row = p * Kin + j;
    int e0 = __ldg(rowptr + row), e1 = __ldg(rowptr + row + 1);
    const float* db = dOut + (ll)b * K * G * Co + o;
    float acc = 0.f;
    for (int e = e0; e < e1; ++e) acc += __ldg(val + e) * __ldg(db + (ll)__ldg(col + e) * Co);
    dY[t] = acc;
}

// ---------------------------------------------------------------------------
// Fixed fan-in sparse operator (ELL): resampling Down (smooth) / Up, the GCN
// propagation, bilinear upsampling, HEALPix <-> grid.  Rows i of [No, Rw]:
//     y[(b, i), c] = beta * y + sum_q w[i, q] x[(b, idx[i, q]), c]   (idx < 0: padding)
// x, y with leading dimensions ldx, ldy (column blocks of wider tensors).
// ---------------------------------------------------------------------------
extern "C" __global__ void ell_gather(const float* __restrict__ x, const int* __restrict__ idx,
                                      const float* __restrict__ w, float* __restrict__ y,
                                      int B, int Ni, int No, int Rw, int C, int ldx, int ldy, float beta) {
    ll t = TID;
    ll total = (ll)B * No * C;
    if (t >= total) return;
    int c = (int)(t % C);
    ll r = t / C;
    int i = (int)(r % No);
    int b = (int)(r / No);
    const float* xb = x + (ll)b * Ni * ldx + c;
    const int* ir = idx + (ll)i * Rw;
    const float* wr = w + (ll)i * Rw;
    float acc = 0.f;
    for (int q = 0; q < Rw; ++q) {
        int s = __ldg(ir + q);
        if (s >= 0) acc += __ldg(wr + q) * __ldg(xb + (ll)s * ldx);
    }
    ll yi = ((ll)b * No + i) * ldy + c;
    y[yi] = beta == 0.f ? acc : beta * y[yi] + acc;
}

// Max over (up to) 4 children per output cell: child[No, 4] (-1: none).
// arg keeps the winning slot (first maximum on ties).
extern "C" __global__ void pool_max(const float* __restrict__ x, const int* __restrict__ child,
                                    float* __restrict__ y, unsigned char* __restrict__ arg,
                                    int B, int Ni, int No, int C) {
    ll t = TID;
    ll total = (ll)B * No * C;
    if (t >= total) return;
    int c = (int)(t % C);
    ll r = t / C;
    int i = (int)(r % No);
    int b = (int)(r / No);
    float best = -INFINITY;
    int a = 0;
    for (int q = 0; q < 4; ++q) {
        int s = child[i * 4 + q];
        if (s < 0) continue;
        float v = x[((ll)b * Ni + s) * C + c];
        if (v > best || (v != v && best == best)) {
            best = v;
            a = q;
        }
    }
    y[t] = best;
    arg[t] = (unsigned char)a;
}

// dx[child[arg]] += dy (each input cell has at most one parent: no race)
extern "C" __global__ void pool_max_back(const float* __restrict__ dy, const int* __restrict__ child,
                                         const unsigned char* __restrict__ arg, float* __restrict__ dx,
                                         int B, int Ni, int No, int C) {
    ll t = TID;
    ll total = (ll)B * No * C;
    if (t >= total) return;
    int c = (int)(t % C);
    ll r = t / C;
    int i = (int)(r % No);
    int b = (int)(r / No);
    int s = child[i * 4 + arg[t]];
    dx[((ll)b * Ni + s) * C + c] += dy[t];
}

// ---------------------------------------------------------------------------
// Per-channel partial sums over a chunk of rows (block (chunk, b), 256 threads).
// mode 0: (sum x, sum x^2)                          -> GroupNorm statistics
// The threads of a block are laid out as (row lane, channel) when C <= 256,
// so that consecutive threads read consecutive channels.
// ---------------------------------------------------------------------------
extern "C" __global__ void gn_partial(const float* __restrict__ x, float* __restrict__ part, int K, int C, int chunk) {
    int ch = blockIdx.x, b = blockIdx.y, nchunk = gridDim.x;
    int r0 = ch * chunk, r1 = min(K, r0 + chunk);
    __shared__ float ss[256], sq[256];
    int tid = threadIdx.x;
    const float* xb = x + (ll)b * K * C;
    float* out = part + ((ll)b * nchunk + ch) * C * 2;
    if (C <= 256) {
        int rpp = 256 / C, lr = tid / C, c = tid % C;
        float s = 0.f, q = 0.f;
        if (lr < rpp)
            for (int r = r0 + lr; r < r1; r += rpp) {
                float v = xb[(ll)r * C + c];
                s += v;
                q += v * v;
            }
        ss[tid] = s;
        sq[tid] = q;
        __syncthreads();
        if (tid < C) {
            float S = 0.f, Q = 0.f;
            for (int i = 0; i < rpp; ++i) {
                S += ss[i * C + tid];
                Q += sq[i * C + tid];
            }
            out[2 * tid] = S;
            out[2 * tid + 1] = Q;
        }
    } else {
        for (int c = tid; c < C; c += 256) {
            float s = 0.f, q = 0.f;
            for (int r = r0; r < r1; ++r) {
                float v = xb[(ll)r * C + c];
                s += v;
                q += v * v;
            }
            out[2 * c] = s;
            out[2 * c + 1] = q;
        }
    }
}

// mean, rstd per (b, group) from the partial sums (double accumulation)
extern "C" __global__ void gn_finalize(const float* __restrict__ part, float* __restrict__ mean, float* __restrict__ rstd,
                                       int B, int nchunk, int C, int G, int K, float eps) {
    ll t = TID;
    if (t >= (ll)B * G) return;
    int g = (int)(t % G), b = (int)(t / G);
    int Cg = C / G;
    double S = 0.0, Q = 0.0;
    for (int ch = 0; ch < nchunk; ++ch) {
        const float* p = part + ((ll)b * nchunk + ch) * C * 2;
        for (int c = g * Cg; c < (g + 1) * Cg; ++c) {
            S += (double)p[2 * c];
            Q += (double)p[2 * c + 1];
        }
    }
    double n = (double)K * Cg;
    double m = S / n;
    double var = Q / n - m * m;
    if (var < 0.0) var = 0.0;
    mean[t] = (float)m;
    rstd[t] = (float)(1.0 / sqrt(var + (double)eps));
}

// The same with one block of 256 threads per (b, group) (grid B * G).
extern "C" __global__ void gn_finalize_blk(const float* __restrict__ part, float* __restrict__ mean, float* __restrict__ rstd,
                                           int nchunk, int C, int G, int K, float eps) {
    __shared__ double sS[256], sQ[256];
    int bg = blockIdx.x;
    int g = bg % G, b = bg / G;
    int Cg = C / G;
    double S = 0.0, Q = 0.0;
    for (int i = threadIdx.x; i < nchunk * Cg; i += 256) {
        int ch = i / Cg, c = g * Cg + i % Cg;
        const float* p = part + ((ll)b * nchunk + ch) * C * 2;
        S += (double)p[2 * c];
        Q += (double)p[2 * c + 1];
    }
    sS[threadIdx.x] = S;
    sQ[threadIdx.x] = Q;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sS[threadIdx.x] += sS[threadIdx.x + s];
            sQ[threadIdx.x] += sQ[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double n = (double)K * Cg;
        double m = sS[0] / n;
        double var = sQ[0] / n - m * m;
        if (var < 0.0) var = 0.0;
        mean[bg] = (float)m;
        rstd[bg] = (float)(1.0 / sqrt(var + (double)eps));
    }
}

// y = relu((x - mean) * rstd * gamma + beta)
extern "C" __global__ void gn_apply_relu(const float* __restrict__ x, const float* __restrict__ gamma,
                                         const float* __restrict__ beta, const float* __restrict__ mean,
                                         const float* __restrict__ rstd, float* __restrict__ y,
                                         int B, int K, int C, int G, int relu) {
    ll t = TID;
    ll total = (ll)B * K * C;
    if (t >= total) return;
    int c = (int)(t % C);
    int b = (int)(t / ((ll)K * C));
    int g = c / (C / G);
    float v = (x[t] - mean[b * G + g]) * rstd[b * G + g] * gamma[c] + beta[c];
    y[t] = (relu == 0 || v > 0.f) ? v : 0.f;
}

// Backward partial sums per channel: s1 = sum dz, s2 = sum dz * xhat with
// dz = dy * (y > 0) (ReLU), xhat = (x - mean) * rstd.
extern "C" __global__ void gn_back_partial(const float* __restrict__ dy, const float* __restrict__ y,
                                           const float* __restrict__ x, const float* __restrict__ mean,
                                           const float* __restrict__ rstd, float* __restrict__ part,
                                           int K, int C, int G, int chunk, int relu) {
    int ch = blockIdx.x, b = blockIdx.y, nchunk = gridDim.x;
    int r0 = ch * chunk, r1 = min(K, r0 + chunk);
    __shared__ float ss[256], sq[256];
    int tid = threadIdx.x;
    ll base = (ll)b * K * C;
    float* out = part + ((ll)b * nchunk + ch) * C * 2;
    int Cg = C / G;
    if (C <= 256) {
        int rpp = 256 / C, lr = tid / C, c = tid % C;
        float m = mean[b * G + c / Cg], rs = rstd[b * G + c / Cg];
        float s = 0.f, q = 0.f;
        if (lr < rpp)
            for (int r = r0 + lr; r < r1; r += rpp) {
                ll e = base + (ll)r * C + c;
                float dz = (relu == 0 || y[e] > 0.f) ? dy[e] : 0.f;
                s += dz;
                q += dz * (x[e] - m) * rs;
            }
        ss[tid] = s;
        sq[tid] = q;
        __syncthreads();
        if (tid < C) {
            float S = 0.f, Q = 0.f;
            for (int i = 0; i < rpp; ++i) {
                S += ss[i * C + tid];
                Q += sq[i * C + tid];
            }
            out[2 * tid] = S;
            out[2 * tid + 1] = Q;
        }
    } else {
        for (int c = tid; c < C; c += 256) {
            float m = mean[b * G + c / Cg], rs = rstd[b * G + c / Cg];
            float s = 0.f, q = 0.f;
            for (int r = r0; r < r1; ++r) {
                ll e = base + (ll)r * C + c;
                float dz = (relu == 0 || y[e] > 0.f) ? dy[e] : 0.f;
                s += dz;
                q += dz * (x[e] - m) * rs;
            }
            out[2 * c] = s;
            out[2 * c + 1] = q;
        }
    }
}

// S[b, c, 0..2] = sum over the chunks
extern "C" __global__ void gn_back_reduce(const float* __restrict__ part, float* __restrict__ S, int B, int nchunk, int C) {
    ll t = TID;
    if (t >= (ll)B * C) return;
    int c = (int)(t % C), b = (int)(t / C);
    double s1 = 0.0, s2 = 0.0;
    for (int ch = 0; ch < nchunk; ++ch) {
        const float* p = part + ((ll)b * nchunk + ch) * C * 2;
        s1 += p[2 * c];
        s2 += p[2 * c + 1];
    }
    S[2 * t] = (float)s1;
    S[2 * t + 1] = (float)s2;
}

// threads [0, C): dgamma, dbeta (summed over the batch);
// threads [C, C + B*G): coef[b, g] = (sum gamma * s1, sum gamma * s2) over the group
extern "C" __global__ void gn_back_coef(const float* __restrict__ S, const float* __restrict__ gamma,
                                        float* __restrict__ dgamma, float* __restrict__ dbeta,
                                        float* __restrict__ coef, int B, int C, int G) {
    ll t = TID;
    if (t < C) {
        int c = (int)t;
        double s1 = 0.0, s2 = 0.0;
        for (int b = 0; b < B; ++b) {
            s1 += S[2 * ((ll)b * C + c)];
            s2 += S[2 * ((ll)b * C + c) + 1];
        }
        dbeta[c] = (float)s1;
        dgamma[c] = (float)s2;
        return;
    }
    t -= C;
    if (t >= (ll)B * G) return;
    int g = (int)(t % G), b = (int)(t / G);
    int Cg = C / G;
    double a = 0.0, bb = 0.0;
    for (int c = g * Cg; c < (g + 1) * Cg; ++c) {
        a += (double)gamma[c] * S[2 * ((ll)b * C + c)];
        bb += (double)gamma[c] * S[2 * ((ll)b * C + c) + 1];
    }
    coef[2 * t] = (float)a;
    coef[2 * t + 1] = (float)bb;
}

// dx = rstd * (dz * gamma - (A + xhat * Bc) / M), M = K * C / G.  dx may alias dy.
extern "C" __global__ void gn_back_apply(const float* dy, const float* __restrict__ y, const float* __restrict__ x,
                                         const float* __restrict__ gamma, const float* __restrict__ mean,
                                         const float* __restrict__ rstd, const float* __restrict__ coef,
                                         float* dx, int B, int K, int C, int G, int relu) {
    ll t = TID;
    ll total = (ll)B * K * C;
    if (t >= total) return;
    int c = (int)(t % C);
    int b = (int)(t / ((ll)K * C));
    int bg = b * G + c / (C / G);
    float M = (float)K * (float)(C / G);
    float rs = rstd[bg];
    float xh = (x[t] - mean[bg]) * rs;
    float dz = (relu == 0 || y[t] > 0.f) ? dy[t] : 0.f;
    dx[t] = rs * (dz * gamma[c] - (coef[2 * bg] + xh * coef[2 * bg + 1]) / M);
}

// ---------------------------------------------------------------------------
// Column sums over rows (bias gradients, GAT attention vectors):
// value(r, c) = A[r * C + c] * (S ? S[r * H + c / D] : 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void colsum_partial(const float* __restrict__ A, const float* __restrict__ S,
                                          float* __restrict__ part, ll R, int C, int H, int D, int chunk) {
    int ch = blockIdx.x;
    ll r0 = (ll)ch * chunk, r1 = min(R, r0 + chunk);
    __shared__ float ss[256];
    int tid = threadIdx.x;
    float* out = part + (ll)ch * C;
    if (C <= 256) {
        int rpp = 256 / C, lr = tid / C, c = tid % C;
        float s = 0.f;
        if (lr < rpp)
            for (ll r = r0 + lr; r < r1; r += rpp) {
                float v = A[r * C + c];
                if (S) v *= S[r * H + c / D];
                s += v;
            }
        ss[tid] = s;
        __syncthreads();
        if (tid < C) {
            float S2 = 0.f;
            for (int i = 0; i < rpp; ++i) S2 += ss[i * C + tid];
            out[tid] = S2;
        }
    } else {
        for (int c = tid; c < C; c += 256) {
            float s = 0.f;
            for (ll r = r0; r < r1; ++r) {
                float v = A[r * C + c];
                if (S) v *= S[r * H + c / D];
                s += v;
            }
            out[c] = s;
        }
    }
}

extern "C" __global__ void colsum_finish(const float* __restrict__ part, float* __restrict__ out, int nchunk, int C, int accumulate) {
    ll t = TID;
    if (t >= C) return;
    double s = 0.0;
    for (int ch = 0; ch < nchunk; ++ch) s += part[(ll)ch * C + t];
    out[t] = (accumulate ? out[t] : 0.f) + (float)s;
}

// y[r * ldy + c] += b[c]
extern "C" __global__ void add_bias(float* __restrict__ y, const float* __restrict__ b, ll R, int C, int ldy) {
    ll t = TID;
    if (t >= R * C) return;
    ll r = t / C;
    int c = (int)(t % C);
    y[r * ldy + c] += b[c];
}

// dst += alpha * src
extern "C" __global__ void add_into(float* __restrict__ dst, const float* __restrict__ src, ll n, float alpha) {
    ll t = TID;
    if (t < n) dst[t] += alpha * src[t];
}

// y[r * ldy] += alpha * x[r * ldx + cx]   (one column)
extern "C" __global__ void axpy_col(float* __restrict__ y, int ldy, const float* __restrict__ x, int ldx, int cx, ll R, float alpha) {
    ll t = TID;
    if (t < R) y[t * ldy] += alpha * x[t * ldx + cx];
}

// ---------------------------------------------------------------------------
// Graph attention (HealPixGAT) on the 9-slot neighbourhood idx[N, 9]; slot k
// of cell n is valid when k == 0 or idx[n, k] != n.  wh [B*N, H*D].
// ---------------------------------------------------------------------------
extern "C" __global__ void gat_scores(const float* __restrict__ wh, const float* __restrict__ a_src,
                                      const float* __restrict__ a_dst, float* __restrict__ ss,
                                      float* __restrict__ sd, ll R, int H, int D) {
    ll t = TID;
    if (t >= R * H) return;
    int h = (int)(t % H);
    ll r = t / H;
    const float* w = wh + r * H * D + h * D;
    float s = 0.f, d = 0.f;
    for (int i = 0; i < D; ++i) {
        float v = w[i];
        s += v * a_src[h * D + i];
        d += v * a_dst[h * D + i];
    }
    ss[t] = s;
    sd[t] = d;
}

extern "C" __global__ void gat_softmax(const float* __restrict__ ss, const float* __restrict__ sd,
                                       const int* __restrict__ idx, float* __restrict__ alpha,
                                       int B, int N, int H, float slope) {
    ll t = TID;
    if (t >= (ll)B * N * H) return;
    int h = (int)(t % H);
    ll r = t / H;
    int n = (int)(r % N);
    int b = (int)(r / N);
    float e[9];
    float mx = -INFINITY;
    float dst = sd[t];
    for (int k = 0; k < 9; ++k) {
        int q = idx[n * 9 + k];
        bool valid = (k == 0) || (q != n);
        if (valid) {
            float z = ss[((ll)b * N + q) * H + h] + dst;
            float v = z > 0.f ? z : z * slope;
            e[k] = v;
            mx = fmaxf(mx, v);
        } else {
            e[k] = -INFINITY;
        }
    }
    float sum = 0.f;
    for (int k = 0; k < 9; ++k) {
        float v = e[k] == -INFINITY ? 0.f : expf(e[k] - mx);
        e[k] = v;
        sum += v;
    }
    for (int k = 0; k < 9; ++k) alpha[t * 9 + k] = e[k] / sum;
}

// out[(b, n), c] = sum_k alpha[(b, n), h, k] wh[(b, idx[n, k]), c] + bias[c], h = c / D
extern "C" __global__ void gat_agg(const float* __restrict__ wh, const float* __restrict__ alpha,
                                   const int* __restrict__ idx, const float* __restrict__ bias,
                                   float* __restrict__ out, int B, int N, int H, int D) {
    int HD = H * D;
    ll t = TID;
    if (t >= (ll)B * N * HD) return;
    int c = (int)(t % HD);
    ll r = t / HD;
    int n = (int)(r % N);
    int b = (int)(r / N);
    int h = c / D;
    const float* a = alpha + (r * H + h) * 9;
    float acc = 0.f;
    for (int k = 0; k < 9; ++k) acc += a[k] * wh[((ll)b * N + idx[n * 9 + k]) * HD + c];
    out[t] = acc + (bias ? bias[c] : 0.f);
}

// per (b, n, h): delta = g . out (without bias); dz_k = alpha_k (g . wh_q - delta) lrelu'(z_k);
// dsd = sum_k dz_k
extern "C" __global__ void gat_delta_dz(const float* __restrict__ g, const float* __restrict__ out,
                                        const float* __restrict__ bias, const float* __restrict__ wh,
                                        const float* __restrict__ ss, const float* __restrict__ sd,
                                        const float* __restrict__ alpha, const int* __restrict__ idx,
                                        float* __restrict__ dz, float* __restrict__ dsd,
                                        int B, int N, int H, int D, float slope) {
    ll t = TID;
    if (t >= (ll)B * N * H) return;
    int HD = H * D;
    int h = (int)(t % H);
    ll r = t / H;
    int n = (int)(r % N);
    int b = (int)(r / N);
    const float* gr = g + r * HD + h * D;
    const float* orow = out + r * HD + h * D;
    float delta = 0.f;
    for (int i = 0; i < D; ++i) delta += gr[i] * (orow[i] - (bias ? bias[h * D + i] : 0.f));
    float dst = sd[t];
    float tot = 0.f;
    for (int k = 0; k < 9; ++k) {
        int q = idx[n * 9 + k];
        bool valid = (k == 0) || (q != n);
        float v = 0.f;
        if (valid) {
            const float* wq = wh + ((ll)b * N + q) * HD + h * D;
            float da = 0.f;
            for (int i = 0; i < D; ++i) da += gr[i] * wq[i];
            float z = ss[((ll)b * N + q) * H + h] + dst;
            v = alpha[t * 9 + k] * (da - delta) * (z > 0.f ? 1.f : slope);
        }
        dz[t * 9 + k] = v;
        tot += v;
    }
    dsd[t] = tot;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// gat_scores with one warp per (row, head): lanes over the head channels.
extern "C" __global__ void gat_scores_w(const float* __restrict__ wh, const float* __restrict__ a_src,
                                        const float* __restrict__ a_dst, float* __restrict__ ss,
                                        float* __restrict__ sd, ll R, int H, int D) {
    ll t = TID;
    ll wid = t >> 5;
    int lane = (int)(t & 31);
    if (wid >= R * H) return;
    int h = (int)(wid % H);
    ll r = wid / H;
    const float* w = wh + r * H * D + h * D;
    float s = 0.f, d = 0.f;
    for (int i = lane; i < D; i += 32) {
        float v = w[i];
        s += v * a_src[h * D + i];
        d += v * a_dst[h * D + i];
    }
    s = warp_sum(s);
    d = warp_sum(d);
    if (lane == 0) {
        ss[wid] = s;
        sd[wid] = d;
    }
}

// gat_delta_dz with one warp per (b, n, h): coalesced reads of the rows of g, out, wh.
extern "C" __global__ void gat_delta_dz_w(const float* __restrict__ g, const float* __restrict__ out,
                                          const float* __restrict__ bias, const float* __restrict__ wh,
                                          const float* __restrict__ ss, const float* __restrict__ sd,
                                          const float* __restrict__ alpha, const int* __restrict__ idx,
                                          float* __restrict__ dz, float* __restrict__ dsd,
                                          int B, int N, int H, int D, float slope) {
    ll t = TID;
    ll wid = t >> 5;
    int lane = (int)(t & 31);
    if (wid >= (ll)B * N * H) return;
    int HD = H * D;
    int h = (int)(wid % H);
    ll r = wid / H;
    int n = (int)(r % N);
    int b = (int)(r / N);
    const float* gr = g + r * HD + h * D;
    const float* orow = out + r * HD + h * D;
    float delta = 0.f;
    for (int i = lane; i < D; i += 32) delta += gr[i] * (orow[i] - (bias ? bias[h * D + i] : 0.f));
    delta = warp_sum(delta);
    float dst = sd[wid];
    float tot = 0.f;
    for (int k = 0; k < 9; ++k) {
        int q = idx[n * 9 + k];
        bool valid = (k == 0) || (q != n);
        float v = 0.f;
        if (valid) {
            const float* wq = wh + ((ll)b * N + q) * HD + h * D;
            float da = 0.f;
            for (int i = lane; i < D; i += 32) da += gr[i] * wq[i];
            da = warp_sum(da);
            float z = ss[((ll)b * N + q) * H + h] + dst;
            v = alpha[wid * 9 + k] * (da - delta) * (z > 0.f ? 1.f : slope);
        }
        if (lane == 0) dz[wid * 9 + k] = v;
        tot += v;
    }
    if (lane == 0) dsd[wid] = tot;
}

// dss[(b, n), h] = sum_k dz[(b, idx[n, k]), h, rev[n, k]] over the valid slots
extern "C" __global__ void gat_ds_src(const float* __restrict__ dz, const int* __restrict__ idx,
                                      const int* __restrict__ rev, float* __restrict__ dss, int B, int N, int H) {
    ll t = TID;
    if (t >= (ll)B * N * H) return;
    int h = (int)(t % H);
    ll r = t / H;
    int n = (int)(r % N);
    int b = (int)(r / N);
    float s = 0.f;
    for (int k = 0; k < 9; ++k) {
        int q = idx[n * 9 + k];
        if (k == 0 || q != n) s += dz[(((ll)b * N + q) * H + h) * 9 + rev[n * 9 + k]];
    }
    dss[t] = s;
}

// dwh[(b, n), c] = sum_k alpha[(b, q), h, rev] g[(b, q), c] + dss a_src[c] + dsd a_dst[c]
extern "C" __global__ void gat_dwh(const float* __restrict__ g, const float* __restrict__ alpha,
                                   const int* __restrict__ idx, const int* __restrict__ rev,
                                   const float* __restrict__ dss, const float* __restrict__ dsd,
                                   const float* __restrict__ a_src, const float* __restrict__ a_dst,
                                   float* __restrict__ dwh, int B, int N, int H, int D) {
    int HD = H * D;
    ll t = TID;
    if (t >= (ll)B * N * HD) return;
    int c = (int)(t % HD);
    ll r = t / HD;
    int n = (int)(r % N);
    int b = (int)(r / N);
    int h = c / D;
    float acc = 0.f;
    for (int k = 0; k < 9; ++k) {
        int q = idx[n * 9 + k];
        if (k == 0 || q != n) {
            ll rq = (ll)b * N + q;
            acc += alpha[(rq * H + h) * 9 + rev[n * 9 + k]] * g[rq * HD + c];
        }
    }
    acc += dss[r * H + h] * a_src[c] + dsd[r * H + h] * a_dst[c];
    dwh[t] = acc;
}

// ---------------------------------------------------------------------------
// Ocean-masked MSE on one output channel: grad = 2 (p - y) mask * scale,
// part[block] = sum mask (p - y)^2.
// ---------------------------------------------------------------------------
extern "C" __global__ void mse_mask(const float* __restrict__ pred, const float* __restrict__ y,
                                    const float* __restrict__ mask, float* __restrict__ grad,
                                    float* __restrict__ part, ll R, int K, float scale) {
    __shared__ float sh[256];
    ll t = TID;
    float sq = 0.f;
    if (t < R) {
        float m = mask[t % K];
        float d = pred[t] - y[t];
        if (grad) grad[t] = m != 0.f ? 2.f * d * scale : 0.f;
        sq = m != 0.f ? d * d : 0.f;
    }
    sh[threadIdx.x] = sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) part[blockIdx.x] = sh[0];
}

// out[0] = (accumulate ? out[0] : 0) + scale * sum(part)   (one block of 256)
extern "C" __global__ void loss_finish(const float* __restrict__ part, int n, double* out, double scale, int accumulate) {
    __shared__ double sh[256];
    double s = 0.0;
    for (int i = threadIdx.x; i < n; i += 256) s += part[i];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = (accumulate ? out[0] : 0.0) + scale * sh[0];
}

// ---------------------------------------------------------------------------
// Training-step state on the device (CUDA graph replay): st[0] = batch index
// within the epoch, st[1] = Adam steps done.
// ---------------------------------------------------------------------------
extern "C" __global__ void gather_samples_st(const float* __restrict__ src, const int* __restrict__ perm,
                                             const int* __restrict__ st, int bs, float* __restrict__ dst, ll n, ll S) {
    ll t = TID;
    if (t >= n * S) return;
    ll i = t / S, e = t % S;
    dst[t] = src[(ll)perm[st[0] * bs + i] * S + e];
}

extern "C" __global__ void loss_finish_st(const float* __restrict__ part, int n, double* out, const int* __restrict__ st, double scale) {
    __shared__ double sh[256];
    double s = 0.0;
    for (int i = threadIdx.x; i < n; i += 256) s += part[i];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[st[0]] = scale * sh[0];
}

// Adam step t = st[1] + 1 with lr = lr_tab[st[1]]; bias corrections as torch (float64 scalars)
extern "C" __global__ void adam_step_st(float* __restrict__ p, const float* __restrict__ g, float* __restrict__ m,
                                        float* __restrict__ v, ll n, const float* __restrict__ lr_tab,
                                        const int* __restrict__ st, float b1, float b2, float eps, float wd,
                                        double b1d, double b2d) {
    ll t = TID;
    if (t >= n) return;
    int step = st[1] + 1;
    float bc1 = (float)(1.0 - pow(b1d, (double)step));
    float bc2s = (float)sqrt(1.0 - pow(b2d, (double)step));
    float lr = lr_tab[step - 1];
    float gr = g[t];
    if (wd != 0.f) gr += wd * p[t];
    float mt = m[t] + (1.f - b1) * (gr - m[t]);
    float vt = v[t] * b2 + (1.f - b2) * gr * gr;
    m[t] = mt;
    v[t] = vt;
    float denom = sqrtf(vt) / bc2s + eps;
    p[t] -= (lr / bc1) * mt / denom;
}

extern "C" __global__ void step_advance(int* st) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        st[0] += 1;
        st[1] += 1;
    }
}

// torch.optim.Adam (L2 weight decay added to the gradient), all parameters at once
extern "C" __global__ void adam_step(float* __restrict__ p, const float* __restrict__ g, float* __restrict__ m,
                                     float* __restrict__ v, ll n, float lr, float b1, float b2, float eps,
                                     float wd, float bc1, float bc2_sqrt) {
    ll t = TID;
    if (t >= n) return;
    float gr = g[t];
    if (wd != 0.f) gr += wd * p[t];
    float mt = m[t] + (1.f - b1) * (gr - m[t]);
    float vt = v[t] * b2 + (1.f - b2) * gr * gr;
    m[t] = mt;
    v[t] = vt;
    float denom = sqrtf(vt) / bc2_sqrt + eps;
    p[t] -= (lr / bc1) * mt / denom;
}
