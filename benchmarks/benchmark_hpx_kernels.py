"""GCN / GAT / Down / Up: the Triton kernels of healpix-analyse against the hpx-unet CUDA kernels.

Each op is timed alone (wall per call with CUDA events, and pure device time from
torch.profiler).  The hpx-unet kernels are channel-last ([B*N, C]); the layers are
channel-first ([B, C, N]), so the hpx path is timed with and without the two
layout transposes it would need inside a channel-first layer.
"""

import json
import sys

import torch

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else ".")
from benchmarks.benchmark_conv_cuda import _gpu, _wall  # noqa: E402
from healpix_analyse import HealPixDown, HealPixGAT, HealPixGCN, HealPixUp  # noqa: E402
from healpix_analyse import _graph_backend as gb  # noqa: E402
from healpix_analyse import _updown_backend as ub  # noqa: E402
from healpix_analyse._cuda_rtc import RtcModule  # noqa: E402

SRC = r"""
typedef long long ll;
#define TID ((ll)blockIdx.x * (ll)blockDim.x + (ll)threadIdx.x)
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif
// channel-last ELL (hpx-unet): y[(b,i),c] = sum_q w[i,q] x[(b,idx[i,q]),c], idx < 0 or >= Ni: padding
extern "C" __global__ void ell_cl(const float* __restrict__ x, const int* __restrict__ idx, const float* __restrict__ w,
                                  float* __restrict__ y, int B, int Ni, int No, int Rw, int C) {
    ll t = TID; if (t >= (ll)B * No * C) return;
    int c = (int)(t % C); ll r = t / C; int i = (int)(r % No); int b = (int)(r / No);
    const float* xb = x + (ll)b * Ni * C + c; float acc = 0.f;
    for (int q = 0; q < Rw; ++q) { int s = __ldg(idx + (ll)i * Rw + q); if (s >= 0 && s < Ni) acc += __ldg(w + (ll)i * Rw + q) * __ldg(xb + (ll)s * C); }
    y[t] = acc;
}
// channel-first ELL: y[row, i] = sum_q w[i,q] x[row, idx[i,q]]
extern "C" __global__ void ell_cf(const float* __restrict__ x, const int* __restrict__ idx, const float* __restrict__ w,
                                  float* __restrict__ y, int R, int Ni, int No, int Rw) {
    ll t = TID; if (t >= (ll)R * No) return;
    int i = (int)(t % No); ll row = t / No; const float* xr = x + row * Ni; float acc = 0.f;
    for (int q = 0; q < Rw; ++q) { int s = __ldg(idx + (ll)i * Rw + q); if (s >= 0 && s < Ni) acc += __ldg(w + (ll)i * Rw + q) * __ldg(xr + s); }
    y[t] = acc;
}
__device__ __forceinline__ float warp_sum(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }
extern "C" __global__ void gat_scores_w(const float* __restrict__ wh, const float* __restrict__ a_src, const float* __restrict__ a_dst,
                                        float* __restrict__ ss, float* __restrict__ sd, ll R, int H, int D) {
    ll t = TID; ll wid = t >> 5; int lane = (int)(t & 31); if (wid >= R * H) return;
    int h = (int)(wid % H); ll r = wid / H; const float* w = wh + r * H * D + h * D; float s = 0.f, d = 0.f;
    for (int i = lane; i < D; i += 32) { float v = w[i]; s += v * a_src[h * D + i]; d += v * a_dst[h * D + i]; }
    s = warp_sum(s); d = warp_sum(d); if (lane == 0) { ss[wid] = s; sd[wid] = d; }
}
extern "C" __global__ void gat_softmax(const float* __restrict__ ss, const float* __restrict__ sd, const int* __restrict__ idx,
                                       float* __restrict__ alpha, int B, int N, int H, float slope) {
    ll t = TID; if (t >= (ll)B * N * H) return;
    int h = (int)(t % H); ll r = t / H; int n = (int)(r % N); int b = (int)(r / N);
    float e[9]; float mx = -INFINITY; float dst = sd[t];
    for (int k = 0; k < 9; ++k) { int q = idx[n * 9 + k]; bool valid = (k == 0) || (q != n);
        if (valid) { float z = ss[((ll)b * N + q) * H + h] + dst; float v = z > 0.f ? z : z * slope; e[k] = v; mx = fmaxf(mx, v); } else e[k] = -INFINITY; }
    float sum = 0.f; for (int k = 0; k < 9; ++k) { float v = e[k] == -INFINITY ? 0.f : expf(e[k] - mx); e[k] = v; sum += v; }
    for (int k = 0; k < 9; ++k) alpha[t * 9 + k] = e[k] / sum;
}
extern "C" __global__ void gat_agg(const float* __restrict__ wh, const float* __restrict__ alpha, const int* __restrict__ idx,
                                   float* __restrict__ out, int B, int N, int H, int D) {
    int HD = H * D; ll t = TID; if (t >= (ll)B * N * HD) return;
    int c = (int)(t % HD); ll r = t / HD; int n = (int)(r % N); int b = (int)(r / N); int h = c / D;
    const float* a = alpha + (r * H + h) * 9; float acc = 0.f;
    for (int k = 0; k < 9; ++k) acc += a[k] * wh[((ll)b * N + idx[n * 9 + k]) * HD + c];
    out[t] = acc;
}
extern "C" __global__ void gat_delta_dz_w(const float* __restrict__ g, const float* __restrict__ out, const float* __restrict__ wh,
                                          const float* __restrict__ ss, const float* __restrict__ sd, const float* __restrict__ alpha,
                                          const int* __restrict__ idx, float* __restrict__ dz, float* __restrict__ dsd,
                                          int B, int N, int H, int D, float slope) {
    ll t = TID; ll wid = t >> 5; int lane = (int)(t & 31); if (wid >= (ll)B * N * H) return;
    int HD = H * D; int h = (int)(wid % H); ll r = wid / H; int n = (int)(r % N); int b = (int)(r / N);
    const float* gr = g + r * HD + h * D; const float* orow = out + r * HD + h * D;
    float delta = 0.f; for (int i = lane; i < D; i += 32) delta += gr[i] * orow[i]; delta = warp_sum(delta);
    float dst = sd[wid]; float tot = 0.f;
    for (int k = 0; k < 9; ++k) { int q = idx[n * 9 + k]; bool valid = (k == 0) || (q != n); float v = 0.f;
        if (valid) { const float* wq = wh + ((ll)b * N + q) * HD + h * D; float da = 0.f;
            for (int i = lane; i < D; i += 32) da += gr[i] * wq[i]; da = warp_sum(da);
            float z = ss[((ll)b * N + q) * H + h] + dst; v = alpha[wid * 9 + k] * (da - delta) * (z > 0.f ? 1.f : slope); }
        if (lane == 0) dz[wid * 9 + k] = v; tot += v; }
    if (lane == 0) dsd[wid] = tot;
}
extern "C" __global__ void gat_ds_src(const float* __restrict__ dz, const int* __restrict__ idx, const int* __restrict__ rev,
                                      float* __restrict__ dss, int B, int N, int H) {
    ll t = TID; if (t >= (ll)B * N * H) return;
    int h = (int)(t % H); ll r = t / H; int n = (int)(r % N); int b = (int)(r / N); float s = 0.f;
    for (int k = 0; k < 9; ++k) { int q = idx[n * 9 + k]; if (k == 0 || q != n) s += dz[(((ll)b * N + q) * H + h) * 9 + rev[n * 9 + k]]; }
    dss[t] = s;
}
extern "C" __global__ void gat_dwh(const float* __restrict__ g, const float* __restrict__ alpha, const int* __restrict__ idx,
                                   const int* __restrict__ rev, const float* __restrict__ dss, const float* __restrict__ dsd,
                                   const float* __restrict__ a_src, const float* __restrict__ a_dst, float* __restrict__ dwh,
                                   int B, int N, int H, int D) {
    int HD = H * D; ll t = TID; if (t >= (ll)B * N * HD) return;
    int c = (int)(t % HD); ll r = t / HD; int n = (int)(r % N); int b = (int)(r / N); int h = c / D; float acc = 0.f;
    for (int k = 0; k < 9; ++k) { int q = idx[n * 9 + k]; if (k == 0 || q != n) { ll rq = (ll)b * N + q; acc += alpha[(rq * H + h) * 9 + rev[n * 9 + k]] * g[rq * HD + c]; } }
    acc += dss[r * H + h] * a_src[c] + dsd[r * H + h] * a_dst[c];
    dwh[t] = acc;
}
"""
M = RtcModule(SRC, "hpx_ops.cu")
T = 256


def L(name, n, args, types, block=T):
    M.launch(name, (n + block - 1) // block, block, args, types)


def rec(**kw):
    print(json.dumps(kw), flush=True)


def time_pair(fn, reps=20):
    return round(_wall(fn, reps), 4), round(_gpu(fn, reps), 4)


def bench_gcn(level, C, B, dev):
    layer = HealPixGCN(level, C, C, device=dev)
    op = layer.operator()
    N = op.N
    x = torch.randn(B, C, N, device=dev)
    xcl = x.transpose(1, 2).contiguous()
    idx, w = op.idx.to(dev).int(), op.w32.to(dev)
    tri = lambda: gb._gcn_triton(x, op)  # noqa: E731
    ycf = torch.empty_like(x)
    ycl = torch.empty_like(xcl)
    cf = lambda: L("ell_cf", B * C * N, [x, idx, w, ycf, B * C, N, N, 9], "ppppiiii")  # noqa: E731
    cl = lambda: L(
        "ell_cl", B * N * C, [xcl, idx, w, ycl, B, N, N, 9, C], "ppppiiiii"
    )  # noqa: E731

    def cl_t():  # channel-first in and out, as inside the layer
        xc = x.transpose(1, 2).contiguous()
        L("ell_cl", B * N * C, [xc, idx, w, ycl, B, N, N, 9, C], "ppppiiiii")
        return ycl.transpose(1, 2).contiguous()

    cl()
    torch.testing.assert_close(ycl.transpose(1, 2), tri(), rtol=1e-5, atol=1e-5)
    cf()
    torch.testing.assert_close(ycf, tri(), rtol=1e-5, atol=1e-5)
    for name, fn in [("triton", tri), ("hpx_cf", cf), ("hpx_cl", cl), ("hpx_cl+T", cl_t)]:
        wa, gp = time_pair(fn)
        rec(op="gcn_propagate", level=level, C=C, B=B, impl=name, wall_ms=wa, gpu_ms=gp)


def bench_gat(level, C, B, dev, H=4):
    layer = HealPixGAT(level, C, C, heads=H, device=dev)
    D = C // H
    N = layer.idx.shape[0]
    idx, rev = layer.idx.to(dev), layer.rev.to(dev)
    idx32, rev32 = idx.int(), rev.int()  # the NVRTC kernels read int32 tables
    wh = torch.randn(B, N, H, D, device=dev)
    a_src = torch.randn(H, D, device=dev) / D**0.5
    a_dst = torch.randn(H, D, device=dev) / D**0.5
    slope = 0.2

    def tri_fwd():
        # the kernels read contiguous [B, N, H] scores
        s_src = torch.einsum("bnhd,hd->bnh", wh, a_src).contiguous()
        s_dst = torch.einsum("bnhd,hd->bnh", wh, a_dst).contiguous()
        return gb._gat_fwd_triton(wh, s_src, s_dst, idx, None, slope)

    R = B * N
    ss = torch.empty(B, N, H, device=dev)
    sd = torch.empty_like(ss)
    alpha = torch.empty(B, N, H, 9, device=dev)
    out = torch.empty(B, N, H * D, device=dev)

    def hpx_fwd():
        L(
            "gat_scores_w",
            R * H * 32,
            [wh, a_src, a_dst, ss, sd, R, H, D],
            "pppppiii".replace("i", "l", 1),
        )
        L("gat_softmax", R * H, [ss, sd, idx32, alpha, B, N, H, slope], "ppppiiif")
        L("gat_agg", R * H * D, [wh, alpha, idx32, out, B, N, H, D], "ppppiiii")
        return out

    o_t, lse = tri_fwd()
    s_src = torch.einsum("bnhd,hd->bnh", wh, a_src).contiguous()
    s_dst = torch.einsum("bnhd,hd->bnh", wh, a_dst).contiguous()
    o_ref, _ = gb._gat_fwd_torch(wh, s_src, s_dst, idx, None, slope)
    torch.testing.assert_close(o_t.contiguous(), o_ref.contiguous(), rtol=1e-4, atol=1e-5)
    hpx_fwd()
    torch.testing.assert_close(out.view(B, N, H, D), o_t.contiguous(), rtol=1e-4, atol=1e-5)
    g = torch.randn(B, N, H, D, device=dev)

    def tri_bwd():
        dwh, dss, dsd, _ = gb._gat_bwd_triton(
            g, wh, o_t, s_src, s_dst, lse, idx, rev, None, slope, False
        )
        # chain rule of the scores, as in autograd
        return dwh + dss[..., None] * a_src + dsd[..., None] * a_dst

    dz = torch.empty(B, N, H, 9, device=dev)
    dsd_h = torch.empty(B, N, H, device=dev)
    dss_h = torch.empty_like(dsd_h)
    dwh_h = torch.empty(B, N, H * D, device=dev)

    def hpx_bwd():
        L(
            "gat_delta_dz_w",
            R * H * 32,
            [g, out, wh, ss, sd, alpha, idx32, dz, dsd_h, B, N, H, D, slope],
            "pppppppppiiiif",
        )
        L("gat_ds_src", R * H, [dz, idx32, rev32, dss_h, B, N, H], "ppppiii")
        L(
            "gat_dwh",
            R * H * D,
            [g, alpha, idx32, rev32, dss_h, dsd_h, a_src, a_dst, dwh_h, B, N, H, D],
            "pppppppppiiii",
        )
        return dwh_h

    hpx_bwd()
    torch.testing.assert_close(dwh_h.view(B, N, H, D), tri_bwd(), rtol=1e-3, atol=1e-4)
    for name, fn in [
        ("triton_fwd", tri_fwd),
        ("hpx_fwd", hpx_fwd),
        ("triton_bwd", tri_bwd),
        ("hpx_bwd", hpx_bwd),
    ]:
        wa, gp = time_pair(fn)
        rec(op="gat", level=level, C=C, H=H, B=B, impl=name, wall_ms=wa, gpu_ms=gp)


def bench_ell(kind, level, C, B, dev):
    layer = (
        HealPixDown(level, mode="smooth", device=dev)
        if kind == "down"
        else HealPixUp(level, device=dev)
    )
    fwd, _ = layer._ell_ops()
    idx, w = fwd.idx.to(dev), fwd.w.to(dev, torch.float32)
    idx32 = idx.int()
    No, Rw = idx.shape
    Ni = fwd.n_cols
    x = torch.randn(B * C, Ni, device=dev)
    xcl = x.view(B, C, Ni).transpose(1, 2).contiguous()
    tri = lambda: ub._ell_triton(x, idx, w, None, torch.float32)  # noqa: E731
    ycf = torch.empty(B * C, No, device=dev)
    ycl = torch.empty(B, No, C, device=dev)
    cf = lambda: L(
        "ell_cf", B * C * No, [x, idx32, w, ycf, B * C, Ni, No, Rw], "ppppiiii"
    )  # noqa: E731
    cl = lambda: L(
        "ell_cl", B * No * C, [xcl, idx32, w, ycl, B, Ni, No, Rw, C], "ppppiiiii"
    )  # noqa: E731
    cf()
    torch.testing.assert_close(ycf, tri(), rtol=1e-5, atol=1e-5)
    for name, fn in [("triton", tri), ("hpx_cf", cf), ("hpx_cl", cl)]:
        wa, gp = time_pair(fn)
        rec(op=kind, level=level, C=C, B=B, R=Rw, impl=name, wall_ms=wa, gpu_ms=gp)


if __name__ == "__main__":
    dev = torch.device("cuda")
    rec(gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    for level in (3, 4, 5):
        for C in (8, 32, 128):
            bench_gcn(level, C, 8, dev)
            bench_gat(level, C, 8, dev)
            bench_ell("down", level, C, 8, dev)
            bench_ell("up", level - 1, C, 8, dev)
