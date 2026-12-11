"""The ``"cuda"`` backend of :func:`healpix_analyse._conv_backend.gauge_conv`.

The algorithm of the ``hpx-unet`` trainer (healpix-ai): the channel mixing
runs first, as one dense GEMM (cuBLAS), and the stencil gathers its result::

    Y[(b, s), (g', p, o)] = sum_c x[b, c, s] W[g', c, o, p]          (GEMM)
    y[b, g*Co + o, k]     = sum_p sum_j w[p, j, g, k] Y[(b, idx[p, j, g, k]), (g', p, o)]

with ``g' = g`` for per-gauge kernels (``W [G, C, Co, P]``) and ``g' = 0``
when the G gauges share one kernel (``W [1, C, Co, P]``): the GEMM is then
done once for all the gauges, G times fewer multiply-adds than the
gather-GEMM of the Triton backend.  The adjoint is a gather on the
transposed stencil (CSR, no atomics, deterministic)::

    Z[(b, s), (g', p, o)] = sum_{(k, g) -> s} w * gy[b, g*Co + o, k]   (tap_scatter)
    gx = Z W^T,   gW = X^T Z                                         (two GEMMs)

so one backward pass runs one gather and two GEMMs, and ``Z`` is shared by
the input and the weight gradients.

Costs: ``Y`` (and ``Z`` in the backward) hold ``B * K_in * G' * P * Co``
values, the traffic that the fused Triton kernels avoid; the batch is cut in
chunks so that they stay under :data:`CHUNK_BYTES`.  Activations are
channel-last in memory: the output is a ``[B, G*Co, K]`` view of a
``[B, K, G*Co]`` tensor, which the next layer reads with no copy.

The gather and scatter kernels are raw CUDA, compiled at the first call by
NVRTC (:mod:`healpix_analyse._cuda_rtc`): no C compiler and no Triton are
needed.  float32 (4 channels per thread when ``Co % 4 == 0``) and float64.
"""

from __future__ import annotations

import functools

import torch

from healpix_analyse._cuda_rtc import RtcModule, rtc_error

__all__ = [
    "CUDA_DTYPES",
    "CHUNK_BYTES",
    "cuda_backend_error",
    "build_cuda_map",
    "cuda_forward",
    "cuda_transpose",
    "cuda_grad_w",
    "cuda_backward",
]

CUDA_DTYPES = (torch.float32, torch.float64)

#: upper bound of the Y / Z scratch buffer; the batch is cut in chunks above it
CHUNK_BYTES = 1 << 30

_THREADS = 256

_TEMPLATE = r"""
// out[(b, k), g * Co + o] = (bias) + sum_p sum_q w[p, q, g, k] Y[(b, idx[p, q, g, k]), (g', p, o)]
extern "C" __global__ void tap_gather_SFX(const T* __restrict__ Y, const int* __restrict__ idx,
                                          const T* __restrict__ w, const T* __restrict__ bias,
                                          T* __restrict__ out, int B, int K, int Kin, int P, int G,
                                          int Gw, int Co) {
    ll t = TID;
    ll total = (ll)B * K * G * Co;
    if (t >= total) return;
    int o = (int)(t % Co);
    ll r = t / Co;
    int g = (int)(r % G);
    r /= G;
    int k = (int)(r % K);
    int b = (int)(r / K);
    ll YC = (ll)Gw * P * Co;
    const T* Yb = Y + (ll)b * Kin * YC + (ll)(Gw == 1 ? 0 : g) * P * Co + o;
    T acc = 0;
    for (int p = 0; p < P; ++p) {
        const T* Yp = Yb + (ll)p * Co;
        for (int q = 0; q < 4; ++q) {
            ll gi = (((ll)p * 4 + q) * G + g) * K + k;
            acc += __ldg(w + gi) * __ldg(Yp + (ll)__ldg(idx + gi) * YC);
        }
    }
    if (bias) acc += bias[g * Co + o];
    out[t] = acc;
}

// Z[(b, s), (g', p, o)] = sum_e val[e] dOut[(b, col[e]), o]: rows (g', p, s) of the transposed
// stencil, columns k * G + g.  No atomics.
extern "C" __global__ void tap_scatter_SFX(const T* __restrict__ dOut, const int* __restrict__ rowptr,
                                           const int* __restrict__ col, const T* __restrict__ val,
                                           T* __restrict__ Z, int B, int K, int Kin, int GwP, int G,
                                           int Co) {
    ll t = TID;
    ll total = (ll)B * Kin * GwP * Co;
    if (t >= total) return;
    int o = (int)(t % Co);
    ll r = t / Co;
    int gp = (int)(r % GwP);
    r /= GwP;
    int s = (int)(r % Kin);
    int b = (int)(r / Kin);
    ll row = (ll)gp * Kin + s;
    int e0 = __ldg(rowptr + row), e1 = __ldg(rowptr + row + 1);
    const T* db = dOut + (ll)b * K * G * Co + o;
    T acc = 0;
    for (int e = e0; e < e1; ++e) acc += __ldg(val + e) * __ldg(db + (ll)__ldg(col + e) * Co);
    Z[t] = acc;
}
"""

_VEC4 = r"""
// tap_gather_f32 with 4 channels per thread (Co % 4 == 0): 128-bit loads of Y.
extern "C" __global__ void tap_gather4_f32(const float* __restrict__ Y, const int* __restrict__ idx,
                                           const float* __restrict__ w, const float* __restrict__ bias,
                                           float* __restrict__ out, int B, int K, int Kin, int P, int G,
                                           int Gw, int Co) {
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
    ll YC = (ll)Gw * P * Co;
    const float* Yb = Y + (ll)b * Kin * YC + (ll)(Gw == 1 ? 0 : g) * P * Co + 4 * o4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) {
        const float* Yp = Yb + (ll)p * Co;
        for (int q = 0; q < 4; ++q) {
            ll gi = (((ll)p * 4 + q) * G + g) * K + k;
            float wv = __ldg(w + gi);
            float4 v = __ldg(reinterpret_cast<const float4*>(Yp + (ll)__ldg(idx + gi) * YC));
            acc.x += wv * v.x;
            acc.y += wv * v.y;
            acc.z += wv * v.z;
            acc.w += wv * v.w;
        }
    }
    if (bias) {
        const float* bb = bias + g * Co + 4 * o4;
        acc.x += bb[0];
        acc.y += bb[1];
        acc.z += bb[2];
        acc.w += bb[3];
    }
    reinterpret_cast<float4*>(out)[t] = acc;
}

extern "C" __global__ void tap_scatter4_f32(const float* __restrict__ dOut, const int* __restrict__ rowptr,
                                            const int* __restrict__ col, const float* __restrict__ val,
                                            float* __restrict__ Z, int B, int K, int Kin, int GwP, int G,
                                            int Co) {
    ll t = TID;
    int C4 = Co >> 2;
    ll total = (ll)B * Kin * GwP * C4;
    if (t >= total) return;
    int o4 = (int)(t % C4);
    ll r = t / C4;
    int gp = (int)(r % GwP);
    r /= GwP;
    int s = (int)(r % Kin);
    int b = (int)(r / Kin);
    ll row = (ll)gp * Kin + s;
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
    reinterpret_cast<float4*>(Z)[t] = acc;
}
"""

SOURCE = (
    "typedef long long ll;\n"
    "#define TID ((ll)blockIdx.x * (ll)blockDim.x + (ll)threadIdx.x)\n"
    + _TEMPLATE.replace("SFX", "f32").replace("T*", "float*").replace("T acc", "float acc")
    + _TEMPLATE.replace("SFX", "f64").replace("T*", "double*").replace("T acc", "double acc")
    + _VEC4
)

_MODULE = RtcModule(SOURCE, "healpix_conv.cu")
_SFX = {torch.float32: "f32", torch.float64: "f64"}


def cuda_backend_error(x):
    """None when the ``"cuda"`` backend can run on ``x``, else the reason.

    Beyond finding the libraries, the kernels are compiled and loaded on the
    device of ``x`` (once, cached): a failure of NVRTC or of the driver shows
    here, before a backend is chosen.
    """
    if not x.is_cuda:
        return "the 'cuda' backend needs CUDA tensors"
    if x.dtype not in CUDA_DTYPES:
        return f"the 'cuda' backend runs float32 and float64, not {x.dtype}"
    return rtc_error() or _MODULE.error(x.device)


def _no_autocast(fn):
    """Run in the dtype of the data, outside ``torch.autocast("cuda")``.

    Under autocast the GEMMs would run in float16 / bfloat16, which the
    gather kernels do not implement: the backend computes in float32 or
    float64, like the CSR path on CPU.
    """

    @functools.wraps(fn)
    def run(*args, **kwargs):
        with torch.autocast("cuda", enabled=False):
            return fn(*args, **kwargs)

    return run


def _check_idx(idx, what="idx"):
    """The kernels read ``idx`` as a raw int32 pointer: int32, contiguous."""
    if idx.dtype != torch.int32:
        raise TypeError(
            f"the 'cuda' backend needs an int32 {what} (as built by tap_geometry), "
            f"got {idx.dtype}."
        )
    return idx.contiguous()


# ---------------------------------------------------------------------------
# Transposed stencil
# ---------------------------------------------------------------------------


def build_cuda_map(idx, w, k_in, shared):
    """Transposed stencil in CSR form, for the ``tap_scatter`` kernel.

    Rows ``(g', p, s)`` (``g' = 0`` for ``shared``, the gauge otherwise) of
    the ``k_in`` source cells; the entries of a row are the stencil points
    that read ``s``: column ``k * G + g`` (target cell and gauge) and their
    bilinear weight, zero weights dropped, sorted by column.

    Returns
    -------
    rowptr : IntTensor [G' * P * k_in + 1]
    col : IntTensor [nnz]
    val : Tensor [nnz] (dtype of ``w``; cast to the dtype of the data at
        each call when they differ)
    """
    P, J, G, K = idx.shape
    if idx.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"idx must be int32 or int64, got {idx.dtype}.")
    k_in = int(k_in)
    Gw = 1 if shared else G
    dev = idx.device
    n_rows = Gw * P * k_in
    if n_rows >= 2**31 or P * J * G * K >= 2**31 or K * G >= 2**31:
        raise ValueError("stencil too large for the int32 CSR map of the 'cuda' backend.")
    g = torch.arange(G, device=dev).view(1, 1, G, 1)
    p = torch.arange(P, device=dev).view(P, 1, 1, 1)
    k = torch.arange(K, device=dev).view(1, 1, 1, K)
    gw = torch.zeros_like(g) if shared else g
    row = (gw * P + p) * k_in + idx.long()
    colm = (k * G + g).expand(P, J, G, K)
    nz = w != 0
    row, colm, val = row[nz], colm[nz], w[nz]
    order = torch.argsort(row * (K * G) + colm, stable=True)
    rowptr = torch.zeros(n_rows + 1, dtype=torch.int64, device=dev)
    rowptr[1:] = torch.bincount(row, minlength=n_rows).cumsum(0)
    return rowptr.to(torch.int32), colm[order].to(torch.int32), val[order].contiguous()


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


def _blocks(n):
    return (n + _THREADS - 1) // _THREADS


def _gather(Y, idx, w, bias, out, B, K, Kin, P, G, Gw, Co):
    sfx = _SFX[Y.dtype]
    if sfx == "f32" and Co % 4 == 0:
        name, n = "tap_gather4_f32", B * K * G * (Co // 4)
    else:
        name, n = f"tap_gather_{sfx}", B * K * G * Co
    _MODULE.launch(
        name,
        _blocks(n),
        _THREADS,
        [Y, idx, w, bias, out, B, K, Kin, P, G, Gw, Co],
        "pppppiiiiiii",
    )


def _scatter(gyc, cmap, Z, B, K, Kin, GwP, G, Co):
    rowptr, col, val = cmap
    rowptr = _check_idx(rowptr, "CSR row pointer")
    col = _check_idx(col, "CSR column index")
    if rowptr.numel() != Kin * GwP + 1:
        raise ValueError(
            f"the CSR map has {rowptr.numel() - 1} rows, expected {Kin * GwP} "
            "(built for another stencil, or for shared / per-gauge weights)."
        )
    # the kernel reads val in the dtype of the data: no copy when it matches
    val = val.to(device=gyc.device, dtype=gyc.dtype).contiguous()
    sfx = _SFX[gyc.dtype]
    if sfx == "f32" and Co % 4 == 0:
        name, n = "tap_scatter4_f32", B * Kin * GwP * (Co // 4)
    else:
        name, n = f"tap_scatter_{sfx}", B * Kin * GwP * Co
    _MODULE.launch(
        name,
        _blocks(n),
        _THREADS,
        [gyc, rowptr, col, val, Z, B, K, Kin, GwP, G, Co],
        "pppppiiiiii",
    )


def _chunks(B, row_bytes):
    """Batch slices whose scratch buffer stays under CHUNK_BYTES (at least one sample)."""
    nb = max(1, min(B, CHUNK_BYTES // max(1, row_bytes)))
    return [(b0, min(B, b0 + nb)) for b0 in range(0, B, nb)]


def _wcat(weight):
    """[G', C, Co, P] -> [C, G' * P * Co] (columns (g', p, o))."""
    Gw, C, CO, P = weight.shape
    return weight.permute(1, 0, 3, 2).reshape(C, Gw * P * CO)


def _channel_last(x):
    """[B, C, K] -> contiguous [B, K, C] (no copy for a channel-last view)."""
    return x.transpose(1, 2).contiguous()


@_no_autocast
def cuda_forward(x, weight, bias, idx, w):
    """S: x [B, C, K_in] -> [B, G*Co, K], a view of a channel-last [B, K, G*Co] tensor."""
    B, C, Kin = x.shape
    Gw, _, CO, P = weight.shape
    G, K = idx.shape[2], idx.shape[3]
    dt = x.dtype
    idx = _check_idx(idx)
    xc = _channel_last(x)
    wc = _wcat(weight.to(dt))
    w = w.to(dt).contiguous()
    b = bias.to(dt).contiguous() if bias is not None else None
    out = torch.empty(B, K, G * CO, device=x.device, dtype=dt)
    YC = Gw * P * CO
    for b0, b1 in _chunks(B, Kin * YC * x.element_size()):
        nb = b1 - b0
        Y = torch.mm(xc[b0:b1].view(nb * Kin, C), wc)
        _gather(Y, idx, w, b, out[b0:b1], nb, K, Kin, P, G, Gw, CO)
        del Y
    return out.transpose(1, 2)


def _z_chunks(gy, Gw, CO, P, Kin, cmap):
    """Yield (b0, b1, Z [nb*Kin, G'*P*Co]) for the chunks of the batch of gy [B, G*Co, K]."""
    B, GCO, K = gy.shape
    G = GCO // CO
    gyc = _channel_last(gy)
    YC = Gw * P * CO
    for b0, b1 in _chunks(B, Kin * YC * gy.element_size()):
        nb = b1 - b0
        Z = torch.empty(nb * Kin, YC, device=gy.device, dtype=gy.dtype)
        _scatter(gyc[b0:b1], cmap, Z, nb, K, Kin, Gw * P, G, CO)
        yield b0, b1, Z


@_no_autocast
def cuda_transpose(gy, weight, bias, k_in, cmap):
    """S^T: gy [B, G*Co, K] -> [B, C, K_in] (+ bias [C]), channel-last in memory."""
    Gw, C, CO, P = weight.shape
    B = gy.shape[0]
    dt = weight.dtype
    gy = gy.to(dt)
    wc = _wcat(weight)
    gx = torch.empty(B, k_in, C, device=gy.device, dtype=dt)
    for b0, b1, Z in _z_chunks(gy, Gw, CO, P, k_in, cmap):
        torch.mm(Z, wc.t(), out=gx[b0:b1].view(-1, C))
    if bias is not None:
        gx += bias.to(dt)
    return gx.transpose(1, 2)


def _grad_w_view(gW, C, Gw, CO, P, ref):
    """[C, G'*P*Co] -> [G', C, Co, P]; zeros for an empty batch (gW None)."""
    if gW is None:
        return ref.new_zeros(Gw, C, CO, P)
    return gW.view(C, Gw, P, CO).permute(1, 0, 3, 2)


@_no_autocast
def cuda_grad_w(x, gy, Gw, CO, P, cmap):
    """Gw: (x [B, C, K_in], gy [B, G*Co, K]) -> [G', C, Co, P]."""
    B, C, Kin = x.shape
    dt = x.dtype
    xc = _channel_last(x)
    gW = None
    for b0, b1, Z in _z_chunks(gy.to(dt), Gw, CO, P, Kin, cmap):
        part = xc[b0:b1].reshape(-1, C).t() @ Z
        gW = part if gW is None else gW.add_(part)
    return _grad_w_view(gW, C, Gw, CO, P, xc)


@_no_autocast
def cuda_backward(x, gy, weight, k_in, cmap, need_x, need_w):
    """(gx, gW) of S with one scatter per chunk shared by both GEMMs."""
    Gw, C, CO, P = weight.shape
    B = x.shape[0]
    dt = weight.dtype
    xc = _channel_last(x) if need_w else None
    wc = _wcat(weight)
    gx = torch.empty(B, k_in, C, device=x.device, dtype=dt) if need_x else None
    gW = None
    for b0, b1, Z in _z_chunks(gy.to(dt), Gw, CO, P, k_in, cmap):
        if need_x:
            torch.mm(Z, wc.t(), out=gx[b0:b1].view(-1, C))
        if need_w:
            part = xc[b0:b1].reshape(-1, C).t() @ Z
            gW = part if gW is None else gW.add_(part)
    if need_w:
        gW = _grad_w_view(gW, C, Gw, CO, P, weight)
    return (gx.transpose(1, 2) if need_x else None), gW
