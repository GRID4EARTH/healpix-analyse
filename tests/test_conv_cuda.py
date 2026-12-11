"""The "cuda" backend of gauge_conv / HealPixConv (GEMM + NVRTC gather kernels).

Checked against the PyTorch backend in float64 (outputs and the three
gradients, per-gauge and shared kernels, stride 1 and 2), by gradcheck and
gradgradcheck in float64, in float32 (the 4-channel kernels), for bitwise
reproducibility, and with the batch cut in chunks.  The CSR map of the
transposed stencil is checked on CPU.
"""

from __future__ import annotations

import ctypes
import threading
import warnings

import pytest
import torch

from healpix_analyse import _conv_backend as cb
from healpix_analyse import _conv_cuda as cc
from healpix_analyse import _cuda_rtc
from healpix_analyse._cuda_rtc import RtcModule, rtc_error
from healpix_analyse.convol import HealPixConv, HealPixConvTranspose

needs_rtc = pytest.mark.skipif(
    not torch.cuda.is_available() or rtc_error() is not None,
    reason=f"needs CUDA and NVRTC ({rtc_error() if torch.cuda.is_available() else 'no CUDA'})",
)


def _geometry(level=2, G=2, kernel_sz=3, stride=1, cell_ids=None, device="cpu"):
    conv = HealPixConv(
        level,
        1,
        1,
        kernel_sz=kernel_sz,
        n_gauges=G,
        stride=stride,
        cell_ids=cell_ids,
        device=device,
        dtype=torch.float64,
        cache_dir=None,
    )
    return conv._tap_idx, conv._tap_w, conv.K


def _scatter_reference(gy, cmap, Gw, P, k_in, CO):
    """Z [B*k_in, Gw*P*CO] from the CSR map, in plain PyTorch (CPU)."""
    rowptr, col, val = (t.long() if t.dtype == torch.int32 else t for t in cmap)
    B, GCO, K = gy.shape
    G = GCO // CO
    gyc = gy.transpose(1, 2).reshape(B, K * G, CO)
    rows = torch.repeat_interleave(torch.arange(rowptr.numel() - 1), rowptr.diff())
    z = torch.zeros(B, Gw * P * k_in, CO, dtype=gy.dtype)
    z.index_add_(1, rows, gyc[:, col] * val.view(1, -1, 1))
    # rows (g', p, s) -> [B, s, (g', p), CO]
    return z.view(B, Gw * P, k_in, CO).transpose(1, 2).reshape(B * k_in, Gw * P * CO)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("stride", [1, 2])
def test_cuda_map_is_the_transpose(shared, stride):
    """<S x, gy> = <x, S^T gy> with S^T from the CSR map (CPU, float64)."""
    torch.manual_seed(0)
    idx, w, k_in = _geometry(stride=stride)
    P, _, G, K = idx.shape
    C, CO = 3, 5
    Gw = 1 if shared else G
    cmap = cc.build_cuda_map(idx, w, k_in, shared)
    assert cmap[0].dtype == torch.int32 and cmap[0].numel() == Gw * P * k_in + 1
    assert int(cmap[0][-1]) == cmap[1].numel() == int((w != 0).sum())
    x = torch.randn(2, C, k_in, dtype=torch.float64)
    weight = torch.randn(Gw, C, CO, P, dtype=torch.float64)
    gy = torch.randn(2, G * CO, K, dtype=torch.float64)
    y = cb.gauge_conv(x, weight.expand(G, -1, -1, -1), None, idx, w, backend="torch")
    z = _scatter_reference(gy, cmap, Gw, P, k_in, CO)
    gx = (z @ cc._wcat(weight).t()).view(2, k_in, C).transpose(1, 2)
    torch.testing.assert_close((y * gy).sum(), (x * gx).sum(), rtol=1e-12, atol=0)


def _run(backend, x, weight, bias, idx, w, k_in=None):
    x = x.detach().requires_grad_()
    weight = weight.detach().requires_grad_()
    bias = bias.detach().requires_grad_() if bias is not None else None
    y = cb.gauge_conv(x, weight, bias, idx, w, backend=backend)
    gy = torch.linspace(-1, 1, y.numel(), dtype=y.dtype, device=y.device).view_as(y)
    (y * gy).sum().backward()
    out = [y, x.grad, weight.grad]
    if bias is not None:
        out.append(bias.grad)
    return out


@needs_rtc
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("CO", [3, 8])
def test_cuda_matches_torch_float64(shared, stride, CO):
    torch.manual_seed(1)
    dev = torch.device("cuda")
    idx, w, k_in = _geometry(stride=stride, device=dev)
    P, _, G, K = idx.shape
    C = 5
    x = torch.randn(3, C, k_in, dtype=torch.float64, device=dev)
    weight = torch.randn(1 if shared else G, C, CO, P, dtype=torch.float64, device=dev)
    bias = torch.randn(G * CO, dtype=torch.float64, device=dev)
    got = _run("cuda", x, weight, bias, idx, w)
    ref = _run("torch", x, weight, bias, idx, w)
    assert got[2].shape == weight.shape
    for a, b in zip(got, ref):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)


@needs_rtc
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("CO", [4, 6])
def test_cuda_float32(shared, CO):
    """float32: the 4-channel kernels (CO = 4) and the scalar ones (CO = 6)."""
    torch.manual_seed(2)
    dev = torch.device("cuda")
    idx, w, k_in = _geometry(level=3, G=4, device=dev)
    P, _, G, K = idx.shape
    C = 8
    x = torch.randn(2, C, k_in, device=dev)
    weight = torch.randn(1 if shared else G, C, CO, P, device=dev) / 10
    bias = torch.randn(G * CO, device=dev)
    got = _run("cuda", x, weight, bias, idx, w.float())
    ref = _run("torch", x.double(), weight.double(), bias.double(), idx, w)
    for a, b in zip(got, ref):
        # float32 sums of up to B*K terms: tolerance relative to the largest value
        tol = 2e-5 * max(1.0, float(b.detach().abs().max()))
        torch.testing.assert_close(a.double(), b, rtol=1e-4, atol=tol)


@needs_rtc
@pytest.mark.parametrize("shared", [False, True])
def test_cuda_gradcheck(shared):
    torch.manual_seed(3)
    dev = torch.device("cuda")
    idx, w, k_in = _geometry(level=1, G=2, device=dev)
    P, _, G, K = idx.shape
    x = torch.randn(2, 2, k_in, dtype=torch.float64, device=dev, requires_grad=True)
    weight = torch.randn(
        1 if shared else G, 2, 3, P, dtype=torch.float64, device=dev, requires_grad=True
    )
    bias = torch.randn(G * 3, dtype=torch.float64, device=dev, requires_grad=True)

    def f(x, weight, bias):
        return cb.gauge_conv(x, weight, bias, idx, w, backend="cuda")

    assert torch.autograd.gradcheck(f, (x, weight, bias))
    assert torch.autograd.gradgradcheck(f, (x, weight, bias))

    def ft(y, weight, bias):
        return cb.gauge_conv_transpose(y, weight, bias, idx, w, k_in=k_in, backend="cuda")

    y = torch.randn(2, G * 3, K, dtype=torch.float64, device=dev, requires_grad=True)
    wt = torch.randn(
        1 if shared else G, 2, 3, P, dtype=torch.float64, device=dev, requires_grad=True
    )
    bt = torch.randn(2, dtype=torch.float64, device=dev, requires_grad=True)
    assert torch.autograd.gradcheck(ft, (y, wt, bt))


@needs_rtc
def test_cuda_is_bitwise_reproducible():
    torch.manual_seed(4)
    dev = torch.device("cuda")
    idx, w, k_in = _geometry(level=4, G=4, device=dev)
    P, _, G, K = idx.shape
    x = torch.randn(4, 16, k_in, device=dev)
    weight = torch.randn(G, 16, 16, P, device=dev)
    a = _run("cuda", x, weight, None, idx, w.float())
    b = _run("cuda", x, weight, None, idx, w.float())
    for u, v in zip(a, b):
        assert torch.equal(u, v)


@needs_rtc
def test_cuda_batch_chunks(monkeypatch):
    torch.manual_seed(5)
    dev = torch.device("cuda")
    idx, w, k_in = _geometry(level=2, G=2, device=dev)
    P, _, G, K = idx.shape
    x = torch.randn(5, 3, k_in, dtype=torch.float64, device=dev)
    weight = torch.randn(G, 3, 4, P, dtype=torch.float64, device=dev)
    ref = _run("cuda", x, weight, None, idx, w)
    # one sample per chunk, then two
    for n in (1, 2):
        monkeypatch.setattr(cc, "CHUNK_BYTES", n * k_in * G * P * 4 * 8)
        got = _run("cuda", x, weight, None, idx, w)
        for a, b in zip(got, ref):
            torch.testing.assert_close(a, b, rtol=1e-13, atol=1e-13)


@needs_rtc
@pytest.mark.parametrize("stride", [1, 2])
def test_healpix_conv_layer(stride):
    """HealPixConv / HealPixConvTranspose with backend="cuda" on a regional domain."""
    torch.manual_seed(6)
    dev = torch.device("cuda")
    cell_ids = torch.arange(0, 3 * 4**3).numpy()  # a regional domain at level 3
    kw = dict(device=dev, dtype=torch.float64, cache_dir=None, cell_ids=cell_ids, n_gauges=2)
    conv = HealPixConv(3, 3, 4, stride=stride, **kw)
    x = torch.randn(2, 3, conv.K, dtype=torch.float64, device=dev)

    def run(backend):
        conv.backend = backend
        conv.zero_grad()
        xg = x.clone().requires_grad_()
        y = conv(xg)
        (y * torch.cos(torch.arange(y.numel(), device=dev).view_as(y))).sum().backward()
        return y, xg.grad, conv.weight.grad.clone()

    for a, b in zip(run("cuda"), run("torch")):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
    # built by the backward, in the compute dtype
    assert conv._cmap is not None and (False, torch.float64) in conv._cmap
    if stride == 2:
        convT = HealPixConvTranspose(3, 4, 3, **kw)
        y = torch.randn(2, 2 * 4, convT.K_out, dtype=torch.float64, device=dev)
        convT.backend = "torch"
        r = convT(y)
        convT.backend = "cuda"
        torch.testing.assert_close(convT(y), r, rtol=1e-12, atol=1e-12)


@needs_rtc
def test_auto_without_compiler_runs_cuda(monkeypatch):
    dev = torch.device("cuda")
    x = torch.zeros(1, 1, 4, device=dev)
    monkeypatch.setattr(cb, "_HAS_CC", False)
    assert cb._select(x, "auto") == "cuda"
    assert cb._select(x.double(), "auto") == "torch"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # 16-bit: no NVRTC kernels, and Triton cannot build its launcher
        assert cb._select(x.half(), "auto") == "torch"


def test_triton_probe_failure_means_no_launcher(monkeypatch):
    """_c_compiler() tests Triton by launching a kernel; any failure -> False."""

    class Broken:
        def __getitem__(self, grid):
            raise RuntimeError("no C compiler")

    monkeypatch.setattr(cb, "_HAS_CC", None)
    monkeypatch.setattr(cb, "_probe_kernel", Broken(), raising=False)
    assert cb._c_compiler() is False
    assert cb._HAS_CC is False  # cached


@pytest.mark.skipif(
    not (cb._HAS_TRITON and torch.cuda.is_available()), reason="needs Triton and CUDA"
)
def test_triton_probe_runs(monkeypatch):
    monkeypatch.setattr(cb, "_HAS_CC", None)
    assert isinstance(cb._c_compiler(), bool)


@needs_rtc
def test_auto_falls_back_when_the_kernels_do_not_load(monkeypatch):
    """A module that fails to compile or load: "auto" -> torch, "cuda" -> the reason."""
    x = torch.zeros(1, 1, 4, device="cuda")
    monkeypatch.setattr(cb, "_HAS_CC", False)
    monkeypatch.setattr(cc._MODULE, "error", lambda device: "NVRTC says no")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert cb._select(x, "auto") == "torch"
    with pytest.raises(RuntimeError, match="NVRTC says no"):
        cb._select(x, "cuda")


@needs_rtc
def test_rtc_module_error_is_cached():
    bad = RtcModule('extern "C" __global__ void k() { this is not CUDA; }', "bad.cu")
    err = bad.error(torch.device("cuda"))
    assert err is not None and "NVRTC compilation failed" in err
    assert bad.error(torch.device("cuda")) == err
    with pytest.raises(RuntimeError, match="NVRTC compilation failed"):
        bad.launch("k", 1, 1, [None], "p", device=torch.device("cuda"))
    assert cc._MODULE.error(torch.device("cuda")) is None


@needs_rtc
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_under_autocast(dtype):
    """Under torch.autocast("cuda") the backend computes in the data dtype."""
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("no bfloat16 on this GPU")
    torch.manual_seed(7)
    conv = HealPixConv(2, 3, 4, n_gauges=2, device="cuda", cache_dir=None, backend="cuda")
    x = torch.randn(2, 3, conv.K, device="cuda")

    def run():
        conv.zero_grad()
        xg = x.clone().requires_grad_()
        y = conv(xg)
        y.float().square().sum().backward()
        return y, xg.grad, conv.weight.grad.clone()

    ref = run()
    with torch.autocast("cuda", dtype=dtype):
        got = run()
    assert got[0].dtype == torch.float32
    for a, b in zip(got, ref):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)
    # the transpose under autocast too
    convT = HealPixConvTranspose(2, 4, 3, n_gauges=2, device="cuda", cache_dir=None)
    convT.backend = "cuda"
    y = torch.randn(2, 2 * 4, convT.K_out, device="cuda")
    r = convT(y)
    with torch.autocast("cuda", dtype=dtype):
        torch.testing.assert_close(convT(y), r, rtol=1e-6, atol=1e-6)


@needs_rtc
@pytest.mark.parametrize("shared", [False, True])
def test_float32_geometry_float64_data(shared):
    """Functional call, no cuda_map: w in float32, data in float64."""
    torch.manual_seed(8)
    dev = torch.device("cuda")
    idx, w, k_in = _geometry(device=dev)
    P, _, G, K = idx.shape
    w32 = w.float()
    x = torch.randn(2, 3, k_in, dtype=torch.float64, device=dev)
    weight = torch.randn(1 if shared else G, 3, 4, P, dtype=torch.float64, device=dev)
    got = _run("cuda", x, weight, None, idx, w32)
    ref = _run("torch", x, weight, None, idx, w32.double())
    for a, b in zip(got, ref):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)


@needs_rtc
def test_idx_must_be_int32():
    torch.manual_seed(9)
    dev = torch.device("cuda")
    idx, w, k_in = _geometry(device=dev)
    P, _, G, K = idx.shape
    x = torch.randn(2, 3, k_in, dtype=torch.float64, device=dev)
    weight = torch.randn(G, 3, 4, P, dtype=torch.float64, device=dev)
    with pytest.raises(TypeError, match="int32"):
        cb.gauge_conv(x, weight, None, idx.long(), w, backend="cuda")
    with pytest.raises(TypeError, match="int32 or int64"):
        cc.build_cuda_map(idx.double(), w, k_in, False)
    # a non-contiguous int32 idx is made contiguous
    nc = idx.transpose(0, 1).contiguous().transpose(0, 1)
    assert not nc.is_contiguous()
    got = _run("cuda", x, weight, None, nc, w)
    ref = _run("torch", x, weight, None, idx, w)
    for a, b in zip(got, ref):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
    # a map built for another stencil is refused
    other = cc.build_cuda_map(idx, w, k_in, True)
    with pytest.raises(ValueError, match="rows"):
        cb.gauge_conv_transpose(
            torch.randn(2, G * 4, K, dtype=torch.float64, device=dev),
            weight,
            None,
            idx,
            w,
            k_in=k_in,
            backend="cuda",
            cuda_map=lambda shared, dtype: other,
        )


@needs_rtc
@pytest.mark.parametrize("need_x", [False, True])
def test_cuda_empty_batch(need_x):
    dev = torch.device("cuda")
    idx, w, k_in = _geometry(device=dev)
    P, _, G, K = idx.shape
    x = torch.randn(0, 3, k_in, dtype=torch.float64, device=dev, requires_grad=need_x)
    weight = torch.randn(G, 3, 4, P, dtype=torch.float64, device=dev, requires_grad=True)
    y = cb.gauge_conv(x, weight, None, idx, w, backend="cuda")
    assert y.shape == (0, G * 4, K)
    y.sum().backward()
    assert weight.grad.shape == weight.shape and not weight.grad.any()
    if need_x:
        assert x.grad.shape == x.shape


def _forward_and_backward():
    torch.manual_seed(10)
    dev = torch.device("cuda")
    idx, w, k_in = _geometry(device=dev)
    P, _, G, K = idx.shape
    x = torch.randn(2, 3, k_in, dtype=torch.float64, device=dev)
    weight = torch.randn(G, 3, 4, P, dtype=torch.float64, device=dev)
    return _run("cuda", x, weight, None, idx, w)


@needs_rtc
def test_launch_without_a_current_context():
    """The driver context is made current by the launcher, not left to PyTorch."""
    ref = _forward_and_backward()
    _, cuda = _cuda_rtc._LIBS
    assert cuda.cuCtxSetCurrent(ctypes.c_void_p(0)) == 0  # no current context
    got = _forward_and_backward()
    for a, b in zip(got, ref):
        assert torch.equal(a, b)


@needs_rtc
def test_launch_from_another_thread():
    ref = _forward_and_backward()
    out = {}

    def work():
        try:
            out["got"] = _forward_and_backward()
        except Exception as e:  # pragma: no cover - reported below
            out["err"] = e

    t = threading.Thread(target=work)
    t.start()
    t.join()
    assert "err" not in out, out.get("err")
    for a, b in zip(out["got"], ref):
        assert torch.equal(a, b)


def test_nvrtc_choice():
    """The NVRTC of PyTorch's CUDA major version, never one newer than the driver."""
    choose = _cuda_rtc._choose_nvrtc
    found = [("cu13", (13, 0)), ("cuda_nvrtc", (11, 8)), ("system", (12, 4))]
    assert choose(found, 11, (11, 4)) == 1  # a cu118 build on a CUDA 11.4 driver
    assert choose(found, 12, (12, 9)) == 2
    assert choose(found, 12, (13, 0)) == 2
    assert choose(found, None, (12, 2)) == 2  # the newest the driver accepts
    assert choose(found[:1], 12, (12, 9)) is None
    assert choose(found, 13, None) == 0


def test_cuda_backend_errors():
    x = torch.zeros(1, 1, 4)
    with pytest.raises(RuntimeError, match="backend='cuda'"):
        cb._select(x, "cuda")
    with pytest.raises(ValueError):
        cb._select(x, "bogus")
