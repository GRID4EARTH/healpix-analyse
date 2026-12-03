"""The CSR path of the PyTorch backend on CPU against the tap loop.

``gauge_conv(..., csr=...)`` runs sparse matrix products (``torch.sparse.mm``)
instead of the tap loop.  Both branches are covered: the stencil gathers the
input channels (``3 * C < Co``) or the output channels (otherwise).
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import torch

from healpix_analyse import _conv_backend as cb
from healpix_analyse.convol import HealPixConv, HealPixConvTranspose

LEVEL = 3
# a partial NESTED domain: base face 4 and half of face 5
CELLS = np.arange(4 * 4**LEVEL, 5 * 4**LEVEL + 4**LEVEL // 2, dtype=np.int64)


def make(C, CO, stride=1, dtype=torch.float64, k=3, G=2, cls=HealPixConv):
    return cls(
        LEVEL,
        C,
        CO,
        kernel_sz=k,
        n_gauges=G,
        cell_ids=CELLS,
        device="cpu",
        dtype=dtype,
        cache_dir=None,
        stride=stride,
    )


def rel(a, b):
    a, b = a.detach(), b.detach()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-300))


# x side, output side, output side; B * min(C, CO) >= 16 so that Gw runs on CSR too
CHANNELS = [(2, 8), (4, 4), (8, 2)]
B = 9


@pytest.mark.parametrize("C, CO", CHANNELS)
@pytest.mark.parametrize("stride", [1, 2])
def test_csr_matches_tap_loop(C, CO, stride):
    torch.manual_seed(0)
    conv = make(C, CO, stride)
    csr = cb.build_csr_geometry(conv._tap_idx, conv._tap_w, conv.K)
    idx, w = conv._tap_idx, conv._tap_w
    x0 = torch.randn(B, C, conv.K, dtype=torch.float64)
    W0 = torch.randn_like(conv.weight)
    b0 = torch.randn_like(conv.bias)

    def run(use_csr):
        x, W, b = (t.clone().requires_grad_(True) for t in (x0, W0, b0))
        kw = dict(backend="torch", csr=(lambda: csr) if use_csr else None)
        y = cb.gauge_conv(x, W, b, idx, w, **kw)
        gy = torch.sin(torch.arange(y.numel(), dtype=torch.float64)).view_as(y)
        (y * gy).sum().backward()
        return y.detach(), x.grad, W.grad, b.grad

    for a, b in zip(run(True), run(False)):
        assert rel(a, b) < 1e-12


@pytest.mark.parametrize("C, CO", CHANNELS)
def test_csr_transpose_matches_tap_loop(C, CO):
    torch.manual_seed(1)
    conv = make(C, CO, stride=2)
    csr = cb.build_csr_geometry(conv._tap_idx, conv._tap_w, conv.K)
    y0 = torch.randn(B, conv.G * CO, conv._tap_idx.shape[-1], dtype=torch.float64)
    bT = torch.randn(C, dtype=torch.float64)

    def run(use_csr):
        y, W, b = (t.clone().requires_grad_(True) for t in (y0, conv.weight.detach(), bT))
        out = cb.gauge_conv_transpose(
            y,
            W,
            b,
            conv._tap_idx,
            conv._tap_w,
            k_in=conv.K,
            backend="torch",
            csr=(lambda: csr) if use_csr else None,
        )
        out.square().sum().backward()
        return out.detach(), y.grad, W.grad, b.grad

    for a, b in zip(run(True), run(False)):
        assert rel(a, b) < 1e-12


@pytest.mark.parametrize("C, CO", [(1, 4), (2, 2)])
def test_csr_gradgradcheck(C, CO):
    conv = HealPixConv(
        1, C, CO, kernel_sz=3, n_gauges=2, device="cpu", dtype=torch.float64, cache_dir=None
    )
    csr = cb.build_csr_geometry(conv._tap_idx, conv._tap_w, conv.K)
    x = torch.randn(2, C, conv.K, dtype=torch.float64, requires_grad=True)
    W = torch.randn_like(conv.weight).requires_grad_(True)
    b = torch.randn_like(conv.bias).requires_grad_(True)

    def f(x, W, b):
        return cb.gauge_conv(x, W, b, conv._tap_idx, conv._tap_w, backend="torch", csr=lambda: csr)

    assert torch.autograd.gradcheck(f, (x, W, b), eps=1e-6, atol=1e-8)
    assert torch.autograd.gradgradcheck(f, (x, W, b), eps=1e-6, atol=1e-8)


def test_layer_uses_and_caches_csr(monkeypatch):
    """HealPixConv on CPU builds the CSR geometry once, drops it on
    module.to() and pickling, and gives the tap-loop results."""
    torch.manual_seed(2)
    conv = make(4, 4, dtype=torch.float32)
    x = torch.randn(5, 4, conv.K)
    y = conv(x)
    csr = conv._csr
    assert isinstance(csr, cb.CsrGeometry) and csr.dtype == torch.float32
    # the per-gauge blocks are views of the stacked matrix, int32 indices
    blk, full = csr.S[0][1], csr.Sp[0]
    for get in (lambda t: t.values(), lambda t: t.col_indices()):
        assert get(blk).untyped_storage().data_ptr() == get(full).untyped_storage().data_ptr()
    assert full.col_indices().dtype == torch.int32
    conv(x)
    assert conv._csr is csr  # reused
    ref = cb.gauge_conv(x, conv.weight, conv.bias, conv._tap_idx, conv._tap_w, backend="torch")
    torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-5)

    clone = pickle.loads(pickle.dumps(conv))
    assert clone._csr is None
    torch.testing.assert_close(clone(x), y, rtol=0, atol=0)

    conv.double()
    assert conv._csr is None
    y64 = conv(x.double())
    assert conv._csr.dtype == torch.float64
    torch.testing.assert_close(y64.float(), y, rtol=1e-5, atol=1e-5)

    # the CSR path is the one that runs
    def fail(*a, **k):
        raise AssertionError("the tap loop ran on CPU")

    for name in ("_torch_forward", "_torch_transpose", "_torch_grad_w"):
        monkeypatch.setattr(cb, name, fail)
    xx = x.double().requires_grad_(True)
    conv(xx).square().sum().backward()


def test_csr_threads_give_the_same_bits():
    torch.manual_seed(3)
    conv = make(4, 4, dtype=torch.float32)
    x0 = torch.randn(2, 4, conv.K)
    n = torch.get_num_threads()

    def run():
        x = x0.clone().requires_grad_(True)
        conv.zero_grad(set_to_none=True)
        y = conv(x)
        y.square().sum().backward()
        return y.detach(), x.grad, conv.weight.grad.clone()

    try:
        torch.set_num_threads(1)
        a = run()
    finally:
        torch.set_num_threads(n)
    b = run()
    for u, v in zip(a, b):
        assert torch.equal(u, v)


def test_transpose_layer_csr():
    torch.manual_seed(4)
    convT = make(4, 2, stride=2, dtype=torch.float64, cls=HealPixConvTranspose)
    y = torch.randn(2, convT.G * 4, convT.K_out, dtype=torch.float64)
    out = convT(y)
    assert isinstance(convT._csr, cb.CsrGeometry)
    ref = cb.gauge_conv_transpose(
        y,
        convT.weight,
        convT.bias,
        convT._tap_idx,
        convT._tap_w,
        k_in=convT.K,
        backend="torch",
    )
    assert rel(out, ref) < 1e-12


def test_narrow_grad_w_keeps_the_tap_loop(monkeypatch):
    """Gw with B == 1 or B * min(C, CO) < 16 runs the tap loop; S and S^T stay on CSR."""
    conv = make(4, 4)
    calls = []
    orig = cb._torch_grad_w

    def grad_w(*a):
        calls.append(1)
        return orig(*a)

    def fail(*a, **k):
        raise AssertionError("the tap loop ran for S or S^T")

    monkeypatch.setattr(cb, "_torch_grad_w", grad_w)
    for name in ("_torch_forward", "_torch_transpose"):
        monkeypatch.setattr(cb, name, fail)
    for B in (1, 3):
        x = torch.randn(B, 4, conv.K, dtype=torch.float64, requires_grad=True)
        conv(x).square().sum().backward()
    assert calls == [1, 1]


def test_csr_under_cpu_autocast():
    """Under torch.autocast("cpu", bfloat16) the CSR path runs in float32 (the
    sparse CPU kernels have no bfloat16) and matches the result without autocast."""
    torch.manual_seed(5)
    conv = make(4, 4, dtype=torch.float32)
    x0 = torch.randn(5, 4, conv.K)

    def run(autocast):
        x = x0.clone().requires_grad_(True)
        conv.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            y = conv(x)
        y.float().square().sum().backward()
        return y.detach().float(), x.grad, conv.weight.grad.clone()

    for a, b in zip(run(True), run(False)):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
