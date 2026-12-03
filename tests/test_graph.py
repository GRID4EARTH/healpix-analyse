"""Tests of healpix_analyse.graph (HealPixGCN, HealPixGAT) against edge-list references."""

import numpy as np
import pytest
import torch

from healpix_analyse import HealPixGAT, HealPixGCN
from healpix_analyse._graph_backend import (
    _HAS_TRITON,
    _INTERPRET_CPU,
    build_graph,
    edge_list,
    gat_reference,
    gcn_reference,
)
from healpix_analyse._topology import nested_neighbours
from healpix_analyse.graph import default_gat_heads

HAS_CUDA = torch.cuda.is_available()
needs_triton = pytest.mark.skipif(
    not (_HAS_TRITON and (HAS_CUDA or _INTERPRET_CPU)), reason="needs Triton and CUDA"
)
TRITON_DEVICE = "cuda" if HAS_CUDA else "cpu"
F64 = torch.float64


def _regional_ids(level=3, seed=0):
    """An unsorted regional domain with holes."""
    rng = np.random.default_rng(seed)
    ids = np.arange(37, 37 + 12 * 4**level // 3)
    ids = ids[rng.random(ids.size) > 0.15]
    return rng.permutation(ids)


DOMAINS = {
    "full_l0": (0, None),
    "full_l1": (1, None),
    "full_l3": (3, None),
    "regional_l3": (3, _regional_ids(3)),
}


def _edges(level, cell_ids, device="cpu"):
    dst, src, N = edge_list(level, cell_ids)
    return torch.as_tensor(dst, device=device), torch.as_tensor(src, device=device), N


# ---------------------------------------------------------------------------
# The graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(DOMAINS))
def test_graph_matches_edge_list(name):
    level, ids = DOMAINS[name]
    g = build_graph(level, ids)
    dst, src = g.edges()
    got = set(zip(dst.tolist(), src.tolist()))
    rd, rs, N = edge_list(level, ids)
    assert N == g.N
    assert got == set(zip(rd.tolist(), rs.tolist()))
    assert len(got) == dst.size  # no duplicate slot
    # missing slots point to the cell itself; slot 0 is the self loop
    ar = np.arange(g.N)
    assert np.all(g.idx[:, 0] == ar) and np.all(g.valid[:, 0])
    assert np.all(g.idx[~g.valid] == np.broadcast_to(ar[:, None], g.idx.shape)[~g.valid])
    assert np.all(g.idx[:, 1:][g.valid[:, 1:]] != np.repeat(ar, 8).reshape(-1, 8)[g.valid[:, 1:]])
    # rev: slot of p in the row of q
    p = np.broadcast_to(ar[:, None], g.idx.shape)
    q, r = g.idx[g.valid], g.rev[g.valid]
    assert np.all(g.idx[q, r] == p[g.valid])


def test_graph_full_sphere_degrees():
    level = 4
    g = build_graph(level)
    nb = nested_neighbours(np.arange(12 * 4**level), level)
    # the HEALPix relation is already symmetric: the rows are the healpix_geo rows
    assert np.array_equal(g.degree - 1, (nb >= 0).sum(1))
    assert set(np.unique(g.degree)) == {8, 9}
    assert (g.degree == 8).sum() == 24  # 3 cells around each of the 8 special vertices


def test_regional_drops_outside_neighbours():
    ids = np.array([0, 1, 2, 3, 100, 150])
    g = build_graph(2, ids)
    assert g.degree[4] == 1 and g.degree[5] == 1  # isolated cells: self loop only
    assert np.all(g.degree[:4] == 4)  # the 4 children of a level-1 cell


def test_default_heads():
    assert [default_gat_heads(c) for c in (1, 2, 3, 4, 6, 8, 9, 10, 128)] == [
        1,
        2,
        3,
        4,
        3,
        4,
        3,
        2,
        4,
    ]


# ---------------------------------------------------------------------------
# GCN
# ---------------------------------------------------------------------------


def _close(a, b, tol):
    """``a`` (any dtype) against the float64 reference ``b``, relative to the size of ``b``."""
    a, b = a.detach(), b.detach()
    err = float((a.double() - b).abs().max())
    scale = float(b.abs().max())
    assert err <= tol * (scale + 1e-30), f"max error {err:.3e}, max |ref| {scale:.3e}"


def _leaf64(t):
    return t.detach().double().requires_grad_()


def _gcn_check(layer, x, device, tol):
    """Output and gradients of the layer against the float64 edge-list reference."""
    dst, src, N = _edges(layer.level, layer.graph.cell_ids if layer.partial else None, device)
    params = [layer.weight, layer.bias]
    y = layer(x)
    xr, *pr = (_leaf64(t) for t in [x, *params])
    yr = gcn_reference(xr, dst, src, N, *pr)
    _close(y, yr, tol)
    gy = torch.randn_like(yr)
    g = torch.autograd.grad(y, [x, *params], gy.to(y.dtype))
    gr = torch.autograd.grad(yr, [xr, *pr], gy)
    for a, b in zip(g, gr):
        _close(a, b, tol)


@pytest.mark.parametrize("name", list(DOMAINS))
@pytest.mark.parametrize("cin,cout", [(3, 5), (6, 2)])  # both propagation orders
def test_gcn_cpu_float64(name, cin, cout):
    level, ids = DOMAINS[name]
    torch.manual_seed(0)
    layer = HealPixGCN(level, cin, cout, cell_ids=ids, dtype=F64)
    x = torch.randn(2, cin, layer.N, dtype=F64, requires_grad=True)
    _gcn_check(layer, x, "cpu", 1e-12)


def test_gcn_cpu_float32_and_bf16():
    torch.manual_seed(0)
    layer = HealPixGCN(3, 4, 6)
    x = torch.randn(2, 4, layer.N, requires_grad=True)
    _gcn_check(layer, x, "cpu", 1e-5)
    y16 = layer.to(torch.bfloat16)(x.detach().bfloat16())
    assert y16.dtype == torch.bfloat16


def test_gcn_double_backward():
    layer = HealPixGCN(2, 2, 3, dtype=F64)
    x = torch.randn(1, 2, layer.N, dtype=F64, requires_grad=True)
    torch.autograd.gradcheck(lambda t: layer.propagate(t), (x,))
    torch.autograd.gradgradcheck(lambda t: layer.propagate(t) ** 2, (x,))


def test_gcn_operator_symmetric():
    layer = HealPixGCN(2, 1, 1, cell_ids=_regional_ids(2), dtype=F64)
    eye = torch.eye(layer.N, dtype=F64)[None]  # [1, N, N]: rows as channels
    A = layer.propagate(eye)[0]
    torch.testing.assert_close(A, A.T)


@needs_triton
@pytest.mark.parametrize("name", ["full_l3", "regional_l3"])
@pytest.mark.parametrize("cin,cout", [(3, 5), (16, 4)])
def test_gcn_triton_float32(name, cin, cout):
    level, ids = DOMAINS[name]
    torch.manual_seed(0)
    layer = HealPixGCN(level, cin, cout, cell_ids=ids, backend="triton", device=TRITON_DEVICE)
    x = torch.randn(3, cin, layer.N, device=TRITON_DEVICE, requires_grad=True)
    _gcn_check(layer, x, TRITON_DEVICE, 1e-5)


@needs_triton
def test_gcn_triton_bf16():
    torch.manual_seed(0)
    layer = HealPixGCN(3, 8, 8, backend="triton", device=TRITON_DEVICE)
    x = torch.randn(2, 8, layer.N, device=TRITON_DEVICE)
    ref = layer(x)
    y = layer.to(torch.bfloat16)(x.bfloat16())
    assert y.dtype == torch.bfloat16
    torch.testing.assert_close(y.float(), ref, rtol=3e-2, atol=3e-2)


# ---------------------------------------------------------------------------
# GAT
# ---------------------------------------------------------------------------


def _edge_eb(layer, dst, src, coef):
    """The oriented logit bias ``angle_features @ coef``, per edge of the reference list."""
    if coef is None:
        return None
    eb = torch.matmul(layer.angle_features.to(coef.device, coef.dtype), coef)  # [N, 9, H]
    idx = torch.as_tensor(layer.graph.idx, device=dst.device)
    valid = torch.as_tensor(layer.graph.valid, device=dst.device)
    match = (idx[dst] == src[:, None]) & valid[dst]
    assert torch.all(match.sum(1) == 1)
    return eb[dst, match.float().argmax(1)]


def _gat_check(layer, x, device, tol):
    """Output and gradients of the layer against the float64 edge-list reference."""
    dst, src, N = _edges(layer.level, layer.graph.cell_ids if layer.partial else None, device)
    params = [layer.weight, layer.a_src, layer.a_dst, layer.bias]
    if layer.oriented:
        params.append(layer.angle_coef)
    y = layer(x)
    xr, *pr = (_leaf64(t) for t in [x, *params])
    coef = pr[4] if layer.oriented else None
    yr = gat_reference(
        xr, dst, src, N, *pr[:4], layer.negative_slope, _edge_eb(layer, dst, src, coef)
    )
    _close(y, yr, tol)
    gy = torch.randn_like(yr)
    g = torch.autograd.grad(y, [x, *params], gy.to(y.dtype))
    gr = torch.autograd.grad(yr, [xr, *pr], gy)
    for a, b in zip(g, gr):
        _close(a, b, tol)


def _randomise_attention(layer, scale=2.0):
    # larger attention vectors: the softmax is far from uniform
    with torch.no_grad():
        layer.a_src.mul_(scale)
        layer.a_dst.mul_(scale)
        if layer.oriented:
            layer.angle_coef.normal_()


@pytest.mark.parametrize("name", list(DOMAINS))
@pytest.mark.parametrize("oriented", [False, True])
@pytest.mark.parametrize("cin,cout", [(3, 8), (5, 6)])  # heads 4 / 3, head_dim 2
def test_gat_cpu_float64(name, oriented, cin, cout):
    level, ids = DOMAINS[name]
    torch.manual_seed(0)
    layer = HealPixGAT(level, cin, cout, cell_ids=ids, oriented=oriented, dtype=F64)
    _randomise_attention(layer)
    x = torch.randn(2, cin, layer.N, dtype=F64, requires_grad=True)
    _gat_check(layer, x, "cpu", 1e-12)


def test_gat_cpu_float32():
    torch.manual_seed(0)
    layer = HealPixGAT(3, 4, 12, heads=4)
    _randomise_attention(layer)
    x = torch.randn(2, 4, layer.N, requires_grad=True)
    _gat_check(layer, x, "cpu", 1e-5)


def test_gat_oriented_starts_as_plain():
    torch.manual_seed(0)
    a = HealPixGAT(2, 3, 4, dtype=F64)
    torch.manual_seed(0)
    b = HealPixGAT(2, 3, 4, oriented=True, dtype=F64)
    x = torch.randn(1, 3, a.N, dtype=F64)
    torch.testing.assert_close(a(x), b(x))


def test_neighbour_angles():
    from healpix_analyse.graph import _neighbour_angles

    g = build_graph(5)
    th = _neighbour_angles(g)
    # healpix_geo order SW, W, NW, N, NE, E, SE, S at slots 1..8 on the equator
    c = int(np.argmin(np.abs(np.arange(g.N) - 4 * 4**5 - 2**9)))  # a cell of base pixel 4
    deg = np.rad2deg(th[c, 1:])
    expected = np.array([-135, 180, 135, 90, 45, 0, -45, -90])
    diff = (deg - expected + 180) % 360 - 180
    assert np.all(np.abs(diff) < 25)


@needs_triton
@pytest.mark.parametrize("name", ["full_l3", "regional_l3"])
@pytest.mark.parametrize("oriented", [False, True])
@pytest.mark.parametrize("cin,cout", [(3, 8), (5, 12), (4, 64)])
def test_gat_triton_float32(name, oriented, cin, cout):
    level, ids = DOMAINS[name]
    torch.manual_seed(0)
    layer = HealPixGAT(
        level, cin, cout, cell_ids=ids, oriented=oriented, backend="triton", device=TRITON_DEVICE
    )
    _randomise_attention(layer)
    x = torch.randn(3, cin, layer.N, device=TRITON_DEVICE, requires_grad=True)
    _gat_check(layer, x, TRITON_DEVICE, 1e-5)


@needs_triton
def test_gat_triton_matches_torch_backend():
    torch.manual_seed(0)
    layer = HealPixGAT(3, 8, 16, oriented=True, device=TRITON_DEVICE)
    _randomise_attention(layer)
    x = torch.randn(2, 8, layer.N, device=TRITON_DEVICE, requires_grad=True)
    out = {}
    for backend in ("triton", "torch"):
        layer.backend = backend
        y = layer(x)
        g = torch.autograd.grad(y.square().sum(), [x, layer.weight, layer.angle_coef])
        out[backend] = (y, *g)
    for a, b in zip(out["triton"], out["torch"]):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


@needs_triton
def test_gat_triton_bf16_autocast():
    if not HAS_CUDA:
        pytest.skip("autocast test on CUDA")
    torch.manual_seed(0)
    layer = HealPixGAT(3, 8, 16, oriented=True, device="cuda")
    x = torch.randn(2, 8, layer.N, device="cuda", requires_grad=True)
    ref = layer(x)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = layer(x)
    assert y.dtype == torch.bfloat16
    torch.testing.assert_close(y.float(), ref, rtol=5e-2, atol=5e-2)
    y.float().sum().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(layer.angle_coef.grad).all()


def test_input_shape_checked():
    layer = HealPixGAT(1, 2, 4)
    with pytest.raises(ValueError):
        layer(torch.randn(1, 3, layer.N))
    with pytest.raises(ValueError):
        HealPixGAT(1, 2, 6, heads=4)
