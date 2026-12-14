"""Divergence, curl and gradient as sparse matrices (#158)."""

import numpy as np
import pytest
import torch

from healpix_analyse.divcurl import HealPixDivCurl
from healpix_analyse.gradient import HealPixGradient

LEVEL = 3


def regional_ids(level=LEVEL):
    """A patch of NESTED cells, in a shuffled order."""
    ids = np.arange(12 * 4**level)[: 3 * 4**level]
    return np.random.default_rng(0).permutation(ids)


def make_divcurl(cell_ids=None, n_gauges=1, gauge_type="phi", **kwargs):
    return HealPixDivCurl(
        LEVEL,
        cell_ids=cell_ids,
        n_gauges=n_gauges,
        gauge_type=gauge_type,
        dtype=torch.float64,
        device="cpu",
        cache_dir=None,
        **kwargs,
    )


def apply(mat, x):
    return (mat @ x.T).T  # x [B, columns] -> [B, rows]


@pytest.mark.parametrize(
    "cell_ids, n_gauges, gauge_type",
    [
        (None, 1, "phi"),
        (None, 2, "phi"),
        ("regional", 1, "phi"),
        ("regional", 2, "projected_ref"),
    ],
)
def test_divcurl_matrices_reproduce_forward(cell_ids, n_gauges, gauge_type):
    ids = regional_ids() if cell_ids == "regional" else None
    kwargs = {"singularity_lonlat": (-150.0, -20.0)} if gauge_type == "projected_ref" else {}
    op = make_divcurl(ids, n_gauges, gauge_type, **kwargs)
    n = op.n_pixels
    uv = torch.as_tensor(np.random.default_rng(1).standard_normal((3, 2, n)))
    ref = op(uv)  # [B, 2, N]

    d, c = op.sparse_matrix()
    assert d.shape == c.shape == (n, 2 * n) and d.is_coalesced()
    x = uv.reshape(3, 2 * n)  # u block, then v block
    scale = ref.abs().max()
    assert (apply(d, x) - ref[:, 0]).abs().max() < 1e-12 * scale
    assert (apply(c, x) - ref[:, 1]).abs().max() < 1e-12 * scale

    d3, c3 = op.sparse_matrix(input="cartesian")
    assert d3.shape == (n, 3 * n)
    cart = uv[:, 0, None, :] * op._east + uv[:, 1, None, :] * op._north  # [B, 3, N]
    x3 = cart.reshape(3, 3 * n)
    assert (apply(d3, x3) - ref[:, 0]).abs().max() < 1e-12 * scale
    assert (apply(c3, x3) - ref[:, 1]).abs().max() < 1e-12 * scale


def test_divcurl_matrix_sizes_and_transpose():
    op = make_divcurl()
    d, c = op.sparse_matrix()
    nnz_per_row = torch.bincount(d.indices()[0], minlength=op.n_pixels)
    assert 20 <= int(nnz_per_row.min()) and int(nnz_per_row.max()) <= 40
    # what a conjugate-gradient solver relies on
    rng = np.random.default_rng(2)
    x = torch.as_tensor(rng.standard_normal(2 * op.n_pixels))
    y = torch.as_tensor(rng.standard_normal(op.n_pixels))
    lhs = torch.dot(d.T @ y, x)
    rhs = torch.dot(y, d @ x)
    assert abs(float(lhs - rhs)) < 1e-10 * abs(float(rhs))


def test_divcurl_matrix_dtype_chunks_and_errors():
    op = make_divcurl()
    d, _ = op.sparse_matrix()
    d_small, _ = op.sparse_matrix(chunk_size=100)
    assert torch.allclose(d.to_dense(), d_small.to_dense(), atol=1e-15)
    op32 = HealPixDivCurl(LEVEL, dtype=torch.float32, device="cpu", cache_dir=None)
    assert op32.sparse_matrix()[0].dtype == torch.float32
    with pytest.raises(ValueError, match="input"):
        op.sparse_matrix(input="polar")
    none = make_divcurl(n_gauges=2, gauge_reduce="none")
    with pytest.raises(ValueError, match="gauge_reduce"):
        none.sparse_matrix()


@pytest.mark.parametrize("subset", [False, True])
def test_gradient_matrices_reproduce_call(subset):
    ids = regional_ids()
    domain = ids[: len(ids) // 2] if subset else None
    grad = HealPixGradient(ids, LEVEL, domain=domain)
    f = np.random.default_rng(3).standard_normal(ids.size)
    ref_e, ref_n = grad(f)
    g_e, g_n = grad.sparse_matrix()
    assert g_e.shape == (grad.output_cell_ids.size, ids.size)
    ft = torch.as_tensor(f)
    got_e, got_n = (g_e @ ft).numpy(), (g_n @ ft).numpy()
    ok = np.isfinite(ref_e)
    assert ok.any()
    scale = np.abs(ref_e[ok]).max()
    np.testing.assert_allclose(got_e[ok], ref_e[ok], atol=1e-12 * scale)
    np.testing.assert_allclose(got_n[ok], ref_n[ok], atol=1e-12 * scale)
    # rows without a solvable fit are empty
    rows = set(g_e.indices()[0].tolist())
    assert all((i in rows) == bool(ok[i]) for i in range(ok.size))


def test_gradient_matrix_of_a_constant_is_zero():
    ids = np.arange(12 * 4**LEVEL)
    g_e, g_n = HealPixGradient(ids, LEVEL).sparse_matrix()
    one = torch.ones(ids.size, dtype=torch.float64)
    assert (g_e @ one).abs().max() < 1e-12 and (g_n @ one).abs().max() < 1e-12
