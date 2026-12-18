"""Divergence, curl and gradient as sparse matrices (#158)."""

import healpix_geo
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


R_EARTH = 6371008.8
U0 = 10.0  # m/s


def analytic_flow(theta, phi, radius=R_EARTH):
    """u = ∇χ + k × ∇ψ, χ ∝ Re Y_32 (ℓ=3), ψ ∝ Im Y_21 (ℓ=2), as in #160.

    Returns u (east), v (north), div = ∇²χ and curl = ∇²ψ.
    """
    s, c = np.sin(theta), np.cos(theta)
    a = radius * U0
    chi = a * s**2 * c * np.cos(2 * phi)
    dchi_t = a * (2 * s * c**2 - s**3) * np.cos(2 * phi)
    dchi_p = -2.0 * a * s**2 * c * np.sin(2 * phi)
    psi = a * s * c * np.sin(phi)
    dpsi_t = a * (c**2 - s**2) * np.sin(phi)
    dpsi_p = a * s * c * np.cos(phi)
    u_theta = (dchi_t - dpsi_p / s) / radius
    u_phi = (dchi_p / s + dpsi_t) / radius
    return u_phi, -u_theta, -12.0 * chi / radius**2, -6.0 * psi / radius**2


def test_divcurl_matrices_against_analytic_flow():
    level = 5
    op = HealPixDivCurl(level, dtype=torch.float64, device="cpu", cache_dir=None)
    lon, lat = healpix_geo.nested.healpix_to_lonlat(op.cell_ids.tolist(), level, ellipsoid="sphere")
    lat = np.asarray(lat, dtype=np.float64)
    theta = np.deg2rad(90.0 - lat)
    phi = np.deg2rad(np.asarray(lon, dtype=np.float64))
    u, v, div_ref, curl_ref = analytic_flow(theta, phi)
    d, c = op.sparse_matrix()
    x = torch.as_tensor(np.concatenate([u, v]))
    for mat, ref in ((d, div_ref), (c, curl_ref)):
        got = (mat @ x).numpy()
        # error relative to the field's amplitude (the analytic fields vanish
        # on lines, where a pointwise relative error is meaningless)
        err = np.abs(got - ref) / np.abs(ref).max()
        # measured at level 5: median 2.0e-3 (D) / 5.7e-4 (C), 99th
        # percentile 4.8e-3 / 5.0e-3, max 5.6e-3 / 6.5e-3 within 80° of the
        # equator; the largest errors (2.2 % / 4 %) are near -87° latitude.
        assert np.median(err) < 4e-3
        assert np.percentile(err, 99) < 1e-2
        assert err[np.abs(lat) < 80.0].max() < 1.5e-2
        assert err.max() < 0.1


@pytest.mark.parametrize("input", ["uv", "cartesian"])
def test_divcurl_matrix_does_not_depend_on_chunk_size(input):
    op = make_divcurl(n_gauges=2)
    d, c = op.sparse_matrix(input=input)
    nnz_per_row = torch.bincount(d.indices()[0], minlength=op.n_pixels)
    assert 20 <= int(nnz_per_row.min())
    for chunk_size in (1, 37, op.n_pixels - 1):
        d_k, c_k = op.sparse_matrix(input=input, chunk_size=chunk_size)
        assert d_k.is_coalesced() and c_k.is_coalesced()
        for mat, ref in ((d_k, d), (c_k, c)):
            assert torch.equal(mat.indices(), ref.indices())
            # equal up to the order in which duplicate taps are summed
            diff = (mat.values() - ref.values()).abs().max()
            assert diff <= 1e-14 * ref.values().abs().max()


def test_divcurl_matrix_dtype_and_errors():
    op32 = HealPixDivCurl(LEVEL, dtype=torch.float32, device="cpu", cache_dir=None)
    d32, c32 = op32.sparse_matrix()
    assert d32.dtype == c32.dtype == torch.float32
    uv = torch.as_tensor(
        np.random.default_rng(4).standard_normal((2, op32.n_pixels)), dtype=torch.float32
    )
    ref = op32(uv)
    x = uv.reshape(-1)
    scale = ref.abs().max()
    assert (d32 @ x - ref[0]).abs().max() < 1e-5 * scale
    assert (c32 @ x - ref[1]).abs().max() < 1e-5 * scale
    op = make_divcurl()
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


def test_gradient_matrix_rank_test_follows_dtype():
    # Make the fit of one cell nearly rank-deficient: two neighbours left,
    # at offsets (L, L) and (-L, -L + h).  det / (s_ee s_nn) ~ h² / 4L² = 1e-8
    # passes the float64 rank test but not the float32 one.
    ids = np.arange(12 * 4**LEVEL)
    grad = HealPixGradient(ids, LEVEL)
    row = 5
    geo = grad._geometry
    k0, k1 = np.flatnonzero(geo.valid_mask[row] & (grad._neighbour_positions[row] >= 0))[:2]
    geo.valid_mask[row] = False
    geo.valid_mask[row, [k0, k1]] = True
    big, h = 1.0e5, 20.0
    geo.east_offset_m[row, [k0, k1]] = [big, -big]
    geo.north_offset_m[row, [k0, k1]] = [big, -big + h]

    f = np.random.default_rng(5).standard_normal(ids.size)
    for dtype, np_dtype, solvable in (
        (torch.float64, np.float64, True),
        (torch.float32, np.float32, False),
    ):
        g_e, g_n = grad.sparse_matrix(dtype=dtype)
        assert g_e.dtype == g_n.dtype == dtype and g_e.is_coalesced()
        ref_e, ref_n = grad(torch.as_tensor(f, dtype=dtype))
        ref_np, _ = grad(f.astype(np_dtype))
        assert np.isfinite(ref_np[row]) == solvable
        assert bool(torch.isfinite(ref_e[row])) == solvable
        rows = set(g_e.indices()[0].tolist())
        assert (row in rows) == solvable
        # elsewhere the matrices reproduce the call in that dtype
        ok = torch.isfinite(ref_e)
        assert set(np.flatnonzero(ok.numpy()).tolist()) == rows
        ft = torch.as_tensor(f, dtype=dtype)
        tol = 1e-12 if dtype == torch.float64 else 1e-4
        ok[row] = False  # ill-conditioned in float64: checked below
        scale = ref_e[ok].abs().max()
        assert ((g_e @ ft)[ok] - ref_e[ok]).abs().max() < tol * scale
        assert ((g_n @ ft)[ok] - ref_n[ok]).abs().max() < tol * scale
        if solvable:
            # condition number ~ 1e4: relative agreement to ~1e-12
            got = torch.stack([(g_e @ ft)[row], (g_n @ ft)[row]])
            want = torch.stack([ref_e[row], ref_n[row]])
            assert (got - want).abs().max() < 1e-9 * want.abs().max()
