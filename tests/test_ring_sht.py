"""Tests for healpix_analyse.ring_sht.RingSHT."""

import numpy as np
import pytest
import torch

from healpix_analyse.alm_latlon import _compute_legendre_m, compute_weights
from healpix_analyse.healpix_sht import HEALPixSHT
from healpix_analyse.ring_sht import RingSHT

LMAX = 15


def reduced_gauss_grid(rng, nlat=16, irregular_ring=None):
    """Gaussian latitudes, fewer points near the poles, a random origin per ring.

    The shortest rings have fewer points than ``LMAX + 1``; the points of a
    ring are given in a shuffled order.
    """
    x, _ = np.polynomial.legendre.leggauss(nlat)
    theta = np.arccos(x[::-1])
    counts = np.maximum(5, 4 * np.ceil(8 * np.sin(theta))).astype(np.int64)
    phis = [rng.uniform(0, 1) + 2 * np.pi * rng.permutation(n) / n for n in counts]
    if irregular_ring is not None:
        phis[irregular_ring] = np.sort(rng.uniform(0, 2 * np.pi, counts[irregular_ring]))
    return theta, phis, counts


def random_alm(rng, lmax, batch=()):
    """Coefficients of real fields: a_l0 is real."""
    parts = []
    for m in range(lmax + 1):
        a = rng.standard_normal(batch + (lmax - m + 1,)) + 0j
        if m > 0:
            a = a + 1j * rng.standard_normal(batch + (lmax - m + 1,))
        parts.append(a)
    return torch.as_tensor(np.concatenate(parts, axis=-1))


def direct_synthesis(alm, theta, phi, lmax):
    """f(θ_i, φ_i) = Σ_l [a_l0 Y_l0 + 2 Re Σ_m a_lm Y_lm], one point at a time."""
    alm = np.asarray(alm)
    out = np.zeros(alm.shape[:-1] + (len(theta),))
    x = np.cos(theta)
    idx = 0
    for m in range(lmax + 1):
        ell = np.arange(m, lmax + 1)
        ylm = (
            _compute_legendre_m(x, m, lmax).real * (np.sqrt(2.0 * ell + 1.0) / (4 * np.pi))[:, None]
        )
        coeff = alm[..., idx : idx + ell.size] @ ylm  # [..., n_points]
        idx += ell.size
        out += (1.0 if m == 0 else 2.0) * np.real(coeff * np.exp(1j * m * phi))
    return out


def flat_coords(theta, phis, counts):
    return np.repeat(theta, counts), np.concatenate(phis)


@pytest.mark.parametrize("irregular_ring", [None, 6])
def test_synthesis_matches_direct_sum(irregular_ring):
    rng = np.random.default_rng(0)
    theta, phis, counts = reduced_gauss_grid(rng, irregular_ring=irregular_ring)
    assert counts.min() < LMAX + 1  # the modes of the short rings are folded
    plan = RingSHT(theta, phis, counts, LMAX)
    assert plan.n_uniform_rings == len(theta) - (irregular_ring is not None)
    alm = random_alm(rng, LMAX, batch=(2, 3))
    got = plan.alm2map(alm)
    assert got.shape == (2, 3, counts.sum()) and got.dtype == torch.float64
    ref = direct_synthesis(alm, *flat_coords(theta, phis, counts), LMAX)
    np.testing.assert_allclose(got.numpy(), ref, atol=1e-12 * np.abs(ref).max())


def test_round_trip_full_gaussian_grid():
    rng = np.random.default_rng(1)
    nlat = LMAX + 1
    x, _ = np.polynomial.legendre.leggauss(nlat)
    theta = np.arccos(x[::-1])
    counts = np.full(nlat, 2 * LMAX + 2)
    phis = [0.3 * r + 2 * np.pi * np.arange(n) / n for r, n in enumerate(counts)]
    plan = RingSHT(theta, phis, counts, LMAX, quadrature="gauss_legendre")
    alm = random_alm(rng, LMAX, batch=(4,))
    back = plan.map2alm(plan.alm2map(alm))
    assert back.shape == alm.shape
    assert (back - alm).abs().max() < 1e-12


def test_analysis_matches_direct_sum():
    rng = np.random.default_rng(2)
    theta, phis, counts = reduced_gauss_grid(rng, irregular_ring=3)
    plan = RingSHT(theta, phis, counts, LMAX, quadrature="gauss_legendre")
    im = rng.standard_normal(counts.sum())
    got = plan.map2alm(im).numpy()

    w = compute_weights(theta, phis, counts, "gauss_legendre")
    th, ph = flat_coords(theta, phis, counts)
    x = np.cos(th)
    ref = []
    for m in range(LMAX + 1):
        ell = np.arange(m, LMAX + 1)
        ylm = (
            _compute_legendre_m(x, m, LMAX).real * (np.sqrt(2.0 * ell + 1.0) / (4 * np.pi))[:, None]
        )
        ref.append(ylm @ (im * w * np.exp(-1j * m * ph)))
    np.testing.assert_allclose(got, np.concatenate(ref), atol=1e-13)


def test_from_latlon_keeps_the_order_of_the_caller():
    rng = np.random.default_rng(3)
    theta, phis, counts = reduced_gauss_grid(rng)
    th, ph = flat_coords(theta, phis, counts)
    w = compute_weights(theta, phis, counts, "gauss_legendre")
    shuffle = rng.permutation(th.size)
    plan = RingSHT.from_latlon(
        th[shuffle], ph[shuffle], LMAX, convention="colatitude_rad", weights=w[shuffle]
    )
    ordered = RingSHT(theta, phis, counts, LMAX, weights=w)

    alm = random_alm(rng, LMAX)
    f = ordered.alm2map(alm)
    assert torch.allclose(plan.alm2map(alm), f[shuffle], atol=1e-12)
    im = torch.as_tensor(rng.standard_normal(th.size))
    assert torch.allclose(plan.map2alm(im[shuffle]), ordered.map2alm(im), atol=1e-13)


def test_batches_cache_and_float32_agree():
    rng = np.random.default_rng(4)
    theta, phis, counts = reduced_gauss_grid(rng)
    alm = random_alm(rng, LMAX, batch=(5,))
    ref = RingSHT(theta, phis, counts, LMAX).alm2map(alm)

    split = RingSHT(theta, phis, counts, LMAX, batch_size=2)
    # not bit-identical: the matrix products round differently with the batch size
    assert torch.allclose(split.alm2map(alm), ref, rtol=0, atol=1e-12)
    whole = RingSHT(theta, phis, counts, LMAX).map2alm(ref)
    assert torch.allclose(split.map2alm(ref), whole, rtol=0, atol=1e-13)

    cached = RingSHT(theta, phis, counts, LMAX, cache_tables=True)
    assert torch.equal(cached.alm2map(alm), ref)
    assert len(cached._tables) == LMAX + 1
    assert torch.equal(cached.alm2map(alm), ref)
    cached.clear_tables()
    assert not cached._tables

    single = RingSHT(theta, phis, counts, LMAX, dtype=torch.float32)
    f32 = single.alm2map(alm)
    assert f32.dtype == torch.float32
    assert (f32 - ref).abs().max() < 1e-4 * ref.abs().max()
    assert single.map2alm(f32).dtype == torch.complex64


def test_gradient_flows_through_both_transforms():
    rng = np.random.default_rng(5)
    theta, phis, counts = reduced_gauss_grid(rng, irregular_ring=2)
    plan = RingSHT(theta, phis, counts, LMAX, quadrature="gauss_legendre")
    alm = random_alm(rng, LMAX).requires_grad_(True)
    loss = plan.map2alm(plan.alm2map(alm)).abs().pow(2).sum()
    loss.backward()
    assert torch.isfinite(alm.grad).all() and alm.grad.abs().max() > 0


@pytest.mark.parametrize("ellipsoid", ["sphere", "WGS84"])
@pytest.mark.parametrize("nest", [True, False])
def test_healpix_plan_matches_healpix_sht(ellipsoid, nest):
    level = 3
    rng = np.random.default_rng(6)
    plan = RingSHT.healpix(level, ellipsoid=ellipsoid, nest=nest)
    assert plan.n_rings == 4 * 2**level - 1
    assert plan.n_uniform_rings == plan.n_rings
    sht = HEALPixSHT(level, dtype=torch.float64, device="cpu", ellipsoid=ellipsoid)
    assert plan.lmax == sht.lmax

    alm = random_alm(rng, plan.lmax)
    f = plan.alm2map(alm)
    assert torch.allclose(f, sht.alm2map(alm, nest=nest), atol=1e-11)
    assert torch.allclose(plan.map2alm(f), sht.map2alm(f, nest=nest), atol=1e-12)


def test_healpix_wgs84_rings_are_at_the_geodetic_latitude():
    import healpix_geo

    level = 3
    rng = np.random.default_rng(7)
    lmax = 8
    plan = RingSHT.healpix(level, lmax=lmax, ellipsoid="WGS84", nest=True)
    lon, lat = healpix_geo.nested.healpix_to_lonlat(np.arange(plan.n_pix), level, ellipsoid="WGS84")
    alm = random_alm(rng, lmax)
    ref = direct_synthesis(alm, np.radians(90.0 - lat), np.radians(lon), lmax)
    np.testing.assert_allclose(plan.alm2map(alm).numpy(), ref, atol=1e-12)

    sphere = RingSHT.healpix(level, lmax=lmax, ellipsoid="sphere", nest=True)
    assert np.abs(plan.ring_theta - sphere.ring_theta).max() > 1e-3  # up to 0.128 degree


def test_gaussian_grid_to_healpix_is_exact():
    """Analysis on a Gaussian grid, synthesis at the WGS84 cell centres."""
    import healpix_geo

    rng = np.random.default_rng(8)
    nlat = LMAX + 1
    x, _ = np.polynomial.legendre.leggauss(nlat)
    lat = np.degrees(np.arcsin(x))
    lon = np.arange(2 * LMAX + 2) * 360.0 / (2 * LMAX + 2)
    lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
    source = RingSHT.from_latlon(lat2.ravel(), lon2.ravel(), LMAX, quadrature="gauss_legendre")
    target = RingSHT.healpix(3, lmax=LMAX, ellipsoid="WGS84")

    alm = random_alm(rng, LMAX)
    on_source = source.alm2map(alm)
    on_target = target.alm2map(source.map2alm(on_source))
    hlon, hlat = healpix_geo.nested.healpix_to_lonlat(np.arange(target.n_pix), 3, ellipsoid="WGS84")
    ref = direct_synthesis(alm, np.radians(90.0 - hlat), np.radians(hlon), LMAX)
    np.testing.assert_allclose(on_target.numpy(), ref, atol=1e-11)


def test_invalid_arguments():
    rng = np.random.default_rng(9)
    theta, phis, counts = reduced_gauss_grid(rng)
    plan = RingSHT(theta, phis, counts, LMAX)
    with pytest.raises(ValueError, match="points"):
        plan.map2alm(np.zeros(3))
    with pytest.raises(ValueError, match="lmax"):
        plan.alm2map(torch.zeros(6, dtype=torch.complex128))
    with pytest.raises(ValueError, match="dtype"):
        RingSHT(theta, phis, counts, LMAX, dtype=torch.float16)
    with pytest.raises(ValueError, match="weights"):
        RingSHT(theta, phis, counts, LMAX, weights=np.ones(3))
    with pytest.raises(ValueError, match="weights"):
        RingSHT(theta, phis, counts, LMAX, weights="other")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_matches_cpu():
    rng = np.random.default_rng(10)
    theta, phis, counts = reduced_gauss_grid(rng, irregular_ring=4)
    plan = RingSHT(theta, phis, counts, LMAX, quadrature="gauss_legendre")
    alm = random_alm(rng, LMAX, batch=(2,))
    f = plan.alm2map(alm)
    f_gpu = plan.alm2map(alm.cuda())
    assert f_gpu.is_cuda and torch.allclose(f_gpu.cpu(), f, atol=1e-12)
    assert torch.allclose(plan.map2alm(f.cuda()).cpu(), plan.map2alm(f), atol=1e-13)


@pytest.mark.parametrize(
    "phi_deg",
    [
        np.arange(0.0, 11.0, 1.0),  # evenly spaced, but a 10° arc only
        np.array([0.0, 10.0]),  # two points are always evenly spaced
        np.arange(-10.0, 350.0, 30.0),  # a closed ring starting below 0
    ],
)
def test_synthesis_of_evenly_spaced_rings(phi_deg):
    from scipy.special import sph_harm_y

    from healpix_analyse.alm_latlon import alm2map_latlon

    lmax = 6
    rng = np.random.default_rng(0)
    lm = [(ell, m) for m in range(lmax + 1) for ell in range(m, lmax + 1)]
    alm = rng.normal(size=len(lm)) + 1j * rng.normal(size=len(lm))
    alm[[i for i, (_, m) in enumerate(lm) if m == 0]] = alm[
        [i for i, (_, m) in enumerate(lm) if m == 0]
    ].real
    theta = np.radians([40.0, 45.0, 50.0])
    phi = np.radians(phi_deg)

    def direct(th, ph):
        return sum(
            (a * sph_harm_y(ell, m, th, ph)).real * (1 if m == 0 else 2)
            for a, (ell, m) in zip(alm, lm)
        )

    expected = np.concatenate([direct(t, phi) for t in theta])
    got = alm2map_latlon(
        torch.tensor(alm), theta, [phi] * 3, np.full(3, len(phi)), lmax=lmax
    )
    np.testing.assert_allclose(np.asarray(got).ravel(), expected, atol=1e-10)
