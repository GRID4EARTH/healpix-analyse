"""Iterated analysis (``n_iter``) on grids without an exact quadrature (#155)."""

import numpy as np
import pytest
import torch

from healpix_analyse.alm_latlon import anafast_latlon, map2alm_latlon
from healpix_analyse.healpix_sht import HEALPixSHT
from healpix_analyse.ring_sht import RingSHT


def random_alm(rng, lmax, batch=(), slope=0.0):
    """Coefficients of real fields, amplitude ∝ (1 + ℓ)^slope; a_l0 real."""
    parts = []
    for m in range(lmax + 1):
        ell = np.arange(m, lmax + 1)
        a = rng.standard_normal(batch + (ell.size,)) + 0j
        if m > 0:
            a = a + 1j * rng.standard_normal(batch + (ell.size,))
        parts.append(a * (1.0 + ell) ** slope)
    return torch.as_tensor(np.concatenate(parts, axis=-1))


def stand_in_pl(n):
    """Ring lengths of a reduced Gaussian grid with 2n rings, north to south.

    4n·sin(θ) points rounded up to a multiple of 4, at least 18: about 65 % of
    the full grid, like N320 (66 %).  This is NOT the ECMWF table.
    """
    x, _ = np.polynomial.legendre.leggauss(2 * n)
    sin_theta = np.sqrt(1.0 - x[::-1] ** 2)
    return np.minimum(4 * n, np.maximum(18, 4 * np.ceil(n * sin_theta))).astype(np.int64)


def rel_err(a, ref):
    return float((a - ref).abs().max() / ref.abs().max())


def test_reduced_gaussian_plan_geometry():
    pl = stand_in_pl(8)
    plan = RingSHT.reduced_gaussian(pl, 15)
    assert plan.n_pix == pl.sum() and plan.n_rings == 16
    assert np.all(np.diff(plan.ring_theta) > 0)  # north to south
    x, _ = np.polynomial.legendre.leggauss(16)
    np.testing.assert_allclose(np.cos(plan.ring_theta), x[::-1], atol=1e-15)
    for n, phi in zip(pl, plan.ring_phi_list):  # eastwards from 0
        np.testing.assert_allclose(phi, 2 * np.pi * np.arange(n) / n)
    with pytest.raises(ValueError, match="pl"):
        RingSHT.reduced_gaussian(pl[:-1], 15)


def test_full_gaussian_grid_needs_no_iteration():
    plan = RingSHT.reduced_gaussian(np.full(16, 32), 15)
    alm = random_alm(np.random.default_rng(0), 15)
    assert rel_err(plan.map2alm(plan.alm2map(alm)), alm) < 1e-12


@pytest.mark.parametrize("slope", [0.0, -1.5])
def test_iterations_remove_reduced_grid_aliasing(slope):
    n, lmax = 24, 47
    plan = RingSHT.reduced_gaussian(stand_in_pl(n), lmax)
    alm = random_alm(np.random.default_rng(1), lmax, slope=slope)
    f = plan.alm2map(alm)
    errors = [rel_err(plan.map2alm(f, n_iter=k), alm) for k in range(5)]
    assert errors[0] > 1e-6  # the plain analysis aliases
    assert all(b < a for a, b in zip(errors, errors[1:]))
    assert errors[3] < errors[0] / 100


def test_n_iter_zero_is_unchanged_and_tables_are_freed():
    plan = RingSHT.reduced_gaussian(stand_in_pl(8), 15)
    f = plan.alm2map(random_alm(np.random.default_rng(2), 15, batch=(3,)))
    assert torch.equal(plan.map2alm(f, n_iter=0), plan.map2alm(f))
    plan.map2alm(f, n_iter=2)
    assert not plan._tables  # streamed: never all held at once
    plan.cache_tables = True
    plan.map2alm(f, n_iter=2)
    assert len(plan._tables) == 16  # kept when asked for


def test_iterations_with_and_without_cached_tables_agree():
    pl = stand_in_pl(8)
    f = RingSHT.reduced_gaussian(pl, 15).alm2map(
        random_alm(np.random.default_rng(4), 15, batch=(2,))
    )
    streamed = RingSHT.reduced_gaussian(pl, 15).map2alm(f, n_iter=2)
    cached = RingSHT.reduced_gaussian(pl, 15, cache_tables=True).map2alm(f, n_iter=2)
    assert torch.allclose(streamed, cached, rtol=0, atol=1e-15)


def test_iterations_agree_with_batches_and_functions():
    pl = stand_in_pl(8)
    plan = RingSHT.reduced_gaussian(pl, 15, batch_size=2)
    f = plan.alm2map(random_alm(np.random.default_rng(3), 15, batch=(5,)))
    ref = RingSHT.reduced_gaussian(pl, 15).map2alm(f, n_iter=3)
    assert torch.allclose(plan.map2alm(f, n_iter=3), ref, rtol=0, atol=1e-13)
    via_function = map2alm_latlon(
        f,
        plan.ring_theta,
        plan.ring_phi_list,
        plan.ring_counts,
        lmax=15,
        quadrature="gauss_legendre",
        n_iter=3,
    )
    assert torch.allclose(via_function, ref, rtol=0, atol=1e-13)
    cl = anafast_latlon(
        f[0],
        plan.ring_theta,
        plan.ring_phi_list,
        plan.ring_counts,
        lmax=15,
        quadrature="gauss_legendre",
        n_iter=3,
    )
    assert cl.shape == (16,)


@pytest.mark.parametrize("ellipsoid", ["sphere", "WGS84"])
def test_healpix_iterations(ellipsoid):
    level, nside = 4, 16
    lmax = int(2.5 * nside)
    alm = random_alm(np.random.default_rng(4), lmax, slope=-1.0)
    sht = HEALPixSHT(level, lmax=lmax, dtype=torch.float64, device="cpu", ellipsoid=ellipsoid)
    plan = RingSHT.healpix(level, lmax=lmax, ellipsoid=ellipsoid, nest=False)
    f = sht.alm2map(alm)
    errors = [rel_err(sht.map2alm(f, n_iter=k), alm) for k in (0, 1, 2, 4, 8)]
    assert all(b < a for a, b in zip(errors, errors[1:]))
    assert errors[-1] < 1e-6
    assert torch.equal(sht.map2alm(f, n_iter=0), sht.map2alm(f))
    # same quadrature, same scheme: RingSHT gives the same coefficients
    assert torch.allclose(plan.map2alm(f, n_iter=4), sht.map2alm(f, n_iter=4), atol=1e-11)


def test_healpix_iterations_nested_input():
    level, lmax = 3, 16
    sht = HEALPixSHT(level, lmax=lmax, dtype=torch.float64, device="cpu")
    alm = random_alm(np.random.default_rng(5), lmax)
    f_ring = sht.alm2map(alm)
    f_nest = sht.alm2map(alm, nest=True)
    assert torch.allclose(sht.map2alm(f_nest, nest=True, n_iter=3), sht.map2alm(f_ring, n_iter=3))


def test_healpix_iterations_match_healpy():
    healpy = pytest.importorskip("healpy")
    level, lmax = 3, 16
    sht = HEALPixSHT(level, lmax=lmax, dtype=torch.float64, device="cpu")
    f = sht.alm2map(random_alm(np.random.default_rng(6), lmax, slope=-1.0)).numpy()
    for n in (0, 3):
        ref = healpy.map2alm(f, lmax=lmax, iter=n, use_weights=False)
        got = sht.map2alm(f, n_iter=n).numpy()
        np.testing.assert_allclose(got, ref, atol=1e-10 * np.abs(ref).max())


def test_gradient_flows_through_iterations():
    plan = RingSHT.reduced_gaussian(stand_in_pl(8), 15)
    f = plan.alm2map(random_alm(np.random.default_rng(7), 15)).requires_grad_(True)
    plan.map2alm(f, n_iter=2).abs().pow(2).sum().backward()
    assert torch.isfinite(f.grad).all() and f.grad.abs().max() > 0


@pytest.mark.parametrize("bad", [-1, 1.5, True])
def test_invalid_n_iter(bad):
    plan = RingSHT.reduced_gaussian(stand_in_pl(8), 15)
    f = torch.zeros(plan.n_pix, dtype=torch.float64)
    with pytest.raises(ValueError, match="n_iter"):
        plan.map2alm(f, n_iter=bad)
    sht = HEALPixSHT(2, dtype=torch.float64, device="cpu")
    with pytest.raises(ValueError, match="n_iter"):
        sht.map2alm(torch.zeros(sht.n_pix, dtype=torch.float64), n_iter=bad)
