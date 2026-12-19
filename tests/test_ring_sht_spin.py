"""Spin-1 transforms on ring grids (#156) and wind from vorticity and divergence (#157)."""

import math
import warnings

import numpy as np
import pytest
import torch

from healpix_analyse.alm_latlon import alm2map_spin_latlon, map2alm_spin_latlon
from healpix_analyse.healpix_sht import _HAS_SPHERICAL, HEALPixSHT
from healpix_analyse.ring_sht import RingSHT, alm_from_ecmwf, curl_div_to_eb

requires_spin = pytest.mark.skipif(
    not _HAS_SPHERICAL,
    reason="the reference spin transforms need the optional quaternionic and spherical packages",
)

R_IFS = 6371229.0


def random_alm(rng, lmax, batch=(), slope=0.0, lmin=0):
    parts = []
    for m in range(lmax + 1):
        ell = np.arange(m, lmax + 1)
        a = rng.standard_normal(batch + (ell.size,)) + 0j
        if m > 0:
            a = a + 1j * rng.standard_normal(batch + (ell.size,))
        a = a * (1.0 + ell) ** slope
        a[..., ell < lmin] = 0
        parts.append(a)
    return torch.as_tensor(np.concatenate(parts, axis=-1))


def ell_of(lmax):
    return np.concatenate([np.arange(m, lmax + 1) for m in range(lmax + 1)]).astype(float)


def gaussian_plan(lmax, n_lon=None):
    n_lon = n_lon or 2 * lmax + 2
    n_rings = 2 * ((lmax + 2) // 2)  # at least lmax + 1, even
    return RingSHT.reduced_gaussian(np.full(n_rings, n_lon), lmax)


def stand_in_pl(n):
    """Reduced Gaussian ring lengths, about 65 % of the full grid (NOT the ECMWF table)."""
    x, _ = np.polynomial.legendre.leggauss(2 * n)
    sin_theta = np.sqrt(1.0 - x[::-1] ** 2)
    return np.minimum(4 * n, np.maximum(18, 4 * np.ceil(n * sin_theta))).astype(np.int64)


def coords(plan):
    theta = np.repeat(plan.ring_theta, plan.ring_counts)
    phi = np.concatenate(plan.ring_phi_list)
    return theta, phi


def analytic_flow(theta, phi, radius=1.0):
    """u = ∇χ + k × ∇ψ, χ ∝ Re Y_32 (ℓ=3), ψ ∝ Im Y_21 (ℓ=2); as in test_healpix_sht_divcurl."""
    s, c = np.sin(theta), np.cos(theta)
    a = radius * 10.0
    chi = a * s**2 * c * np.cos(2 * phi)
    dchi_t = a * (2 * s * c**2 - s**3) * np.cos(2 * phi)
    dchi_p = -2.0 * a * s**2 * c * np.sin(2 * phi)
    psi = a * s * c * np.sin(phi)
    dpsi_t = a * (c**2 - s**2) * np.sin(phi)
    dpsi_p = a * s * c * np.cos(phi)
    u_theta = (dchi_t - dpsi_p / s) / radius
    u_phi = (dchi_p / s + dpsi_t) / radius
    return u_phi, -u_theta, chi, psi


def rel(a, ref):
    a = a.numpy() if torch.is_tensor(a) else a
    ref = ref.numpy() if torch.is_tensor(ref) else ref
    return np.abs(a - ref).max() / np.abs(ref).max()


# ---------------------------------------------------------------------------
# spin-1 transforms
# ---------------------------------------------------------------------------


def test_round_trip_full_gaussian_grid():
    lmax = 23
    plan = gaussian_plan(lmax)
    rng = np.random.default_rng(0)
    alm_e = random_alm(rng, lmax, batch=(2,), lmin=1)
    alm_b = random_alm(rng, lmax, batch=(2,), lmin=1)
    u, v = plan.alm2map_spin(alm_e, alm_b)
    assert u.shape == v.shape == (2, plan.n_pix)
    e2, b2 = plan.map2alm_spin(u, v)
    assert rel(e2, alm_e) < 1e-12 and rel(b2, alm_b) < 1e-12


def test_analytic_flow_gives_the_potentials():
    lmax = 7
    plan = gaussian_plan(lmax)
    theta, phi = coords(plan)
    u, v, chi, psi = analytic_flow(theta, phi)
    alm_e, alm_b = plan.map2alm_spin(u, v)
    fac = torch.as_tensor(np.sqrt(ell_of(lmax) * (ell_of(lmax) + 1)))
    assert rel(alm_e, plan.map2alm(chi) * fac) < 1e-12
    assert rel(alm_b, plan.map2alm(psi) * fac) < 1e-12
    # and back
    u2, v2 = plan.alm2map_spin(alm_e, alm_b)
    assert rel(u2, u) < 1e-12 and rel(v2, v) < 1e-12


@pytest.mark.parametrize("ellipsoid", ["sphere", "WGS84"])
def test_gaussian_to_healpix_is_exact(ellipsoid):
    import healpix_geo

    lmax = 7
    source = gaussian_plan(lmax)
    u, v, _, _ = analytic_flow(*coords(source))
    alm_e, alm_b = source.map2alm_spin(u, v)
    target = RingSHT.healpix(3, lmax=lmax, ellipsoid=ellipsoid, nest=True)
    hu, hv = target.alm2map_spin(alm_e, alm_b)
    lon, lat = healpix_geo.nested.healpix_to_lonlat(np.arange(target.n_pix), 3, ellipsoid=ellipsoid)
    ru, rv, _, _ = analytic_flow(np.radians(90.0 - lat), np.radians(lon))
    assert rel(hu, ru) < 1e-12 and rel(hv, rv) < 1e-12


@requires_spin
@pytest.mark.parametrize("nest", [False, True])
def test_agrees_with_healpix_sht(nest):
    level, lmax = 3, 16
    plan = RingSHT.healpix(level, lmax=lmax, ellipsoid="sphere", nest=nest)
    sht = HEALPixSHT(level, lmax=lmax, dtype=torch.float64, device="cpu")
    rng = np.random.default_rng(1)
    alm_e = random_alm(rng, lmax, lmin=1)
    alm_b = random_alm(rng, lmax, lmin=1)
    u, v = plan.alm2map_spin(alm_e, alm_b)
    q_ref, u_ref = sht.alm2map_spin(alm_e, alm_b, spin=1, nest=nest)
    assert rel(-v, q_ref) < 1e-12 and rel(u, u_ref) < 1e-12
    e_ref, b_ref = sht.map2alm_spin(-v, u, spin=1, nest=nest)
    e2, b2 = plan.map2alm_spin(u, v)  # same equal-area quadrature
    assert rel(e2, e_ref) < 1e-11 and rel(b2, b_ref) < 1e-11


def test_divergence_sign_matches_uv_to_curl_div_convention():
    """div_ℓm = −√(ℓ(ℓ+1))/R almE_ℓm equals ∇²χ."""
    lmax = 7
    plan = gaussian_plan(lmax)
    u, v, chi, psi = analytic_flow(*coords(plan), radius=R_IFS)
    alm_e, alm_b = plan.map2alm_spin(u, v)
    ell = torch.as_tensor(ell_of(lmax))
    div = -torch.sqrt(ell * (ell + 1)) / R_IFS * alm_e
    lap_chi = -ell * (ell + 1) / R_IFS**2 * plan.map2alm(chi)
    assert rel(div, lap_chi) < 1e-12


def test_iterations_remove_reduced_grid_aliasing():
    n, lmax = 24, 47
    plan = RingSHT.reduced_gaussian(stand_in_pl(n), lmax)
    rng = np.random.default_rng(2)
    alm_e = random_alm(rng, lmax, lmin=1)
    alm_b = random_alm(rng, lmax, lmin=1)
    u, v = plan.alm2map_spin(alm_e, alm_b)
    errors = []
    for k in range(4):
        e2, b2 = plan.map2alm_spin(u, v, n_iter=k)
        errors.append(max(rel(e2, alm_e), rel(b2, alm_b)))
    assert errors[0] > 1e-6
    assert all(b < a for a, b in zip(errors, errors[1:]))
    assert errors[3] < errors[0] / 100
    assert not plan._tables


def test_functions_batches_float32_and_autograd():
    lmax = 15
    plan = RingSHT.reduced_gaussian(stand_in_pl(8), lmax, batch_size=2)
    rng = np.random.default_rng(3)
    alm_e = random_alm(rng, lmax, batch=(5,), lmin=1)
    alm_b = random_alm(rng, lmax, batch=(5,), lmin=1)
    u, v = plan.alm2map_spin(alm_e, alm_b)
    whole = RingSHT.reduced_gaussian(stand_in_pl(8), lmax)
    uw, vw = whole.alm2map_spin(alm_e, alm_b)
    assert rel(u, uw) < 1e-13 and rel(v, vw) < 1e-13

    args = (plan.ring_theta, plan.ring_phi_list, plan.ring_counts)
    uf, vf = alm2map_spin_latlon(alm_e, alm_b, *args)
    assert rel(uf, u) < 1e-13
    ef, bf = map2alm_spin_latlon(u, v, *args, lmax=lmax, quadrature="gauss_legendre")
    e2, b2 = whole.map2alm_spin(u, v)
    assert rel(ef, e2) < 1e-13 and rel(bf, b2) < 1e-13

    single = RingSHT.reduced_gaussian(stand_in_pl(8), lmax, dtype=torch.float32)
    u32, _ = single.alm2map_spin(alm_e, alm_b)
    assert u32.dtype == torch.float32 and rel(u32.double(), u) < 1e-5

    a = alm_e[0].clone().requires_grad_(True)
    uu, vv = whole.alm2map_spin(a, alm_b[0])
    (uu.pow(2).sum() + vv.pow(2).sum()).backward()
    assert torch.isfinite(a.grad).all() and a.grad.abs().max() > 0


def test_invalid_arguments():
    plan = gaussian_plan(7)
    z = torch.zeros(plan.n_pix, dtype=torch.float64)
    with pytest.raises(NotImplementedError):
        plan.map2alm_spin(z, z, spin=2)
    with pytest.raises(ValueError, match="same shape"):
        plan.map2alm_spin(z, z[:-1])


# ---------------------------------------------------------------------------
# rings at the poles
# ---------------------------------------------------------------------------


def latlon_plan_with_poles(n_lat, n_lon, lmax):
    """Regular lat/lon grid including ±90° (as ERA5 0.25°: 721 latitudes)."""
    lat = np.linspace(90.0, -90.0, n_lat)
    lon = np.arange(n_lon) * 360.0 / n_lon
    lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
    return RingSHT.from_latlon(lat2.ravel(), lon2.ravel(), lmax), lat2.ravel(), lon2.ravel()


def rotation_and_gradient(theta, phi):
    """Solid-body rotation about x (V = x̂ × r) plus ∇(sin θ cos φ): exact at the poles.

    East and north at a pole are the limits along the meridian φ.
    """
    c = np.cos(theta)
    u = -c * np.cos(phi) - np.sin(phi)
    v = np.sin(phi) - c * np.cos(phi)
    return u, v


def test_pole_rings_synthesis_matches_an_analytic_field():
    lmax = 5
    source = gaussian_plan(lmax)
    alm_e, alm_b = source.map2alm_spin(*rotation_and_gradient(*coords(source)))
    plan, lat, lon = latlon_plan_with_poles(13, 12, lmax)
    assert plan.ring_theta[0] == 0.0 and plan.ring_theta[-1] == math.pi
    u, v = plan.alm2map_spin(alm_e, alm_b)
    ru, rv = rotation_and_gradient(np.radians(90.0 - lat), np.radians(lon))
    assert rel(u, ru) < 1e-12 and rel(v, rv) < 1e-12
    at_pole = np.abs(lat) == 90.0
    assert np.abs(u.numpy()[at_pole] - ru[at_pole]).max() < 1e-12
    assert np.abs(v.numpy()[at_pole] - rv[at_pole]).max() < 1e-12


def test_pole_rings_are_the_limit_of_nearby_rings():
    lmax = 12
    rng = np.random.default_rng(6)
    alm_e = random_alm(rng, lmax, lmin=1)
    alm_b = random_alm(rng, lmax, lmin=1)
    phi = np.arange(8) * 2 * math.pi / 8
    eps = 1e-7

    def ring_values(theta):
        plan = RingSHT(np.asarray(theta), [phi] * len(theta), [8] * len(theta), lmax)
        return plan.alm2map_spin(alm_e, alm_b)

    u0, v0 = ring_values([0.0, math.pi])
    u1, v1 = ring_values([eps, math.pi - eps])
    scale = max(u0.abs().max(), v0.abs().max())
    assert scale > 1.0
    assert float((u0 - u1).abs().max()) < 1e-5 * scale
    assert float((v0 - v1).abs().max()) < 1e-5 * scale


def test_pole_rings_analysis_converges_with_iterations():
    lmax = 7
    rng = np.random.default_rng(7)
    alm_e = random_alm(rng, lmax, lmin=1)
    alm_b = random_alm(rng, lmax, lmin=1)
    plan, _, _ = latlon_plan_with_poles(4 * lmax + 1, 2 * lmax + 2, lmax)
    u, v = plan.alm2map_spin(alm_e, alm_b)
    errors = []
    for k in (0, 3, 6):
        e2, b2 = plan.map2alm_spin(u, v, n_iter=k)
        errors.append(max(rel(e2, alm_e), rel(b2, alm_b)))
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 1e-9  # trapeze weights alias; iterations remove it


# ---------------------------------------------------------------------------
# wind from vorticity and divergence
# ---------------------------------------------------------------------------


def test_curl_div_to_uv_analytic_flow_on_wgs84_healpix():
    import healpix_geo

    lmax = 7
    source = gaussian_plan(lmax)
    _, _, chi, psi = analytic_flow(*coords(source), radius=R_IFS)
    ell = torch.as_tensor(ell_of(lmax))
    lap = -ell * (ell + 1) / R_IFS**2
    alm_div = source.map2alm(chi) * lap  # div = ∇²χ
    alm_curl = source.map2alm(psi) * lap  # curl = ∇²ψ

    target = RingSHT.healpix(3, lmax=lmax, ellipsoid="WGS84", nest=True)
    u, v = target.curl_div_to_uv(alm_curl=alm_curl, alm_div=alm_div, radius=R_IFS)
    lon, lat = healpix_geo.nested.healpix_to_lonlat(np.arange(target.n_pix), 3, ellipsoid="WGS84")
    ru, rv, _, _ = analytic_flow(np.radians(90.0 - lat), np.radians(lon), radius=R_IFS)
    assert rel(u, ru) < 1e-12 and rel(v, rv) < 1e-12

    # the wind scales with the radius for given vorticity and divergence
    u2, _ = target.curl_div_to_uv(alm_curl=alm_curl, alm_div=alm_div, radius=2 * R_IFS)
    assert rel(u2, 2 * u) < 1e-12


def test_curl_div_to_eb_inverts_the_forward_relation():
    lmax = 12
    rng = np.random.default_rng(4)
    alm_e = random_alm(rng, lmax, batch=(3,), lmin=1)
    alm_b = random_alm(rng, lmax, batch=(3,), lmin=1)
    ell = torch.as_tensor(ell_of(lmax))
    fac = -torch.sqrt(ell * (ell + 1)) / R_IFS  # as in HEALPixSHT.uv_to_curl_div
    e2, b2 = curl_div_to_eb(alm_curl=alm_b * fac, alm_div=alm_e * fac, radius=R_IFS)
    assert rel(e2, alm_e) < 1e-13 and rel(b2, alm_b) < 1e-13


def test_curl_div_to_eb_promotes_to_the_common_dtype():
    lmax = 6
    rng = np.random.default_rng(8)
    curl = random_alm(rng, lmax, lmin=1)
    div = random_alm(rng, lmax, lmin=1) * (1.0 + 1e-12)  # digits lost in complex64
    e, b = curl_div_to_eb(alm_curl=curl.to(torch.complex64), alm_div=div, radius=R_IFS)
    assert e.dtype == b.dtype == torch.complex128
    e_ref, _ = curl_div_to_eb(alm_curl=curl, alm_div=div, radius=R_IFS)
    assert torch.equal(e, e_ref)  # the divergence is not truncated
    e32, _ = curl_div_to_eb(
        alm_curl=curl.to(torch.complex64), alm_div=div.to(torch.complex64), radius=R_IFS
    )
    assert e32.dtype == torch.complex64
    real, _ = curl_div_to_eb(alm_curl=curl.real, alm_div=div.real, radius=R_IFS)
    assert real.dtype == torch.complex128


def test_curl_div_to_eb_mean_and_arguments():
    lmax = 4
    a = random_alm(np.random.default_rng(5), lmax, lmin=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        curl_div_to_eb(alm_curl=a, alm_div=a, radius=R_IFS)  # zero mean: silent
    b = a.clone()
    b[0] = 1.0
    with pytest.warns(UserWarning, match="global mean"):
        e, _ = curl_div_to_eb(alm_curl=a, alm_div=b, radius=R_IFS)
    assert e[0] == 0
    with pytest.raises(TypeError):
        curl_div_to_eb(a, a, R_IFS)  # keyword-only
    with pytest.raises(ValueError, match="radius"):
        curl_div_to_eb(alm_curl=a, alm_div=a, radius=-1.0)


# ---------------------------------------------------------------------------
# ECMWF coefficients (assumed convention, explicit parameters)
# ---------------------------------------------------------------------------


def ecmwf_synthesis(x, truncation, theta, phi):
    """f = Σ_m Σ_n X_n^m P̄_n^|m|(cos θ) e^{imφ} with ½∫P̄² = 1, no Condon-Shortley phase.

    Written independently of the package, from scipy's associated Legendre
    functions (which carry the Condon-Shortley phase, removed here).
    """
    from scipy.special import factorial, lpmv

    mu = np.cos(theta)
    f = np.zeros_like(theta)
    k = 0
    for m in range(truncation + 1):
        for n in range(m, truncation + 1):
            norm = math.sqrt((2 * n + 1) * factorial(n - m) / factorial(n + m))
            p = (-1) ** m * norm * lpmv(m, n, mu)
            term = x[k] * p * np.exp(1j * m * phi)
            f += term.real if m == 0 else 2.0 * term.real
            k += 1
    return f


def test_alm_from_ecmwf_matches_an_independent_ecmwf_synthesis():
    pytest.importorskip("scipy")
    t = 10
    rng = np.random.default_rng(6)
    x = random_alm(rng, t).numpy()
    plan = gaussian_plan(t)
    theta, phi = coords(plan)
    ref = ecmwf_synthesis(x, t, theta, phi)
    got = plan.alm2map(alm_from_ecmwf(x, t))
    assert rel(got, ref) < 1e-12
    # with the opposite assumptions the field is wrong: the parameters matter
    wrong = plan.alm2map(alm_from_ecmwf(x, t, condon_shortley=False))
    assert rel(wrong, ref) > 0.1


def test_alm_from_ecmwf_layouts():
    t = 3
    x = random_alm(np.random.default_rng(7), t, batch=(2,)).numpy()
    interleaved = np.stack([x.real, x.imag], axis=-1).reshape(2, -1)
    assert torch.allclose(alm_from_ecmwf(interleaved, t), alm_from_ecmwf(x, t))
    a = alm_from_ecmwf(x, t, normalisation=1.0, condon_shortley=False)
    assert torch.allclose(a, torch.as_tensor(x))
    with pytest.raises(ValueError, match="2K"):
        alm_from_ecmwf(interleaved[:, :-1], t)
