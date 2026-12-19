# `alm_latlon` — spherical harmonics on lat/lon grids

> **Module** `healpix_analyse.alm_latlon`  
> **Dependencies** `numpy` and `torch` (the examples use `healpix-geo` to get
> HEALPix cell centres)  
> **Pages** this guide, with the reference details at the end ·
> [Mathematics](alm_latlon_maths.md)

```{include} ../_generated/glance/alm_latlon.md
```

---

## Installation

`alm_latlon` ships as a single file inside the `healpix_analyse` package.
No extra dependency beyond `numpy` and `torch` is required. All six
functions are exported from `healpix_analyse`.

```python
from healpix_analyse.alm_latlon import (
    build_rings_from_latlon,
    compute_weights,
    map2alm_latlon,
    alm2map_latlon,
    anafast_latlon,
    grid_summary,
)
```

---

## The four-line workflow

Every use of `alm_latlon` follows the same pattern regardless of the grid type:

```
1.  build_rings_from_latlon   →  ring_theta, ring_phi_list, ring_counts, sort_idx
2.  im_sorted = im[sort_idx]  →  reorder your map into ring order
3.  map2alm_latlon  /  anafast_latlon  →  alm  /  Cl
4.  alm2map_latlon  (optional)  →  reconstructed map
```

---

## Example 1 — HEALPix pixels (validation against healpy)

```{note}
`healpy` appears here, and only here, because this example exists to
cross-check our spectrum against a reference implementation. It is not a
dependency of `healpix-analyse`: every other example takes its geometry
from `healpix-geo`.
```

The simplest way to check correctness is to use HEALPix pixel coordinates.

```python
import numpy as np
import healpy as hp
from healpix_analyse.alm_latlon import build_rings_from_latlon, anafast_latlon

nside = 64
npix = 12 * nside**2
lmax = 3 * nside - 1  # same default as healpy

# Simulate a random map
np.random.seed(0)
im = np.random.randn(npix)

# Step 1 — build rings from HEALPix pixel coordinates (ring order)
theta, phi = hp.pix2ang(nside, np.arange(npix))  # colatitude, longitude in radians
ring_theta, ring_phi_list, ring_counts, sort_idx = build_rings_from_latlon(
    theta, phi, convention="colatitude_rad"  # default, no conversion needed
)

# Step 2 — compute Cl
# HEALPix is an equal-area grid → use quadrature="equal_area"
cl = anafast_latlon(
    im[sort_idx],
    ring_theta,
    ring_phi_list,
    ring_counts,
    lmax=lmax,
    quadrature="equal_area",
)

# Reference
cl_hp = hp.anafast(im, lmax=lmax)

# Both Cl arrays should agree to within numerical precision
import matplotlib.pyplot as plt

ell = np.arange(lmax + 1)
plt.loglog(ell[2:], cl.numpy()[2:], label="anafast_latlon")
plt.loglog(ell[2:], cl_hp[2:], label="healpy.anafast", ls="--")
plt.xlabel("ℓ")
plt.ylabel("Cℓ")
plt.legend()
plt.show()
```

---

## Example 2 — ERA5 / ECMWF Gaussian grid

ERA5 data comes on a **Gaussian grid** where latitudes are the zeros of a
Legendre polynomial.  The `"gauss_legendre"` quadrature rule must be used —
any other rule introduces oscillations at high ℓ (see Part 2 for the reason).

```python
import numpy as np
import xarray as xr
from healpix_analyse.alm_latlon import build_rings_from_latlon, anafast_latlon

# Load an ERA5 field (e.g. surface temperature, single level)
ds = xr.open_dataset("era5_t2m.nc")
t2m = ds["t2m"].values.ravel()  # shape [N]
lat = ds["latitude"].values  # 1-D, geographic degrees [-90, +90]
lon = ds["longitude"].values  # 1-D, degrees [0, 360]

# Broadcast to pixel arrays if the field is on a 2-D (lat × lon) grid
lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
lat_flat = lat2d.ravel()
lon_flat = lon2d.ravel()

# Step 1 — build rings
ring_theta, ring_phi_list, ring_counts, sort_idx = build_rings_from_latlon(
    lat_flat, lon_flat, convention="geographic_deg"  # ERA5 uses geographic degrees
)

# Step 2 — compute Cl with Gauss-Legendre quadrature
lmax = 2 * len(ring_theta)  # safe upper bound for a Gaussian grid
cl = anafast_latlon(
    t2m[sort_idx],
    ring_theta,
    ring_phi_list,
    ring_counts,
    lmax=lmax,
    quadrature="gauss_legendre",  # mandatory for Gaussian grids
)

ell = np.arange(lmax + 1)
import matplotlib.pyplot as plt

plt.loglog(ell[2:], cl.numpy()[2:])
plt.xlabel("ℓ")
plt.ylabel("Cℓ  [K²]")
plt.title("ERA5 T2m power spectrum")
plt.show()
```

---

## Example 3 — Regular lat/lon grid

A grid with equally-spaced latitudes and longitudes (e.g. from a global
atmospheric model output on a regular 0.5° grid).

```python
import numpy as np
from healpix_analyse.alm_latlon import build_rings_from_latlon, anafast_latlon

# Build a regular 1° global grid
dlat, dlon = 1.0, 1.0
lat_1d = np.arange(-90 + dlat / 2, 90, dlat)  # geographic degrees, N→S
lon_1d = np.arange(0, 360, dlon)  # degrees, 0→360

lat2d, lon2d = np.meshgrid(lat_1d, lon_1d, indexing="ij")
lat_flat = lat2d.ravel()
lon_flat = lon2d.ravel()

np.random.seed(1)
im = np.random.randn(len(lat_flat))

ring_theta, ring_phi_list, ring_counts, sort_idx = build_rings_from_latlon(
    lat_flat, lon_flat, convention="geographic_deg"
)

# Trapezoidal rule is fine for a regular grid
lmax = 180
cl = anafast_latlon(
    im[sort_idx],
    ring_theta,
    ring_phi_list,
    ring_counts,
    lmax=lmax,
    quadrature="trapeze",
)
print(cl.shape)  # torch.Size([181])
```

---

## Example 4 — Getting the alm coefficients

When you need the individual alm coefficients (e.g. for filtering, cross-spectra,
or further processing):

```python
from healpix_analyse.alm_latlon import map2alm_latlon
import numpy as np
from healpix_geo import nested

depth = 5  # nside = 32
npix = 12 * 4**depth
im = np.random.randn(npix)
lmax = 3 * 2**depth

lon, lat = nested.healpix_to_lonlat(np.arange(npix, dtype=np.uint64), depth)
theta, phi = np.radians(90.0 - lat), np.radians(lon)
ring_theta, ring_phi_list, ring_counts, sort_idx = build_rings_from_latlon(
    theta, phi, convention="colatitude_rad"
)

alm = map2alm_latlon(
    im[sort_idx],
    ring_theta,
    ring_phi_list,
    ring_counts,
    lmax=lmax,
    quadrature="equal_area",
)

# alm is a complex128 torch.Tensor of shape [n_alm]
# n_alm = sum(lmax - m + 1 for m in range(lmax+1))
print(alm.shape)  # torch.Size([n_alm])
print(alm.dtype)  # torch.complex128
print(alm[:3])  # a_00, a_10, a_20  (m=0 block)
```

---

## Example 5 — Round-trip analysis / synthesis

`alm2map_latlon` reconstructs the map from its alm coefficients. For a
field band-limited to $\ell \leq \ell_{\max}$ and an exact quadrature
(Gauss-Legendre rings with uniform longitudes, $N_r \geq 2\ell_{\max} + 1$)
the round trip returns the map to rounding error. Here the field is white
noise on a HEALPix grid, so the residual measures the power above `lmax` and
the quadrature error of `"equal_area"`.

```python
from healpix_analyse.alm_latlon import map2alm_latlon, alm2map_latlon
import numpy as np
from healpix_geo import nested

depth = 5  # nside = 32
npix = 12 * 4**depth
lmax = 3 * 2**depth
im = np.random.randn(npix)

lon, lat = nested.healpix_to_lonlat(np.arange(npix, dtype=np.uint64), depth)
theta, phi = np.radians(90.0 - lat), np.radians(lon)
ring_theta, ring_phi_list, ring_counts, sort_idx = build_rings_from_latlon(
    theta, phi, convention="colatitude_rad"
)

im_sorted = im[sort_idx]

# Analysis
alm = map2alm_latlon(
    im_sorted, ring_theta, ring_phi_list, ring_counts, lmax=lmax, quadrature="equal_area"
)

# Synthesis (same grid)
im_rec = alm2map_latlon(alm, ring_theta, ring_phi_list, ring_counts)  # lmax deduced from alm

residual = im_rec.numpy() - im_sorted
print(f"Max |residual| : {np.abs(residual).max():.2e}")
print(f"RMS  residual  : {np.std(residual):.2e}")
```

---

## Example 6 — Batch maps

All transform functions support a leading batch dimension, so you can process
many maps in a single call:

```python
import numpy as np
from healpix_geo import nested
from healpix_analyse.alm_latlon import build_rings_from_latlon, anafast_latlon

depth = 6  # nside = 64
B = 50  # number of maps
lmax = 3 * 2**depth
npix = 12 * 4**depth

# Batch of B independent maps, shape [B, npix]
im_batch = np.random.randn(B, npix)

lon, lat = nested.healpix_to_lonlat(np.arange(npix, dtype=np.uint64), depth)
theta, phi = np.radians(90.0 - lat), np.radians(lon)
ring_theta, ring_phi_list, ring_counts, sort_idx = build_rings_from_latlon(
    theta, phi, convention="colatitude_rad"
)

# Apply sort_idx along the pixel axis
cl_batch = anafast_latlon(
    im_batch[:, sort_idx],
    ring_theta,
    ring_phi_list,
    ring_counts,
    lmax=lmax,
    quadrature="equal_area",
)
print(cl_batch.shape)  # torch.Size([50, lmax+1])

# Mean spectrum across realisations
cl_mean = cl_batch.mean(dim=0)
```

---

## Example 7 — Inspecting the grid

`grid_summary` prints a diagnostic before committing to a long computation:

```python
from healpix_analyse.alm_latlon import build_rings_from_latlon, grid_summary
import numpy as np
from healpix_geo import nested

depth = 7  # nside = 128
npix = 12 * 4**depth
lon, lat = nested.healpix_to_lonlat(np.arange(npix, dtype=np.uint64), depth)
theta, phi = np.radians(90.0 - lat), np.radians(lon)
ring_theta, ring_phi_list, ring_counts, _ = build_rings_from_latlon(
    theta, phi, convention="colatitude_rad"
)

info = grid_summary(ring_theta, ring_phi_list, ring_counts, lmax=3 * 2**depth)
```

Example output:
```
=== Grid summary  (lmax=384) ===
  Total pixels      : 196608
  Latitude rings    : 511
  Uniform rings     : 511/511  (FFT acceleration)
  θ range           : [0.365°, 179.635°]
  Pixels/ring       : min=4, max=512, mean=384.8
  n_alm             : 74305
  Cost estimate     : 1.72e+06 ops  (FFT: 1.72e+06, DFT: 0.00e+00)
```

---

## Choosing the right `quadrature`

| Grid type | `quadrature` | Notes |
|-----------|-------------|-------|
| HEALPix (any `nside`) | `"equal_area"` | All pixels have the same area. |
| Regular lat/lon (equidistant θ) | `"trapeze"` | Trapezoidal rule works well. |
| **ERA5, ECMWF, IFS, ARPEGE, GFS** | `"gauss_legendre"` | Mandatory — eliminates Cℓ oscillations at high ℓ. |
| Custom explicit weights | pass `weights=` array | `quadrature` is ignored. |

> **Symptom of wrong quadrature:** regular oscillations in Cℓ that grow
> towards high ℓ.  If you see this pattern, switch to `"gauss_legendre"`.

---

## Coordinate convention quick reference

`build_rings_from_latlon` accepts four input conventions via the `convention` argument:

| `convention` | `lat` | `lon` |
|---|---|---|
| `"colatitude_rad"` *(default)* | colatitude θ, radians, 0 → π | longitude φ, radians, 0 → 2π |
| `"colatitude_deg"` | colatitude θ, degrees, 0° → 180° | longitude φ, degrees, 0° → 360° |
| `"geographic_rad"` | geographic latitude, radians, −π/2 → +π/2 | longitude, radians, −π → +π or 0 → 2π |
| `"geographic_deg"` | geographic latitude, degrees, −90° → +90° | longitude, degrees, −180° → +180° or 0° → 360° |

All conventions convert internally to colatitude + longitude in radians.

---

## Reusing a grid: `RingSHT`

`map2alm_latlon` and `alm2map_latlon` prepare the grid and compute the
Legendre functions at every call. When the same grid is used more than once,
build a `RingSHT` plan and call its methods:

```python
import torch
from healpix_analyse import RingSHT

# Source: a Gaussian grid, points in any order (here as read from a file)
source = RingSHT.from_latlon(lat_deg, lon_deg, lmax=639, quadrature="gauss_legendre")

# Target: the cell centres of a WGS84 HEALPix grid, NESTED order
target = RingSHT.healpix(level=8, lmax=639, ellipsoid="WGS84", nest=True)

fields = torch.as_tensor(era5_values)  # [time, level, n_points]
alm = source.map2alm(fields)  # [time, level, n_alm]
on_healpix = target.alm2map(alm)  # [time, level, 12 * 4**8]
```

- Maps are in the order of the points given to `from_latlon`; no `sort_idx`
  is needed.
- `RingSHT.healpix` places each ring at `90° −` the latitude that
  `healpix_geo` gives for the ellipsoid, which is the geodetic latitude on
  WGS84 (up to 0.128° away from the latitude of the same ring on a sphere).
  The synthesis evaluates the field at these latitudes, so it is exact for
  coefficients analysed on a grid whose latitudes are geodetic. The analysis
  on a HEALPix grid stays approximate (`quadrature="equal_area"` by default).
- Leading dimensions are batch dimensions. Batches are split in groups of
  `batch_size` maps (64 by default); the ring spectra of one map at
  `lmax = 639` take 10.5 MiB on a level-8 grid.
- The Legendre functions are recomputed at every call, one azimuthal order at
  a time (about 9 s on one CPU at `lmax = 639` for the 1023 rings of level 8,
  whatever the batch). `cache_tables=True` keeps them: one real table of
  `n_alm × n_rings` values, 1.7 GB in float64 for that grid; a further call
  then takes about 0.1 s per map.
- The computation follows the device of the input and is differentiable.

### Reduced Gaussian grids and iterated analysis

`RingSHT.reduced_gaussian(pl, lmax)` builds the plan of a reduced Gaussian
grid from its ring lengths `pl` (north to south, as in the `pl` array of a
GRIB message: 640 rings for N320). Points run eastwards from 0° on each ring;
check this order on a real field.

On a reduced grid the rings near the poles have fewer than `2·lmax + 1`
points, and the plain analysis aliases high orders onto low ones. On HEALPix
grids the equal-area weight is not an exact quadrature either. In both cases
`map2alm(im, n_iter=3)` repeats `a ← a + A(f − S a)` (as
`healpy.map2alm(iter=3)`): each iteration costs one synthesis and one
analysis, and divides the error by about 8 on a reduced test grid and about 5
on HEALPix at `lmax = 2.5·nside`, for fields band-limited to `lmax`. Power
above `lmax` cannot be recovered. The iterations follow `cache_tables`: by
default the Legendre tables are recomputed one order at a time in each of the
`2·n_iter + 1` passes, which keeps the memory low; `cache_tables=True`
computes them once and reuses them, which is faster but holds all of them
(about 1 GB in float64 for N320 at `lmax = 639`). Both give the same
coefficients.

```python
plan = RingSHT.reduced_gaussian(pl, lmax=639)  # pl: 640 ring lengths of N320
alm = plan.map2alm(fields, n_iter=3)
```

### Vector fields (spin 1)

The east and north components of a wind or a stress are not two scalar
fields: their frame turns from point to point. `map2alm_spin(u, v)` writes the
field as `V = ∇χ + k × ∇ψ` and returns `almE = √(ℓ(ℓ+1))·χ_ℓm` and
`almB = √(ℓ(ℓ+1))·ψ_ℓm` (unit sphere); `alm2map_spin(almE, almB)` returns
`(u, v)`. These are the E and B coefficients of
`HEALPixSHT.map2alm_spin(Q, U, spin=1)` with `Q = −v`, `U = u`. The tables
come from the scalar Legendre recurrence (no extra dependency); `n_iter`
works as for scalars.

Grids with a ring at a pole (a regular lat/lon grid including ±90°, such as
ERA5 at 0.25° with 721 latitudes) are accepted. East and north are not defined
at the pole itself: the value at longitude φ is the limit along the meridian
φ, in the east/north frame of that meridian (only the order m = 1 contributes
there). A rotation about the x axis, for example, has `u = −cos φ`,
`v = sin φ` at the North Pole.

```python
source = RingSHT.reduced_gaussian(pl, lmax=639)
target = RingSHT.healpix(level=8, lmax=639, ellipsoid="WGS84")
alm_e, alm_b = source.map2alm_spin(u10, v10, n_iter=3)
u_hpx, v_hpx = target.alm2map_spin(alm_e, alm_b)  # east, north at the cell centres
```

### Wind from vorticity and divergence

ERA5 archives vorticity and divergence on pressure levels as T639
coefficients. `curl_div_to_eb(alm_curl=..., alm_div=..., radius=...)` turns
them into `(almE, almB)` with `almE = −R·div / √(ℓ(ℓ+1))` and
`almB = −R·curl / √(ℓ(ℓ+1))` (the ℓ = 0 terms are dropped, with a warning if
they are not small); `RingSHT.curl_div_to_uv` does it and the synthesis in one
call. No analysis is involved, so the result is exact at the cell centres.

```python
alm_vo = alm_from_ecmwf(vo_values, truncation=639)  # see the warning below
alm_d = alm_from_ecmwf(d_values, truncation=639)
u, v = target.curl_div_to_uv(alm_curl=alm_vo, alm_div=alm_d, radius=6371229.0)
```

`alm_from_ecmwf` assumes the IFS convention (Legendre functions normalised to
`½ ∫ P̄² dμ = 1`, no Condon-Shortley phase), hence `a_ℓm = √(4π)·(−1)^m·X_ℓ^m`.
The factor and the sign are keyword arguments (`normalisation`,
`condon_shortley`). Check them, and the radius, on one real field before
production, for example against the `u`, `v` that MARS puts on the same grid.

The docstrings are in the API reference
({doc}`/autoapi/healpix_analyse/ring_sht/index`).

---

## Reference details

The docstrings are in the API reference ({doc}`/autoapi/healpix_analyse/alm_latlon/index`);
this section keeps the conventions, rules and error tables that are not in
them.

### Overview

| Function | Purpose |
|----------|---------|
| [`build_rings_from_latlon`](#build_rings_from_latlon) | Sort a flat pixel list into iso-latitude rings |
| [`compute_weights`](#compute_weights) | Compute per-pixel quadrature weights |
| [`map2alm_latlon`](#map2alm_latlon) | Map → spherical harmonic coefficients |
| [`alm2map_latlon`](#alm2map_latlon) | Spherical harmonic coefficients → map |
| [`anafast_latlon`](#anafast_latlon) | Map → angular power spectrum |
| [`grid_summary`](#grid_summary) | Print a diagnostic summary of the grid |

---

### `build_rings_from_latlon`

```python
ring_theta, ring_phi_list, ring_counts, sort_idx = build_rings_from_latlon(
    lat, lon, atol=1e-10, convention="colatitude_rad"
)
```

Group a flat list of $N$ pixels into iso-latitude rings, sorted by colatitude.

This is the **mandatory first step** before any transform call.  The function
sorts pixels by colatitude (then longitude) and identifies contiguous groups
whose colatitude values agree within `atol`.

#### Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `lat` | array-like `[N]` | — | Latitude or colatitude of each pixel. Unit and sign depend on `convention`. |
| `lon` | array-like `[N]` | — | Longitude of each pixel. Unit depends on `convention`. |
| `atol` | `float` | `1e-10` | Angular tolerance in **radians** (after conversion) to merge two pixels into the same ring. Increase to `1e-6` when coordinates come from single-precision data or are read from a GRIB/NetCDF file with limited decimal places. |
| `convention` | `str` | `"colatitude_rad"` | Coordinate convention (see table below). |

#### Coordinate conventions

| `convention` | `lat` | `lon` |
|---|---|---|
| `"colatitude_rad"` *(default)* | colatitude $\theta$, radians, $0 \to \pi$ | longitude $\phi$, radians, $0 \to 2\pi$ |
| `"colatitude_deg"` | colatitude $\theta$, degrees, $0° \to 180°$ | longitude $\phi$, degrees, $0° \to 360°$ |
| `"geographic_rad"` | geographic latitude, radians, $-\pi/2 \to +\pi/2$ | longitude, radians, $-\pi \to +\pi$ or $0 \to 2\pi$ |
| `"geographic_deg"` | geographic latitude, degrees, $-90° \to +90°$ | longitude, degrees, $-180° \to +180°$ or $0° \to 360°$ |

All conventions convert internally to colatitude + longitude in radians before
any further processing.

#### Returns

| Name | Type | Description |
|------|------|-------------|
| `ring_theta` | `np.ndarray [R]`, float64 | Colatitude $\theta_r$ in **radians** of each ring, sorted in ascending order (North pole first). |
| `ring_phi_list` | `list` of `np.ndarray [N_r]` | Longitudes $\phi_j$ in **radians** for each ring. |
| `ring_counts` | `np.ndarray [R]`, int64 | Number of pixels $N_r$ in each ring. |
| `sort_idx` | `np.ndarray [N]`, int64 | Permutation index. Apply as `im_sorted = im[sort_idx]` to put a flat map into ring order before passing it to any transform function. |

#### Raises

`ValueError` — if `convention` is not one of the four accepted strings.

#### Notes

- Pixels within the same ring do **not** need to be pre-sorted in longitude;
  `build_rings_from_latlon` sorts them internally.
- Pixels at different colatitudes that differ by less than `atol` are merged
  into the same ring.  If two rings are spuriously merged, decrease `atol` or
  ensure the input coordinates are in `float64`.

---

### `compute_weights`

```python
weights = compute_weights(ring_theta, ring_phi_list, ring_counts, quadrature="trapeze")
```

Compute per-pixel quadrature weights in steradians such that:

$$
\int f \, d\Omega \approx \sum_{i} f_i \, w_i
$$

The weights are the product of a colatitude weight $w_r^\theta$ (ring-level) and
a longitude weight $w_j^\phi$ (pixel-level within the ring).

#### Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `ring_theta` | `np.ndarray [R]` | — | Colatitudes in radians (output of `build_rings_from_latlon`). |
| `ring_phi_list` | `list` of `np.ndarray` | — | Longitudes in radians per ring. |
| `ring_counts` | `np.ndarray [R]` | — | Number of pixels per ring. |
| `quadrature` | `str` | `"trapeze"` | Quadrature rule for the colatitude integral. See table below. |

#### Quadrature rules

| `quadrature` | Colatitude weight $w_r^\theta$ | Accuracy | Best for |
|---|---|---|---|
| `"trapeze"` | $\sin(\theta_r) \cdot \Delta\theta_r$ (trapezoidal) | $O(\Delta\theta^2)$ | Regular grids, HEALPix |
| `"gauss_legendre"` | Gauss-Legendre weight $w_r^{\text{GL}}$ | Exact for $\ell \leq 2R-1$ | **ERA5, ECMWF, IFS, ARPEGE** |
| `"equal_area"` | $4\pi / N_{\text{total}}$ (uniform) | Exact for equal-area grids | HEALPix |

For the longitude direction, the weights are:
- **Uniform ring:** $w_j^\phi = 2\pi / N_r$ (exact rectangle rule).
- **Irregular ring:** wrapped trapezoidal rule on the sorted longitudes.

#### Returns

| Name | Type | Description |
|------|------|-------------|
| `weights` | `np.ndarray [N_total]`, float64 | Per-pixel weights in steradians, in ring order (same order as a map reindexed by `sort_idx`). |

#### Raises

- `ValueError` — if `quadrature` is not one of the three accepted strings.
- `UserWarning` — when `quadrature="gauss_legendre"` and the provided
  colatitudes deviate from the expected Gauss-Legendre nodes by more than
  $10^{-6}$ (the comparison is made on $\cos\theta$).

---

### `map2alm_latlon`

```python
alm = map2alm_latlon(
    im,
    ring_theta,
    ring_phi_list,
    ring_counts,
    lmax=64,
    weights=None,
    quadrature="trapeze",
    limit_range=1e10,
)
```

Compute spherical harmonic coefficients $a_{\ell m}$ from a map.

The transform follows the orthonormal convention (same as `healpy.map2alm`):

$$
a_{\ell m} = \int f(\theta, \phi) \, Y_{\ell m}^*(\theta, \phi) \, d\Omega
$$

The algorithm performs two sequential steps:
1. **Longitude DFT** (per ring): FFT + phase shift for uniform rings, direct DFT for irregular rings.
2. **Legendre projection** (over rings): for each $m$, projects the ring Fourier
   coefficients onto normalised associated Legendre polynomials.

#### Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `im` | array-like or `torch.Tensor`, shape `[..., N_total]` | — | Map values in ring order. **Apply `sort_idx`** from `build_rings_from_latlon` first. A leading batch dimension `[B, N_total]` is supported. |
| `ring_theta` | `np.ndarray [R]` | — | Colatitudes in radians. |
| `ring_phi_list` | `list` of `np.ndarray` or flat `np.ndarray [N_total]` | — | Longitudes in radians per ring. |
| `ring_counts` | `np.ndarray [R]` | — | Number of pixels per ring. |
| `lmax` | `int` | `64` | Maximum multipole $\ell_{\max}$. Same default in `anafast_latlon` and `grid_summary`; `alm2map_latlon` deduces it from the length of `alm`. |
| `weights` | `np.ndarray [N_total]`, `None`, or `"uniform"` | `None` | Per-pixel quadrature weights. `None`: computed automatically. `"uniform"`: $w_i = 1/N_{\text{total}}$. Any array: used as-is (ignores `quadrature`). |
| `quadrature` | `str` | `"trapeze"` | Quadrature rule passed to `compute_weights`. Ignored when `weights` is not `None`. |
| `limit_range` | `float` | `1e10` | Overflow guard in the Legendre recurrence. |

#### Returns

| Name | Type | Description |
|------|------|-------------|
| `alm` | `torch.Tensor`, shape `[..., n_alm]`, `complex128` | Spherical harmonic coefficients. $n_{\text{alm}} = ({\ell_{\max}+1})(\ell_{\max}+2)/2$. |

#### Memory layout

Coefficients are stored in order of increasing $m$, then increasing $\ell$ within each $m$-block:

```
Index:   0          1          ...    lmax      lmax+1      lmax+2     ...
Coeff:   a_{0,0}    a_{1,0}    ...    a_{L,0}   a_{1,1}     a_{2,1}   ...
          m=0 block (L+1 entries)      m=1 block (L entries)
```

This layout matches `healpy.map2alm` exactly.

To extract $a_{\ell m}$:
```python
def alm_index(ell, m, lmax):
    offset = sum(lmax - mp + 1 for mp in range(m))
    return offset + (ell - m)


a_32 = alm[alm_index(3, 2, lmax)]  # a_{3,2}
```

#### Notes

- The output is `complex128` regardless of the input dtype.
- A 1-D input `im` is treated as an unbatched map; the batch dimension is removed
  from the output automatically.
- `lmax` should not exceed $3 \times n_{\text{side}} - 1$ for HEALPix grids.

---

### `alm2map_latlon`

```python
im_out = alm2map_latlon(
    alm,
    ring_theta,
    ring_phi_list,
    ring_counts,
    lmax=None,
    limit_range=1e10,
)
```

Reconstruct a real map from spherical harmonic coefficients (synthesis, the
inverse of `map2alm_latlon` for band-limited fields).

$$
f(\theta_r, \phi_j) = \text{Re}\!\left[
\sum_{m=0}^{\ell_{\max}} c_m \, \tilde{F}_r(m) \, e^{im\phi_j}
\right], \quad
\tilde{F}_r(m) = \sum_{\ell=m}^{\ell_{\max}} a_{\ell m} \, Y_{\ell m}(\theta_r, 0),
\quad c_0 = 1, \; c_{m>0} = 2
$$

The factor $c_m = 2$ accounts for the coefficients $m < 0$ of a real field,
$a_{\ell,-m} = (-1)^m a_{\ell m}^*$, which are not stored.

#### Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `alm` | `torch.Tensor`, shape `[..., n_alm]`, complex | — | Coefficients in the layout produced by `map2alm_latlon`. |
| `ring_theta` | `np.ndarray [R]` | — | Colatitudes in radians of the **target** grid. |
| `ring_phi_list` | `list` of `np.ndarray` or flat `np.ndarray [N_total]` | — | Longitudes in radians of the target grid. |
| `ring_counts` | `np.ndarray [R]` | — | Number of pixels per ring of the target grid. |
| `lmax` | `int` or `None` | `None` | Maximum multipole used when computing the alm. `None`: deduced from `n_alm` $= (\ell_{\max}+1)(\ell_{\max}+2)/2$. A value that does not match the length of `alm` raises `ValueError`. |
| `limit_range` | `float` | `1e10` | Overflow guard in the Legendre recurrence. |

#### Returns

| Name | Type | Description |
|------|------|-------------|
| `im_out` | `torch.Tensor`, shape `[..., N_total]`, `float64` | Reconstructed map values in ring order. |

#### Notes

- The target grid (defined by `ring_theta`, `ring_phi_list`, `ring_counts`) can
  differ from the analysis grid.  This allows, for example, analysing on an ERA5
  grid and synthesising on a finer regular grid.
- Uniform rings are synthesised with one FFT per ring length; a ring with fewer
  points than $2\ell_{\max}+1$ is handled by folding the modes modulo its length,
  which is exact. Irregular rings use a direct sum ($O(N_r \cdot \ell_{\max})$ per ring).
- The output is a real tensor (imaginary parts from numerical noise are discarded).

---

### `anafast_latlon`

```python
cl = anafast_latlon(
    im,
    ring_theta,
    ring_phi_list,
    ring_counts,
    lmax=64,
    weights=None,
    quadrature="trapeze",
    limit_range=1e10,
)
```

Estimate the angular power spectrum $C_\ell$ from a map.

Internally calls `map2alm_latlon`, then accumulates:

$$
C_\ell = \frac{1}{2\ell+1}
\left[ |a_{\ell 0}|^2 + 2 \sum_{m=1}^{\ell} |a_{\ell m}|^2 \right]
$$

#### Parameters

All parameters are identical to `map2alm_latlon`.

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `im` | array-like or `torch.Tensor`, shape `[..., N_total]` | — | Map in ring order (apply `sort_idx` first). Batch dimension supported. |
| `ring_theta` | `np.ndarray [R]` | — | Colatitudes in radians. |
| `ring_phi_list` | `list` of `np.ndarray` or flat `np.ndarray [N_total]` | — | Longitudes in radians per ring. |
| `ring_counts` | `np.ndarray [R]` | — | Number of pixels per ring. |
| `lmax` | `int` | `64` | Maximum multipole. |
| `weights` | `np.ndarray [N_total]`, `None`, or `"uniform"` | `None` | Quadrature weights (same semantics as `map2alm_latlon`). |
| `quadrature` | `str` | `"trapeze"` | Quadrature rule (same semantics as `map2alm_latlon`). |
| `limit_range` | `float` | `1e10` | Overflow guard in the Legendre recurrence. |

#### Returns

| Name | Type | Description |
|------|------|-------------|
| `cl` | `torch.Tensor`, shape `[..., lmax+1]`, `float64` | Angular power spectrum. `cl[..., ell]` is $C_\ell$. |

#### Notes

- `cl[0]` ($C_0$) is $|a_{00}|^2$; with weights that sum to $4\pi$ (`equal_area`), $C_0 = 4\pi\,\bar f^{\,2}$ for a map of mean $\bar f$.
- `cl[1]` ($C_1$) is the dipole power.
- For a Gaussian random field with theoretical spectrum $C_\ell^{\text{th}}$, the
  expected value of `cl[ell]` is $C_\ell^{\text{th}}$ (unbiased estimator, up to
  quadrature accuracy).
- Batch dimensions are preserved: `cl_batch.shape == im_batch.shape[:-1] + (lmax+1,)`.

---

### `grid_summary`

```python
info = grid_summary(ring_theta, ring_phi_list, ring_counts, lmax=64)
```

Print a human-readable diagnostic summary of the grid geometry and estimated
computational cost.

#### Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `ring_theta` | `np.ndarray [R]` | — | Colatitudes in radians. |
| `ring_phi_list` | `list` of `np.ndarray` | — | Longitudes in radians per ring. |
| `ring_counts` | `np.ndarray [R]` | — | Number of pixels per ring. |
| `lmax` | `int` | `64` | Maximum multipole for the cost estimate (same default as `map2alm_latlon`). |

#### Returns

| Name | Type | Description |
|------|------|-------------|
| `info` | `dict` | Dictionary with the same fields printed to stdout. |

#### `info` keys

| Key | Type | Description |
|-----|------|-------------|
| `"N_total"` | `int` | Total number of pixels. |
| `"n_rings"` | `int` | Number of iso-latitude rings $R$. |
| `"n_uniform"` | `int` | Number of rings whose longitudes are uniformly spaced (FFT path). |
| `"n_alm"` | `int` | Number of alm coefficients for the given `lmax`. |
| `"theta_min_deg"` | `float` | Colatitude of the northernmost ring, in degrees. |
| `"theta_max_deg"` | `float` | Colatitude of the southernmost ring, in degrees. |

#### Example output

```
=== Grid summary  (lmax=64) ===
  Total pixels      : 786432
  Latitude rings    : 1023
  Uniform rings     : 1023/1023  (FFT acceleration)
  θ range           : [0.183°, 179.817°]
  Pixels/ring       : min=4, max=1024, mean=768.8
  n_alm             : 2145
  Cost estimate     : 7.68e+06 ops  (FFT: 7.68e+06, DFT: 0.00e+00)
```

(HEALPix level 8, nside 256. The cost estimate counts the longitude
transforms only, not the Legendre stage.)

---

### Internal functions (not public API)

These functions are implementation details.  Their signatures may change between
versions.

| Function | Description |
|----------|-------------|
| `_compute_legendre_m(x, m, lmax, limit_range)` | Evaluate normalised associated Legendre polynomials $\tilde{P}_{\ell m}(\cos\theta)$ for $\ell = m \ldots \ell_{\max}$ via three-term recurrence in log-space. Returns shape `[lmax-m+1, R]`, scaled by $\sqrt{4\pi}$. |
| `_double_factorial_log(n)` | Return $\log(n!!)$. Used to seed the Legendre recurrence. |
| `_rfft2fft(v)` | Reconstruct the full $N$-point complex spectrum from `torch.fft.rfft` output (real input only). |
| `_check_uniform_phi(phi, tol)` | Return `(True, phi0)` if longitudes are uniformly spaced within relative tolerance `tol`, otherwise `(False, 0.0)`. |
| `_parse_phi_list(ring_phi_list, ring_counts)` | Accept `ring_phi_list` as a list of arrays or a single flat array, and return a list of float64 arrays. |
| `comp_tf_latlon(im, ring_phi_list, ring_counts, pixel_weights, mmax, cdtype)` | Per-ring weighted longitude DFT. Dispatches to FFT+phase-shift (uniform rings) or direct DFT (irregular rings). Returns shape `[..., R, mmax+1]`. |

---

### Error handling

| Situation | Behaviour |
|-----------|-----------|
| Unknown `convention` in `build_rings_from_latlon` | `ValueError` |
| Unknown `quadrature` in `compute_weights` | `ValueError` |
| Colatitudes do not match GL nodes with `quadrature="gauss_legendre"` | `UserWarning` (computation continues) |
| `im.ndim == 1` | Treated as `[1, N]`, batch dim removed from output |
| `alm.ndim == 1` in `alm2map_latlon` | Same: batch dim added then removed |

---

### Type reference

```text
# Input maps accept any of:
ArrayLike = Union[np.ndarray, torch.Tensor, List[float]]

# ring_phi_list accepts either:
List[np.ndarray]    # one array per ring  (output of build_rings_from_latlon)
np.ndarray          # flat [N_total] array (split internally by ring_counts)

# All returns:
ring_theta    : np.ndarray  float64  [R]
ring_counts   : np.ndarray  int64    [R]
sort_idx      : np.ndarray  int64    [N]
weights       : np.ndarray  float64  [N_total]
alm           : torch.Tensor  complex128  [..., n_alm]
cl            : torch.Tensor  float64     [..., lmax+1]
im_out        : torch.Tensor  float64     [..., N_total]
```
