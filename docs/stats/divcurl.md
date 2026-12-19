# Multiscale divergence and curl

`HealPixDivCurl` estimates horizontal divergence and outward-normal scalar
curl from eastward/northward velocity components on a NESTED HEALPix domain.
`HealPixMultiScaleDivCurl` applies the same physical operator to every native
band returned by `HealPixDecomp`.

```{include} ../_generated/glance/divcurl.md
```

The implementation is local, differentiable, GPU-aware, compatible with
partial masks, and built directly on `HealPixConv`. On CUDA with the optional
`triton` package, the three steps of a call (embedding of u, v in a Cartesian
tangent vector, the `HealPixConv` stencil, contraction to divergence and curl
with the gauge mean) are three fused kernels, forward and backward, with no
other intermediate tensor and no atomics.

## Quick start

```python
from healpix_analyse import HealPixDecomp, HealPixMultiScaleDivCurl

decomp = HealPixDecomp(
    level=10,
    cell_ids=ocean_cell_ids,
    Jmax=5,
    ellipsoid="sphere",
)
velocity_pyramid = decomp.compute(velocity_uv)  # [..., 2, N]

operator = HealPixMultiScaleDivCurl(
    decomp,
    kernel_sz=3,
    n_gauges=2,
    gauge_type="projected_ref",
    singularity_lonlat=(-150.0, -20.0),
)
result = operator.compute(velocity_pyramid)

div_level_10 = result.div[0]
curl_level_10 = result.curl[0]
```

Input channel zero is eastward velocity `u`; channel one is northward
velocity `v`. If velocity is expressed in metres per second, the default
output unit is inverse seconds.

## Global-to-local validation pipeline

The {doc}`div/curl validation notebook </external_notebooks/divcurl_test>` is
the reference validation workflow for this module. It deliberately compares two
different ways of estimating the same physical quantities from ERA5 10-m wind:

1. **Global spectral reference.** The global eastward and northward wind maps
   are transformed with spin-1 spherical harmonics. The E/B coefficients are
   multiplied by $-\sqrt{\ell(\ell+1)}/R$ before synthesis, yielding physical
   divergence and outward-normal curl in `s^-1`; this is what
   `HEALPixSHT.uv_to_curl_div` returns ({doc}`/sht/healpix_sht`). This is feasible on the full
   sphere because the ALM transform has complete global support.
2. **Local masked experiment.** The same global `u` and `v` maps are sampled
   onto a coastal NESTED HEALPix domain. `HealPixDecomp` builds a local
   multiscale pyramid from those samples, and `HealPixMultiScaleDivCurl`
   differentiates every band with a kernel at its own physical scale. The
   diagnostic bands are brought back to the input grid with
   `decomp.invert(diagnostics.bands)` and compared with the corresponding
   subset of the global spectral reference.

The ordering is important: full-sphere maps passed to local operators must be
synthesised with `nest=True`. The notebook also stops the pyramid at the
native resolution of the global spectral source, rather than creating an
extra very-coarse band with too little local support.

The coastline mask is applied *after* the global wind exists: it does not
prescribe no-slip, no-flux, or any other coastal boundary condition. Winds do
not change abruptly at this artificial land/ocean mask, so the global signal
remains smoothly extendable beneath the missing cells. This is useful for
checking that the local operator remains sensible and does not create spurious
large-scale structure from an irregular mask. It is not, however, a
coastal-dynamics benchmark or a validation of physical boundary conditions.
It tests the setting in which a global ALM calculation cannot be applied
directly to the masked field.

For interpretation, compare the single-scale local result first, then the
reconstructed multiscale result, and report errors on an eroded interior mask.
The remaining discrepancy near the coast or outer edge is expected from
one-sided/incomplete derivative stencils, not necessarily from the multiscale
construction itself.

## Convolutional construction

For each target cell, `HealPixConv` provides two oriented stencil axes
$\mathbf a$ and $\mathbf b$. Fixed antisymmetric derivative-of-Gaussian
kernels estimate directional derivatives along those axes.

The input components are first embedded in a global Cartesian vector:

$$
\mathbf V = u\,\mathbf e_{\rm east} + v\,\mathbf e_{\rm north}.
$$

The three Cartesian components are globally defined scalar channels. They can
therefore be interpolated by `HealPixConv` without confusing the local vector
bases of neighbouring cells. The convolution returns
$\partial_{\mathbf a}\mathbf V$ and
$\partial_{\mathbf b}\mathbf V$, after which

$$
\operatorname{div}\mathbf V =
\mathbf a\cdot\partial_{\mathbf a}\mathbf V +
\mathbf b\cdot\partial_{\mathbf b}\mathbf V,
$$

$$
\operatorname{curl}\mathbf V =
\mathbf b\cdot\partial_{\mathbf a}\mathbf V -
\mathbf a\cdot\partial_{\mathbf b}\mathbf V.
$$

The curl sign corresponds to the outward surface normal. Embedding the vector
before convolution automatically includes the spatial change of the local
east/north basis. It also makes the final scalars invariant to a simultaneous
rotation of the convolution stencil and gauge frame, up to interpolation and
finite-difference error.

Internally, one `HealPixConv` has three input and six output channels. For
each Cartesian component it applies one derivative along each gauge axis.
The derivative kernels are fixed; gradients propagate to the input velocity.

## Scale-dependent physical distance

At HEALPix level $L_j$, the characteristic angular pixel spacing is

$$
\alpha_j = \sqrt{\frac{4\pi}{12(2^{L_j})^2}},
$$

and the physical spacing used by the derivative kernel is

$$
\Delta_j = R\alpha_j.
$$

After one Down operation, the spacing doubles approximately. The same 3x3
stencil consequently probes a physical distance twice as large, while its
weights are divided by $\Delta_j$. This is what makes divergence and curl at
different pyramid levels comparable in the same physical unit.

The exact spacings are available as:

```python
print(result.levels)
print(result.pixel_spacing_m)
```

`radius_m` defaults to the IUGG mean Earth radius, 6,371,008.8 metres. The
current physical normalisation is spherical. `ellipsoid="WGS84"` can still be
used for HEALPix cell geometry, but metre-scale derivatives on an ellipsoid
remain a spherical-radius approximation.

## Derivative kernel

For local kernel coordinates `(x, y)` in native pixels and Gaussian weights
`g`, the two kernels are

$$
D_x = \frac{xg}{\Delta_j\sum x^2g},
\qquad
D_y = \frac{yg}{\Delta_j\sum y^2g}.
$$

They have zero mean, are antisymmetric and have a unit first moment in physical
coordinates. `kernel_sz` controls the support and `sigma_pix` controls the
Gaussian width. The default `sigma_pix=kernel_sz/3` gives a compact smooth
derivative.

## Gauge handling

All `HealPixConv` gauge types are accepted:

- `"phi"` for the local meridian convention;
- `"cosmo"` for the cosmological convention;
- `"projected_ref"` to place the two gauge singularities away from a region;
- `"two_ref"` for the two-reference construction.

With `n_gauges > 1`, several rotated derivative estimates are evaluated.
`gauge_reduce="mean"` averages them and normally reduces grid anisotropy.
`gauge_reduce="none"` retains shape `[..., G, 2, N]`, which is useful for
measuring orientation sensitivity.

Every smooth tangent gauge has singularities. For a regional masked dataset,
place the singularities outside the valid domain with `projected_ref`. Multiple
gauges do not remove a singularity of the base gauge.

## Single-scale API

```python
import torch
from healpix_analyse import HealPixDivCurl

layer = HealPixDivCurl(
    level=8,
    cell_ids=cell_ids,
    kernel_sz=5,
    sigma_pix=1.5,
    n_gauges=2,
    gauge_type="phi",
    ellipsoid="sphere",
    dtype=torch.float64,
    device="cuda",
)

divcurl = layer(velocity_uv)
div = divcurl[..., 0, :]
curl = divcurl[..., 1, :]
```

Arbitrary leading dimensions are accepted. NumPy input returns NumPy output;
Torch input retains its autograd graph and executes on the configured device.

## Sparse matrices

`layer.sparse_matrix()` returns the two operators as coalesced torch sparse
matrices `(D, C)`, for a solver that needs them explicitly (for example a
penalty `λ‖D x‖²` in a least-squares regridding):

```python
D, C = layer.sparse_matrix()  # [N, 2N] each, x = [u (N values), v (N values)]
div = D @ x  # equals layer(uv)[..., 0, :] for uv = x.reshape(2, N)
D3, C3 = layer.sparse_matrix(input="cartesian")  # [N, 3N], x = [V_x, V_y, V_z]
```

The gauge mean is part of the matrices, so only `gauge_reduce="mean"` is
supported. The `"uv"` form has about 34 non-zeros per row with the default
5×5 kernel.

## Multiscale result

`HealPixDivCurlPyramid` is list-like. Each band retains the level and exact
NESTED identifiers of its corresponding velocity band:

| Attribute | Meaning |
|---|---|
| `bands[j]` | divergence/curl at scale `j` |
| `div[j]` | divergence at scale `j` |
| `curl[j]` | curl at scale `j` |
| `levels[j]` | Grid4Earth/HEALPix level |
| `cell_ids[j]` | identifiers matching the last data dimension |
| `pixel_spacing_m[j]` | derivative distance normalisation |

The wrapper validates pyramid levels and identifiers before computing any
derivative, preventing accidental mixing of masks or resolutions.

## Masks and limitations

The operator stays on the cells of the domain, but it does not drop the
missing ones: a stencil tap whose neighbours are outside the domain takes the
value of the centre cell (the padding rule of `HealPixConv`). Derivatives
close to a mask boundary are therefore one-sided and less accurate. NaN
values are not handled and propagate. Scientific validation should
either exclude a narrow boundary region, retain gauge-to-gauge dispersion as
an uncertainty indicator, or compare multiple kernel sizes.

When the decomposition goes down to level 0 (`Jmax=-1`, the default, or
`Jmax=level`), the last band contains at most the twelve base cells and
cannot provide a precise local derivative. It is returned for completeness,
but should normally be interpreted only as a very coarse diagnostic.

Default ellipsoids differ: `HealPixDivCurl` uses `"sphere"`, while
`HealPixMultiScaleDivCurl` inherits the ellipsoid of its `HealPixDecomp`
(`"WGS84"` by default). Pass the same value when you compare them.

This module computes diagnostic divergence and curl. Reconstructing velocity
from them is a separate Helmholtz-Hodge inversion and requires boundary
conditions on masked domains.
