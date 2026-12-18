"""Local, gauge-aware divergence and curl on multiscale HEALPix maps.

The differential stencil is evaluated by :class:`HealPixConv`.  Horizontal
east/north components are first embedded in a global Cartesian tangent vector.
This makes the sampled channels independent of the local coordinate frame.
Two fixed derivative-of-Gaussian kernels then estimate directional derivatives
along the gauge axes, which are contracted to the intrinsic surface divergence
and outward-normal scalar curl.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import healpix_geo
import numpy as np
import torch
import torch.nn as nn

from healpix_analyse._ellipsoid import canonicalize_ellipsoid
from healpix_analyse._stencil_backend import divcurl_contract, divcurl_embed
from healpix_analyse.convol import (
    _DEFAULT_CACHE_DIR,
    HealPixConv,
    _build_rotation_matrices,
)
from healpix_analyse.decomp import HealPixDecomp, HealPixPyramid

ArrayLike = np.ndarray | torch.Tensor


def _select_component(array: ArrayLike, component: int) -> ArrayLike:
    if isinstance(array, np.ndarray):
        return np.take(array, component, axis=-2)
    return array.select(-2, component)


@dataclass(frozen=True)
class HealPixDivCurlPyramid(Sequence[ArrayLike]):
    """List-like divergence/curl maps returned for a HEALPix pyramid.

    Every band has shape ``[..., 2, N_j]`` after gauge reduction, with
    channel zero containing divergence and channel one containing curl.  With
    ``gauge_reduce="none"``, the shape is ``[..., G, 2, N_j]``.
    """

    bands: tuple[ArrayLike, ...]
    cell_ids: tuple[np.ndarray, ...]
    levels: tuple[int, ...]
    pixel_spacing_m: tuple[float, ...]
    gauge_reduce: str

    def __len__(self) -> int:
        return len(self.bands)

    def __getitem__(self, index):
        return self.bands[index]

    def __iter__(self) -> Iterator[ArrayLike]:
        return iter(self.bands)

    @property
    def div(self) -> tuple[ArrayLike, ...]:
        """Divergence maps ordered from fine to coarse."""
        return tuple(_select_component(band, 0) for band in self.bands)

    @property
    def curl(self) -> tuple[ArrayLike, ...]:
        """Outward-normal scalar-curl maps ordered from fine to coarse."""
        return tuple(_select_component(band, 1) for band in self.bands)


def _as_cell_ids(cell_ids, level: int) -> np.ndarray:
    if cell_ids is None:
        return np.arange(12 * 4**level, dtype=np.int64)
    if torch.is_tensor(cell_ids):
        ids = cell_ids.detach().cpu().numpy()
    else:
        ids = np.asarray(cell_ids)
    ids = np.asarray(ids, dtype=np.int64).ravel()
    if ids.size == 0:
        raise ValueError("cell_ids must not be empty")
    if np.unique(ids).size != ids.size:
        raise ValueError("cell_ids must contain unique identifiers")
    npix = 12 * 4**level
    if np.any(ids < 0) or np.any(ids >= npix):
        raise ValueError(f"cell_ids contain identifiers outside level={level}")
    return ids


def _derivative_kernels(
    kernel_sz: int,
    sigma_pix: float,
    pixel_spacing_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return first-moment-normalised derivatives along the kernel x/y axes."""
    grid = np.arange(kernel_sz, dtype=np.float64) - kernel_sz // 2
    xx, yy = np.meshgrid(grid, grid)
    gaussian = np.exp(-0.5 * (xx * xx + yy * yy) / sigma_pix**2)

    denom_x = np.sum(xx * xx * gaussian)
    denom_y = np.sum(yy * yy * gaussian)
    derivative_x = xx * gaussian / (denom_x * pixel_spacing_m)
    derivative_y = yy * gaussian / (denom_y * pixel_spacing_m)

    # Enforce exact zero mean against floating-point accumulation.  This is
    # useful for constant fields and keeps the kernels strictly antisymmetric.
    derivative_x -= derivative_x.mean()
    derivative_y -= derivative_y.mean()
    return derivative_x.ravel(), derivative_y.ravel()


class HealPixDivCurl(nn.Module):
    """Estimate divergence and curl at one HEALPix resolution.

    Parameters
    ----------
    level : int
        Grid4Earth/HEALPix level, with ``nside = 2**level``.
    cell_ids : array-like, optional
        NESTED identifiers in the same order as the input velocity samples.
        ``None`` selects the full sphere.
    kernel_sz : int, default=3
        Odd derivative-of-Gaussian stencil size.  Must be at least three.
    sigma_pix : float, optional
        Gaussian width in native pixels.  The default is ``kernel_sz / 3``.
    n_gauges : int, default=1
        Number of rotated HealPixConv gauges.  Multiple gauges provide
        orientation-averaged estimates when ``gauge_reduce="mean"``.
    gauge_type : str, default="phi"
        Gauge convention passed directly to :class:`HealPixConv`.
    gauge_reduce : {"mean", "none"}, default="mean"
        Average the gauge estimates or retain an explicit gauge dimension.
    radius_m : float, default=6371008.8
        Sphere radius used to convert the angular native-pixel spacing to
        metres.  Velocity in m/s then produces divergence and curl in 1/s.

    Notes
    -----
    Input channels are eastward ``u`` and northward ``v``.  They are embedded
    as a three-component Cartesian tangent vector before convolution.  If
    ``a`` and ``b`` are the two oriented gauge axes and ``V`` is this vector,
    the returned scalars are

    ``div = a . d_a(V) + b . d_b(V)``

    ``curl = b . d_a(V) - a . d_b(V)``.

    This contraction includes the change of the local vector basis implicitly
    and is invariant to a simultaneous rotation of the derivative stencil and
    gauge frame, apart from interpolation/discretisation errors.
    """

    def __init__(
        self,
        level: int,
        cell_ids=None,
        *,
        kernel_sz: int = 3,
        sigma_pix: float | None = None,
        n_gauges: int = 1,
        gauge_type: str = "phi",
        gauge_reduce: str = "mean",
        radius_m: float = 6_371_008.8,
        singularity_lonlat=None,
        ref_direction=None,
        ellipsoid: str = "sphere",
        dtype: torch.dtype = torch.float32,
        device: str | torch.device | None = None,
        cache_dir=_DEFAULT_CACHE_DIR,
    ) -> None:
        ellipsoid = canonicalize_ellipsoid(ellipsoid)
        super().__init__()

        if isinstance(level, bool) or int(level) != level or int(level) < 0:
            raise ValueError("level must be an integer >= 0")
        if (
            isinstance(kernel_sz, bool)
            or int(kernel_sz) != kernel_sz
            or int(kernel_sz) < 3
            or int(kernel_sz) % 2 == 0
        ):
            raise ValueError("kernel_sz must be an odd integer >= 3")
        if isinstance(n_gauges, bool) or int(n_gauges) != n_gauges or int(n_gauges) < 1:
            raise ValueError("n_gauges must be an integer >= 1")
        if gauge_reduce not in ("mean", "none"):
            raise ValueError("gauge_reduce must be 'mean' or 'none'")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be torch.float32 or torch.float64")
        if not np.isfinite(radius_m) or float(radius_m) <= 0:
            raise ValueError("radius_m must be a positive finite value")

        self.level = int(level)
        self.nside = 2**self.level
        self.kernel_sz = int(kernel_sz)
        self.sigma_pix = float(sigma_pix) if sigma_pix is not None else self.kernel_sz / 3.0
        if not np.isfinite(self.sigma_pix) or self.sigma_pix <= 0:
            raise ValueError("sigma_pix must be a positive finite value")
        self.n_gauges = int(n_gauges)
        self.gauge_type = str(gauge_type)
        self.gauge_reduce = gauge_reduce
        self.radius_m = float(radius_m)
        self.ellipsoid = str(ellipsoid)
        self.dtype = dtype
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        resolved_device = torch.device(device)

        ids = _as_cell_ids(cell_ids, self.level)
        self.partial = cell_ids is not None
        self.n_pixels = len(ids)
        self._cell_ids = ids.copy()

        alpha_pix = math.sqrt(4.0 * math.pi / (12.0 * self.nside**2))
        self.pixel_spacing_rad = alpha_pix
        self.pixel_spacing_m = self.radius_m * alpha_pix

        # The frames are those of the stencil of HealPixConv, which sits on
        # the authalic sphere whatever the ellipsoid (the HEALPix grid of an
        # ellipsoid is the grid of its authalic sphere): east and north are
        # the same directions there, at the authalic latitude of the cell.
        lon, lat = healpix_geo.nested.healpix_to_lonlat(
            ids.tolist(), self.level, ellipsoid="sphere"
        )
        lon_rad = np.deg2rad(np.asarray(lon, dtype=np.float64))
        lat_rad = np.deg2rad(np.asarray(lat, dtype=np.float64))
        sin_lon, cos_lon = np.sin(lon_rad), np.cos(lon_rad)
        sin_lat, cos_lat = np.sin(lat_rad), np.cos(lat_rad)

        east = np.stack([-sin_lon, cos_lon, np.zeros_like(lon_rad)], axis=0)
        north = np.stack([-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat], axis=0)
        self.register_buffer(
            "_east",
            torch.as_tensor(east, dtype=dtype, device=resolved_device),
        )
        self.register_buffer(
            "_north",
            torch.as_tensor(north, dtype=dtype, device=resolved_device),
        )
        self.register_buffer(
            "_dtype_anchor",
            torch.empty(0, dtype=dtype, device=resolved_device),
        )

        self.conv = HealPixConv(
            level=self.level,
            in_channels=3,
            out_channels=6,
            kernel_sz=self.kernel_sz,
            n_gauges=self.n_gauges,
            gauge_type=self.gauge_type,
            singularity_lonlat=singularity_lonlat,
            ref_direction=ref_direction,
            cell_ids=ids if self.partial else None,
            nest=True,
            use_norm=False,
            device=resolved_device,
            ellipsoid=self.ellipsoid,
            dtype=dtype,
            cache_dir=cache_dir,
        )

        theta = 0.5 * math.pi - lat_rad
        rotations = _build_rotation_matrices(
            theta,
            lon_rad,
            self.n_gauges,
            self.gauge_type,
            resolved_device,
            dtype,
            ref_direction=self.conv.ref_direction,
        )
        # Columns zero and one are precisely the two tangent axes used to
        # rotate the North-Pole kernel grid in HealPixConv.
        self.register_buffer("_axis_a", rotations[..., :, 0].permute(1, 2, 0).contiguous())
        self.register_buffer("_axis_b", rotations[..., :, 1].permute(1, 2, 0).contiguous())

        derivative_a, derivative_b = _derivative_kernels(
            self.kernel_sz, self.sigma_pix, self.pixel_spacing_m
        )
        self.register_buffer(
            "_derivative_a",
            torch.as_tensor(
                derivative_a.reshape(self.kernel_sz, self.kernel_sz),
                dtype=dtype,
                device=resolved_device,
            ),
        )
        self.register_buffer(
            "_derivative_b",
            torch.as_tensor(
                derivative_b.reshape(self.kernel_sz, self.kernel_sz),
                dtype=dtype,
                device=resolved_device,
            ),
        )
        weight = np.zeros((3, 6, self.kernel_sz**2), dtype=np.float64)
        for component in range(3):
            weight[component, component, :] = derivative_a
            weight[component, 3 + component, :] = derivative_b
        self.conv.set_kernel(weight, bias=None, requires_grad=False)

    @property
    def device(self) -> torch.device:
        return self._dtype_anchor.device

    @property
    def cell_ids(self) -> np.ndarray:
        return self._cell_ids.copy()

    @property
    def derivative_kernels(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Fixed physical derivative kernels along the two gauge axes."""
        return self._derivative_a.clone(), self._derivative_b.clone()

    def _apply(self, fn):
        result = super()._apply(fn)
        self.dtype = self._dtype_anchor.dtype
        self.conv.device = self.device
        self.conv.dtype = self.dtype
        return result

    def _prepare_velocity(self, velocity: ArrayLike) -> tuple[torch.Tensor, tuple[int, ...], bool]:
        is_numpy = isinstance(velocity, np.ndarray)
        if not is_numpy and not torch.is_tensor(velocity):
            raise TypeError("velocity must be a numpy.ndarray or torch.Tensor")
        if np.iscomplexobj(velocity) if is_numpy else torch.is_complex(velocity):
            raise TypeError("velocity must be real-valued")
        tensor = torch.as_tensor(velocity, device=self.device).to(dtype=self.dtype)
        if tensor.ndim < 2 or tensor.shape[-2] != 2 or tensor.shape[-1] != self.n_pixels:
            raise ValueError(
                "velocity must have shape [..., 2, N] with "
                f"N={self.n_pixels}; got {tuple(tensor.shape)}"
            )
        leading_shape = tuple(tensor.shape[:-2])
        return tensor.reshape(-1, 2, self.n_pixels), leading_shape, is_numpy

    def forward(self, velocity: ArrayLike) -> ArrayLike:
        """Return divergence/curl for eastward/northward velocity channels."""
        tensor, leading_shape, is_numpy = self._prepare_velocity(velocity)
        # embed -> HealPixConv -> contract; on CUDA with Triton the embedding
        # and the contraction are fused kernels (forward and backward), see
        # healpix_analyse._stencil_backend.
        cartesian = divcurl_embed(tensor, self._east, self._north)
        derivatives = self.conv(cartesian)
        derivatives = derivatives.reshape(tensor.shape[0], self.n_gauges, 6, self.n_pixels)
        output = divcurl_contract(
            derivatives,
            self._axis_a,
            self._axis_b,
            mean=self.gauge_reduce == "mean",
        )

        if self.gauge_reduce == "mean":
            output = output.reshape(*leading_shape, 2, self.n_pixels)
        else:
            output = output.reshape(*leading_shape, self.n_gauges, 2, self.n_pixels)
        if is_numpy:
            return output.detach().cpu().numpy()
        return output

    def compute(self, velocity: ArrayLike) -> ArrayLike:
        """Alias for :meth:`forward`."""
        return self.forward(velocity)

    def sparse_matrix(
        self, input: str = "uv", chunk_size: int = 65536
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The divergence and curl operators as sparse matrices ``(D, C)``.

        ``D @ x`` and ``C @ x`` give the divergence and the curl that
        :meth:`forward` returns for the same input, so that another solver
        can use them (for example as a penalty).

        Parameters
        ----------
        input : {"uv", "cartesian"}, default "uv"
            ``"uv"``: matrices ``[N, 2N]`` acting on ``x = [u, v]`` (all
            eastward components in the order of ``cell_ids``, then all
            northward ones).  ``"cartesian"``: matrices ``[N, 3N]`` acting on
            the Cartesian components ``[V_x, V_y, V_z]`` of the tangent vector
            (``V = u·e_east + v·e_north``, in the frame of the operator).
        chunk_size : int, default 65536
            Number of rows built at a time.  Each chunk is coalesced before
            the next one is built, so the peak memory is the coalesced
            entries of the result plus the uncoalesced entries (one per
            tap, before the duplicates are summed) of a single chunk.  The
            result does not depend on ``chunk_size``, apart from the
            rounding of the summed duplicates.

        Returns
        -------
        D, C : coalesced torch sparse COO tensors
            On the device and in the dtype of the operator.  Only
            ``gauge_reduce="mean"`` is supported (the gauge mean is part of
            the matrices).

        Notes
        -----
        With ``S_a``, ``S_b`` the derivative stencils along the gauge axes
        ``a``, ``b`` (the ``HealPixConv`` taps times the derivative kernels):

            D[i, (c, j)] = mean_g [a_c(i) S_a[i, j] + b_c(i) S_b[i, j]]
            C[i, (c, j)] = mean_g [b_c(i) S_a[i, j] − a_c(i) S_b[i, j]]

        and the ``"uv"`` form follows from ``V_c(j) = e_c(j) u_j + n_c(j) v_j``.
        """
        if input not in ("uv", "cartesian"):
            raise ValueError("input must be 'uv' or 'cartesian'.")
        if self.gauge_reduce != "mean":
            raise ValueError("sparse_matrix needs gauge_reduce='mean'.")
        conv = self.conv
        device = self.device
        f64 = torch.float64
        n = self.n_pixels
        idx = conv._tap_idx.to(device=device, dtype=torch.long)  # [P, 4, G, K]
        tap_w = conv._tap_w.to(device=device, dtype=f64)
        weight = conv.weight.detach().to(device=device, dtype=f64)  # [G, 3, 6, P]
        k_a = weight[:, 0, 0, :]  # [G, P], same kernel on the three components
        k_b = weight[:, 0, 3, :]
        axis_a = self._axis_a.to(f64)  # [G, 3, N]
        axis_b = self._axis_b.to(f64)
        n_g = axis_a.shape[0]
        east = self._east.to(f64)  # [3, N]
        north = self._north.to(f64)

        n_cols = (3 if input == "cartesian" else 2) * n
        out_idx, out_val = [], []
        for k0 in range(0, n, int(chunk_size)):
            rows_d, cols_d, vals_d, vals_c = [], [], [], []
            k1 = min(n, k0 + int(chunk_size))
            ii = idx[..., k0:k1]  # [P, 4, G, k]
            # derivative weights of each tap entry, along a and b
            base_a = tap_w[..., k0:k1] * k_a.T[:, None, :, None]  # [P, 4, G, k]
            base_b = tap_w[..., k0:k1] * k_b.T[:, None, :, None]
            a = axis_a[:, :, k0:k1].permute(1, 0, 2)[:, None, None]  # [3, 1, 1, G, k]
            b = axis_b[:, :, k0:k1].permute(1, 0, 2)[:, None, None]
            d_cart = (base_a * a + base_b * b) / n_g  # [3, P, 4, G, k]
            c_cart = (base_a * b - base_b * a) / n_g
            rows = torch.arange(k0, k1, device=device).expand_as(ii)
            if input == "cartesian":
                for comp in range(3):
                    rows_d.append(rows.reshape(-1))
                    cols_d.append((ii + comp * n).reshape(-1))
                    vals_d.append(d_cart[comp].reshape(-1))
                    vals_c.append(c_cart[comp].reshape(-1))
            else:
                e_j = east[:, ii]  # [3, P, 4, G, k], frame at the neighbour
                n_j = north[:, ii]
                for frame, offset in ((e_j, 0), (n_j, n)):
                    rows_d.append(rows.reshape(-1))
                    cols_d.append((ii + offset).reshape(-1))
                    vals_d.append((d_cart * frame).sum(dim=0).reshape(-1))
                    vals_c.append((c_cart * frame).sum(dim=0).reshape(-1))

            # Coalesce the chunk now (D and C share the sparsity pattern: one
            # hybrid tensor with two values per entry), so that only the
            # coalesced entries of the previous chunks are kept.
            chunk = torch.sparse_coo_tensor(
                torch.stack([torch.cat(rows_d), torch.cat(cols_d)]),
                torch.stack([torch.cat(vals_d), torch.cat(vals_c)], dim=1),
                size=(n, n_cols, 2),
                dtype=f64,
                device=device,
                check_invariants=True,
            ).coalesce()
            del rows_d, cols_d, vals_d, vals_c
            out_idx.append(chunk.indices())
            out_val.append(chunk.values().to(self.dtype))
            del chunk

        # The chunks are disjoint, increasing row ranges, each coalesced
        # (sorted by row, then column): their concatenation is coalesced.
        indices = torch.cat(out_idx, dim=1)
        values = torch.cat(out_val)
        del out_idx, out_val
        out = [
            torch.sparse_coo_tensor(
                indices,
                values[:, j].contiguous(),
                size=(n, n_cols),
                is_coalesced=True,
                check_invariants=True,
            )
            for j in range(2)
        ]
        return out[0], out[1]

    def extra_repr(self) -> str:
        domain = "partial" if self.partial else "full-sky"
        return (
            f"level={self.level}, cells={self.n_pixels}, domain={domain}, "
            f"kernel_sz={self.kernel_sz}, sigma_pix={self.sigma_pix:g}, "
            f"gauges={self.n_gauges}, gauge_type={self.gauge_type!r}, "
            f"gauge_reduce={self.gauge_reduce!r}, "
            f"spacing={self.pixel_spacing_m:.3f} m"
        )


class HealPixMultiScaleDivCurl(nn.Module):
    """Apply :class:`HealPixDivCurl` to every band of a decomposition.

    The native pixel spacing doubles approximately at every Down operation.
    Each derivative kernel is divided by its own physical spacing, making the
    returned values comparable and expressed in the same physical units.
    """

    def __init__(
        self,
        decomp: HealPixDecomp,
        *,
        kernel_sz: int = 3,
        sigma_pix: float | None = None,
        n_gauges: int = 1,
        gauge_type: str = "phi",
        gauge_reduce: str = "mean",
        radius_m: float = 6_371_008.8,
        singularity_lonlat=None,
        ref_direction=None,
        ellipsoid: str | None = None,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
        cache_dir=_DEFAULT_CACHE_DIR,
    ) -> None:
        if ellipsoid is not None:
            ellipsoid = canonicalize_ellipsoid(ellipsoid)
        super().__init__()
        if not isinstance(decomp, HealPixDecomp):
            raise TypeError("decomp must be a HealPixDecomp instance")

        self.levels = tuple(decomp.levels)
        self.cell_ids_per_scale = tuple(ids.copy() for ids in decomp.cell_ids)
        self.n_bands = len(self.levels)
        self.gauge_reduce = gauge_reduce
        if ellipsoid is None:
            ellipsoid = decomp.ellipsoid
        if dtype is None:
            dtype = decomp.dtype
        if device is None:
            device = decomp.device

        self.layers = nn.ModuleList(
            [
                HealPixDivCurl(
                    level=level,
                    cell_ids=ids if decomp.partial else None,
                    kernel_sz=kernel_sz,
                    sigma_pix=sigma_pix,
                    n_gauges=n_gauges,
                    gauge_type=gauge_type,
                    gauge_reduce=gauge_reduce,
                    radius_m=radius_m,
                    singularity_lonlat=singularity_lonlat,
                    ref_direction=ref_direction,
                    ellipsoid=ellipsoid,
                    dtype=dtype,
                    device=device,
                    cache_dir=cache_dir,
                )
                for level, ids in zip(self.levels, self.cell_ids_per_scale)
            ]
        )
        self.pixel_spacing_m = tuple(layer.pixel_spacing_m for layer in self.layers)

    def _validate_metadata(self, pyramid: HealPixPyramid) -> None:
        if tuple(pyramid.levels) != self.levels:
            raise ValueError(f"Pyramid levels {tuple(pyramid.levels)} do not match {self.levels}")
        if len(pyramid.cell_ids) != self.n_bands:
            raise ValueError("Pyramid contains an invalid number of cell-id arrays")
        for index, (actual, expected) in enumerate(zip(pyramid.cell_ids, self.cell_ids_per_scale)):
            if not np.array_equal(np.asarray(actual), expected):
                raise ValueError(f"Pyramid cell_ids do not match at band {index}")

    def forward(self, pyramid: HealPixPyramid | Sequence[ArrayLike]) -> HealPixDivCurlPyramid:
        """Return one divergence/curl map for every native-resolution band."""
        if isinstance(pyramid, HealPixPyramid):
            self._validate_metadata(pyramid)
            bands = pyramid.bands
        else:
            bands = tuple(pyramid)
        if len(bands) != self.n_bands:
            raise ValueError(f"Expected {self.n_bands} bands, got {len(bands)}")

        outputs = tuple(layer(band) for layer, band in zip(self.layers, bands))
        return HealPixDivCurlPyramid(
            bands=outputs,
            cell_ids=tuple(ids.copy() for ids in self.cell_ids_per_scale),
            levels=self.levels,
            pixel_spacing_m=self.pixel_spacing_m,
            gauge_reduce=self.gauge_reduce,
        )

    def compute(self, pyramid: HealPixPyramid | Sequence[ArrayLike]) -> HealPixDivCurlPyramid:
        """Alias for :meth:`forward`."""
        return self.forward(pyramid)

    def extra_repr(self) -> str:
        return (
            f"bands={self.n_bands}, levels={self.levels}, "
            f"spacing_m={tuple(round(value, 3) for value in self.pixel_spacing_m)}, "
            f"gauge_reduce={self.gauge_reduce!r}"
        )


__all__ = [
    "HealPixDivCurl",
    "HealPixMultiScaleDivCurl",
    "HealPixDivCurlPyramid",
]
