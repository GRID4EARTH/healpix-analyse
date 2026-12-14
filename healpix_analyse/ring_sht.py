"""
ring_sht.py
===========
Reusable spherical harmonic transform on a grid of iso-latitude rings.

:class:`RingSHT` holds the geometry of one grid (reduced or full Gaussian
grid, regular lat/lon grid, HEALPix cell centres on a sphere or on an
ellipsoid) and applies the transform to batches of maps.  It is the engine of
``map2alm_latlon`` and ``alm2map_latlon`` (:mod:`healpix_analyse.alm_latlon`),
which build a plan at every call; keep the plan when the same grid is used
more than once.

Conventions are those of ``alm_latlon``: orthonormal harmonics,
``a_lm = ∫ f Y_lm* dΩ``, coefficients of m ≥ 0 in the layout
``[m=0: ℓ=0..lmax | m=1: ℓ=1..lmax | … | m=lmax: ℓ=lmax]``.

How it works
------------
Rings whose longitudes are uniformly spaced are grouped by their number of
points and transformed together with one FFT per group, in analysis and in
synthesis.  A ring with fewer points than ``2·lmax + 1`` is handled by
folding the modes modulo its length, which is exact: the synthesis evaluates
the band-limited field at the points of the ring, whatever their number.
Rings with irregular longitudes use a direct Fourier sum.

The Legendre functions are computed in float64 for one azimuthal order at a
time and applied to the whole batch as real matrix products.  They are
dropped after use unless ``cache_tables=True``.
"""

from __future__ import annotations

import contextlib
import math

import numpy as np
import torch

from healpix_analyse.alm_latlon import (
    _check_uniform_phi,
    _compute_legendre_m,
    _lmax_from_nalm,
    _parse_phi_list,
    build_rings_from_latlon,
    compute_weights,
)

__all__ = ["RingSHT"]


class RingSHT:
    """Spherical harmonic transform on a fixed grid of iso-latitude rings.

    Parameters
    ----------
    ring_theta : array [R]
        Colatitude of each ring, in radians.
    ring_phi_list : list of arrays, or flat array [N]
        Longitudes in radians of the points of each ring.
    ring_counts : array [R]
        Number of points per ring.
    lmax : int
        Maximum multipole.
    quadrature : str, default "trapeze"
        Rule of :func:`~healpix_analyse.alm_latlon.compute_weights` for the
        analysis: ``"trapeze"``, ``"gauss_legendre"`` or ``"equal_area"``.
        Ignored when ``weights`` is given.
    weights : array [N], "uniform" or None
        Quadrature weight of each point, in the order of the maps.
        ``"uniform"`` is ``1 / N`` (as in ``map2alm_latlon``).
    dtype : torch.dtype, default torch.float64
        ``torch.float64`` or ``torch.float32``.  The Legendre functions are
        always computed in float64, then cast.
    cache_tables : bool, default False
        Keep the Legendre functions of every azimuthal order (one real table
        of ``(lmax+1)(lmax+2)/2 × R`` values per device).  By default they are
        recomputed at every call, one order at a time.
    batch_size : int, default 64
        Number of maps transformed together; larger batches are split.
    limit_range : float, default 1e10
        Overflow guard of the Legendre recurrence.
    sort_idx : array [N], optional
        Position, in the maps, of each point of the ring-ordered grid (the
        ``sort_idx`` of ``build_rings_from_latlon``).  When given, maps are
        read and written in the caller's own order.  See :meth:`from_latlon`.

    Notes
    -----
    Maps have shape ``[..., N]`` and coefficients ``[..., K]`` with
    ``K = (lmax+1)(lmax+2)/2``; any leading dimensions are batch dimensions.
    The computation follows the device of the input.  All operations are
    differentiable.
    """

    def __init__(
        self,
        ring_theta,
        ring_phi_list,
        ring_counts,
        lmax: int,
        *,
        quadrature: str = "trapeze",
        weights=None,
        dtype: torch.dtype = torch.float64,
        cache_tables: bool = False,
        batch_size: int = 64,
        limit_range: float = 1e10,
        sort_idx=None,
    ) -> None:
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be torch.float32 or torch.float64.")
        if isinstance(lmax, bool) or int(lmax) != lmax or int(lmax) < 0:
            raise ValueError("lmax must be an integer >= 0.")
        if int(batch_size) < 1:
            raise ValueError("batch_size must be >= 1.")

        self.ring_theta = np.asarray(ring_theta, dtype=np.float64)
        self.ring_counts = np.asarray(ring_counts, dtype=np.int64)
        self.ring_phi_list = _parse_phi_list(ring_phi_list, self.ring_counts)
        self.lmax = int(lmax)
        self.n_rings = len(self.ring_theta)
        self.n_pix = int(self.ring_counts.sum())
        self.n_alm = (self.lmax + 1) * (self.lmax + 2) // 2
        self.dtype = dtype
        self.cdtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        self.cache_tables = bool(cache_tables)
        self.batch_size = int(batch_size)
        self.limit_range = float(limit_range)
        self.quadrature = quadrature

        if len(self.ring_phi_list) != self.n_rings or len(self.ring_counts) != self.n_rings:
            raise ValueError(
                "ring_theta, ring_phi_list and ring_counts must have one entry per ring."
            )

        if sort_idx is None:
            order = np.arange(self.n_pix, dtype=np.int64)
        else:
            order = np.asarray(sort_idx, dtype=np.int64)
            if order.shape != (self.n_pix,):
                raise ValueError(f"sort_idx must have shape ({self.n_pix},).")

        # Quadrature weights, stored in ring order.
        if weights is None:
            w_ring = compute_weights(
                self.ring_theta, self.ring_phi_list, self.ring_counts, quadrature
            )
        elif isinstance(weights, str):
            if weights != "uniform":
                raise ValueError("weights must be an array, 'uniform' or None.")
            w_ring = np.full(self.n_pix, 1.0 / self.n_pix, dtype=np.float64)
        else:
            w_map = np.asarray(weights, dtype=np.float64)
            if w_map.shape != (self.n_pix,):
                raise ValueError(f"weights must have shape ({self.n_pix},).")
            w_ring = w_map[order]
        self._weights_ring = w_ring

        self._cos_theta = np.cos(self.ring_theta)
        self._build_groups(order)
        self._device_cache: dict[str, dict] = {}
        self._tables: dict[tuple[str, int], torch.Tensor] = {}

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_latlon(
        cls,
        lat,
        lon,
        lmax: int,
        *,
        convention: str = "geographic_deg",
        atol: float = 1e-10,
        **kwargs,
    ) -> RingSHT:
        """Plan for points given in any order.

        ``lat``, ``lon`` and ``convention`` are those of
        :func:`~healpix_analyse.alm_latlon.build_rings_from_latlon`.  The maps
        passed to the plan, and a ``weights`` array, are in the order of
        ``lat`` and ``lon``: no reordering is needed.
        """
        ring_theta, ring_phi_list, ring_counts, sort_idx = build_rings_from_latlon(
            lat, lon, atol=atol, convention=convention
        )
        return cls(ring_theta, ring_phi_list, ring_counts, lmax, sort_idx=sort_idx, **kwargs)

    @classmethod
    def healpix(
        cls,
        level: int,
        lmax: int | None = None,
        *,
        ellipsoid: str = "WGS84",
        nest: bool = True,
        **kwargs,
    ) -> RingSHT:
        """Plan for the cell centres of a full HEALPix grid.

        The colatitude of a ring is ``90° −`` the latitude that ``healpix_geo``
        gives for ``ellipsoid``: the geodetic latitude on an ellipsoid.  A
        field analysed on a grid whose latitudes are geodetic is therefore
        synthesised exactly at the cell centres.

        Parameters
        ----------
        level : int
            HEALPix level (``nside = 2**level``).
        lmax : int, optional
            Default ``3·nside − 1``.
        ellipsoid : str, default "WGS84"
            Ellipsoid of the grid (``"sphere"`` for a spherical grid).
        nest : bool, default True
            Maps in NESTED order; ``False`` for RING order.
        **kwargs
            Passed to the constructor.  ``quadrature`` defaults to
            ``"equal_area"``: it is exact for neither the sphere nor an
            ellipsoid (on an ellipsoid the cells have equal areas in the
            authalic latitude, not in the geodetic one), so the analysis is
            approximate; the synthesis is exact.
        """
        import healpix_geo

        from healpix_analyse._ellipsoid import canonicalize_ellipsoid

        if isinstance(level, bool) or int(level) != level or int(level) < 0:
            raise ValueError("level must be an integer >= 0.")
        level = int(level)
        nside = 2**level
        if lmax is None:
            lmax = 3 * nside - 1
        ellipsoid = canonicalize_ellipsoid(ellipsoid)
        ids = np.arange(12 * nside * nside, dtype=np.int64)
        module = healpix_geo.nested if nest else healpix_geo.ring
        lon, lat = module.healpix_to_lonlat(ids, level, ellipsoid=ellipsoid)
        kwargs.setdefault("quadrature", "equal_area")
        return cls.from_latlon(
            np.asarray(lat, dtype=np.float64),
            np.asarray(lon, dtype=np.float64),
            lmax,
            convention="geographic_deg",
            **kwargs,
        )

    @classmethod
    def reduced_gaussian(cls, pl, lmax: int, **kwargs) -> RingSHT:
        """Plan for a reduced (or full) Gaussian grid given by its ring lengths.

        Parameters
        ----------
        pl : array of int [2N]
            Number of points on each ring, from north to south (the ``pl``
            array of a GRIB message on a reduced Gaussian grid; ``2N`` is 640
            for N320).  The latitudes are the ``2N`` Gauss-Legendre nodes.
        lmax : int
            Maximum multipole (639 for T639 on N320).
        **kwargs
            Passed to the constructor; ``quadrature`` defaults to
            ``"gauss_legendre"``.

        Notes
        -----
        Points are ordered ring by ring from north to south, and on each ring
        eastwards from longitude 0 at equal spacing ``360° / pl[r]``.  This is
        the usual scanning order of GRIB fields on Gaussian grids; it is
        assumed here and should be checked on a real field (first point at
        0° E on the northernmost ring).
        """
        pl = np.asarray(pl, dtype=np.int64).ravel()
        if pl.size < 2 or pl.size % 2 or np.any(pl < 1):
            raise ValueError("pl must hold an even number (2N) of positive ring lengths.")
        x, _ = np.polynomial.legendre.leggauss(pl.size)
        ring_theta = np.arccos(x[::-1])  # north to south
        ring_phi_list = [2.0 * math.pi * np.arange(n) / n for n in pl]
        kwargs.setdefault("quadrature", "gauss_legendre")
        return cls(ring_theta, ring_phi_list, pl, lmax, **kwargs)

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    def _build_groups(self, order: np.ndarray) -> None:
        """Group the uniform rings by length; list the irregular ones."""
        m_vec = np.arange(self.lmax + 1, dtype=np.float64)
        by_len: dict[int, list] = {}
        irregular: list[dict] = []
        offset = 0
        for r in range(self.n_rings):
            n_r = int(self.ring_counts[r])
            phi_r = self.ring_phi_list[r]
            if len(phi_r) != n_r:
                raise ValueError(f"ring {r}: {len(phi_r)} longitudes for {n_r} points.")
            pix = order[offset : offset + n_r]
            w_r = self._weights_ring[offset : offset + n_r]
            offset += n_r
            is_uniform, phi0 = _check_uniform_phi(phi_r)
            if is_uniform:
                by_phi = np.argsort(phi_r, kind="stable")
                by_len.setdefault(n_r, []).append((r, pix[by_phi], w_r[by_phi], phi0))
            else:
                irregular.append({"ring": r, "pix": pix, "w": w_r, "phi": phi_r})

        groups: list[dict] = []
        for n_r, members in sorted(by_len.items()):
            phi0 = np.array([mem[3] for mem in members], dtype=np.float64)
            groups.append(
                {
                    "n": n_r,
                    "rings": np.array([mem[0] for mem in members], dtype=np.int64),
                    "pix": np.stack([mem[1] for mem in members]),
                    "w": np.stack([mem[2] for mem in members]),
                    "fold": (np.arange(self.lmax + 1) % n_r).astype(np.int64),
                    # exp(-i m phi0): from the first point of the ring to phi = 0
                    "phase": np.exp(-1j * phi0[:, None] * m_vec[None, :]),
                }
            )
        self._groups = groups
        self._irregular = irregular
        self.n_uniform_rings = self.n_rings - len(irregular)

    def _on(self, device: torch.device) -> dict:
        """Index and phase tensors of the uniform groups on ``device``."""
        key = str(device)
        cached = self._device_cache.get(key)
        if cached is None:
            cached = {
                "groups": [
                    {
                        "n": g["n"],
                        "rings": torch.as_tensor(g["rings"], device=device),
                        "pix": torch.as_tensor(g["pix"], device=device),
                        "w": torch.as_tensor(g["w"], dtype=self.dtype, device=device),
                        "fold": torch.as_tensor(g["fold"], device=device),
                        "phase": torch.as_tensor(g["phase"], dtype=self.cdtype, device=device),
                    }
                    for g in self._groups
                ]
            }
            self._device_cache[key] = cached
        return cached

    def _table(self, m: int, device: torch.device) -> torch.Tensor:
        """``Y_lm(θ_r, 0)`` for ℓ = m..lmax: real tensor ``[lmax-m+1, R]``."""
        key = (str(device), m)
        table = self._tables.get(key)
        if table is None:
            raw = _compute_legendre_m(
                self._cos_theta, m, self.lmax, limit_range=self.limit_range
            ).real
            ell = np.arange(m, self.lmax + 1, dtype=np.float64)
            ylm = raw * (np.sqrt(2.0 * ell + 1.0) / (4.0 * math.pi))[:, None]
            table = torch.as_tensor(ylm, dtype=self.dtype, device=device)
            if self.cache_tables:
                self._tables[key] = table
        return table

    def clear_tables(self) -> None:
        """Free the Legendre tables kept by ``cache_tables=True``."""
        self._tables.clear()

    @contextlib.contextmanager
    def _keep_tables(self):
        """Keep the tables for the duration of a call (used by iterations)."""
        if self.cache_tables:
            yield
            return
        self.cache_tables = True
        try:
            yield
        finally:
            self.cache_tables = False
            self._tables.clear()

    # ------------------------------------------------------------------
    # Ring Fourier transforms
    # ------------------------------------------------------------------

    def _rings_to_fourier(self, x: torch.Tensor) -> torch.Tensor:
        """Weighted ring sums ``Σ_j f_j w_j exp(-i m φ_j)``: ``[B, R, lmax+1]``."""
        n_m = self.lmax + 1
        ft = torch.zeros((x.shape[0], self.n_rings, n_m), dtype=self.cdtype, device=x.device)
        for g in self._on(x.device)["groups"]:
            v = x[:, g["pix"]] * g["w"]  # [B, n_group, N_r]
            spec = torch.fft.fft(v, dim=-1)
            # The sum over the points is periodic in m with period N_r.
            ft[:, g["rings"]] = spec[..., g["fold"]] * g["phase"]
        if self._irregular:
            m_vec = np.arange(n_m, dtype=np.float64)
            for ring in self._irregular:
                ker = np.exp(-1j * np.outer(ring["phi"], m_vec)) * ring["w"][:, None]
                ker_t = torch.as_tensor(ker, dtype=self.cdtype, device=x.device)
                pix = torch.as_tensor(ring["pix"], device=x.device)
                ft[:, ring["ring"]] = x[:, pix].to(self.cdtype) @ ker_t
        return ft

    def _fourier_to_rings(self, ft: torch.Tensor) -> torch.Tensor:
        """Real maps ``Re Σ_m F_m exp(i m φ_j)`` from ``[B, R, lmax+1]``.

        ``ft`` already carries the factor 2 of the orders m > 0.
        """
        out = torch.zeros((ft.shape[0], self.n_pix), dtype=self.dtype, device=ft.device)
        for g in self._on(ft.device)["groups"]:
            n_r = g["n"]
            coeff = ft[:, g["rings"]] * g["phase"].conj()  # [B, n_group, M]
            spec = torch.zeros(coeff.shape[:-1] + (n_r,), dtype=self.cdtype, device=ft.device)
            spec.index_add_(-1, g["fold"], coeff)
            out[:, g["pix"]] = torch.fft.ifft(spec, dim=-1).real * n_r
        if self._irregular:
            m_vec = np.arange(self.lmax + 1, dtype=np.float64)
            for ring in self._irregular:
                ker = np.exp(1j * np.outer(m_vec, ring["phi"]))
                ker_t = torch.as_tensor(ker, dtype=self.cdtype, device=ft.device)
                pix = torch.as_tensor(ring["pix"], device=ft.device)
                out[:, pix] = (ft[:, ring["ring"]] @ ker_t).real
        return out

    # ------------------------------------------------------------------
    # Scalar transforms
    # ------------------------------------------------------------------

    def _alm_slice(self, m: int) -> slice:
        start = m * (2 * self.lmax - m + 3) // 2
        return slice(start, start + self.lmax - m + 1)

    def _analysis(self, x: torch.Tensor) -> torch.Tensor:
        ft = self._rings_to_fourier(x)
        parts = []
        for m in range(self.lmax + 1):
            table_t = self._table(m, x.device).T  # [R, L]
            f_m = ft[:, :, m]
            parts.append(torch.complex(f_m.real @ table_t, f_m.imag @ table_t))
        return torch.cat(parts, dim=-1)

    def _synthesis(self, alm: torch.Tensor) -> torch.Tensor:
        ft = torch.zeros(
            (alm.shape[0], self.n_rings, self.lmax + 1), dtype=self.cdtype, device=alm.device
        )
        for m in range(self.lmax + 1):
            table = self._table(m, alm.device)  # [L, R]
            a_m = alm[:, self._alm_slice(m)]
            f_m = torch.complex(a_m.real @ table, a_m.imag @ table)
            # m > 0 stands for the pair (m, -m) of a real field
            ft[:, :, m] = f_m if m == 0 else 2.0 * f_m
        return self._fourier_to_rings(ft)

    def _batched(self, fn, x: torch.Tensor, n_out: int) -> torch.Tensor:
        lead = x.shape[:-1]
        flat = x.reshape(-1, x.shape[-1])
        chunks = [fn(chunk) for chunk in flat.split(self.batch_size)]
        out = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
        return out.reshape(lead + (n_out,))

    def _iterated(self, analysis, synthesis, n_iter: int):
        """``a_{k+1} = a_k + A(f - S a_k)``, starting from ``a_0 = A f``."""

        def run(x):
            alm = analysis(x)
            for _ in range(n_iter):
                alm = alm + analysis(x - synthesis(alm))
            return alm

        return run

    def map2alm(self, im, n_iter: int = 0) -> torch.Tensor:
        """Analysis: maps ``[..., N]`` → coefficients ``[..., K]`` (complex).

        Parameters
        ----------
        im : array or tensor [..., N]
            Real maps.
        n_iter : int, default 0
            Number of iterations of ``a ← a + A(f − S a)``, where ``A`` is
            this analysis and ``S`` the synthesis on the same grid (the scheme
            of ``healpy.map2alm(..., iter=n)``).  Each one costs a synthesis
            and an analysis.  It reduces the error of an inexact quadrature
            (reduced Gaussian grid, HEALPix grid) for fields band-limited to
            ``lmax``; power above ``lmax`` cannot be recovered.  With
            ``n_iter > 0`` the Legendre tables are kept for the duration of
            the call, then freed unless ``cache_tables=True``.
        """
        n_iter = _check_n_iter(n_iter)
        if not torch.is_tensor(im):
            im = torch.as_tensor(np.asarray(im))
        im = im.to(self.dtype)
        if im.shape[-1] != self.n_pix:
            raise ValueError(f"im has {im.shape[-1]} points; this plan has {self.n_pix}.")
        if n_iter == 0:
            return self._batched(self._analysis, im, self.n_alm)
        with self._keep_tables():
            run = self._iterated(self._analysis, self._synthesis, n_iter)
            return self._batched(run, im, self.n_alm)

    def alm2map(self, alm) -> torch.Tensor:
        """Synthesis: coefficients ``[..., K]`` → real maps ``[..., N]``.

        Inverse of :meth:`map2alm` for fields band-limited to ``lmax`` when
        the quadrature is exact.  The coefficients may come from another grid.
        """
        if not torch.is_tensor(alm):
            alm = torch.as_tensor(np.asarray(alm))
        alm = alm.to(self.cdtype)
        if alm.shape[-1] != self.n_alm:
            lmax_alm = _lmax_from_nalm(alm.shape[-1])
            raise ValueError(
                f"alm has {alm.shape[-1]} coefficients, which is lmax={lmax_alm}, "
                f"not lmax={self.lmax}."
            )
        return self._batched(self._synthesis, alm, self.n_pix)

    def __repr__(self) -> str:
        return (
            f"RingSHT(n_pix={self.n_pix}, n_rings={self.n_rings} "
            f"({self.n_uniform_rings} uniform, {len(self._groups)} lengths), "
            f"lmax={self.lmax}, dtype={self.dtype}, cache_tables={self.cache_tables})"
        )


def _check_n_iter(n_iter) -> int:
    if isinstance(n_iter, bool) or int(n_iter) != n_iter or int(n_iter) < 0:
        raise ValueError("n_iter must be an integer >= 0.")
    return int(n_iter)
