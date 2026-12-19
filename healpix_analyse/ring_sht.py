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

import math
import warnings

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

__all__ = ["RingSHT", "alm_from_ecmwf", "curl_div_to_eb"]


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
            ``lmax``; power above ``lmax`` cannot be recovered.  The
            iterations follow ``cache_tables``: by default the Legendre
            tables are recomputed one order at a time in every synthesis and
            analysis (``2·n_iter + 1`` passes of the recurrence, little
            memory); with ``cache_tables=True`` they are computed once and
            reused, which is faster but holds all of them, one real table of
            ``(lmax+1)(lmax+2)/2 × R`` values (about 1 GB in float64 for N320
            at ``lmax = 639``).  Both give the same coefficients.
        """
        n_iter = _check_n_iter(n_iter)
        if not torch.is_tensor(im):
            im = torch.as_tensor(np.asarray(im))
        im = im.to(self.dtype)
        if im.shape[-1] != self.n_pix:
            raise ValueError(f"im has {im.shape[-1]} points; this plan has {self.n_pix}.")
        if n_iter == 0:
            return self._batched(self._analysis, im, self.n_alm)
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

    # ------------------------------------------------------------------
    # Spin-1 (tangent vector) transforms
    # ------------------------------------------------------------------

    def _ell_factor(self, device) -> torch.Tensor:
        """``√(ℓ(ℓ+1))`` in the flat coefficient layout, real ``[K]``."""
        ell = np.concatenate([np.arange(m, self.lmax + 1) for m in range(self.lmax + 1)])
        return torch.as_tensor(np.sqrt(ell * (ell + 1.0)), dtype=self.dtype, device=device)

    def _spin_tables(self, m: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """``W = dλ/dθ`` and ``X = m λ / sin θ`` for ℓ = m..lmax: two ``[L, R]``.

        ``λ_ℓm(θ) = Y_ℓm(θ, 0)``.  ``W`` comes from the neighbouring degrees,
        ``sin θ · W_ℓm = ℓ ε_{ℓ+1,m} λ_{ℓ+1,m} − (ℓ+1) ε_{ℓ,m} λ_{ℓ−1,m}``,
        with ``ε_{ℓ,m} = √((ℓ² − m²)/(4ℓ² − 1))``.

        On a ring at a pole (θ = 0 or π) both are replaced by their limits:
        0 for m ≠ 1 and, for m = 1, ``X = lim λ_ℓ1 / sin θ`` and
        ``W = cos θ · X``, with ``λ_ℓ1 / sin θ → c_ℓ`` at θ = 0 and
        ``(−1)^(ℓ+1) c_ℓ`` at θ = π, ``c_ℓ = −√((2ℓ+1) ℓ(ℓ+1) / (16π))``
        (Condon–Shortley phase, as in ``λ``).
        """
        key = (str(device), "spin1", m)
        tables = self._tables.get(key)
        if tables is None:
            sin_theta = np.sqrt((1.0 - self._cos_theta) * (1.0 + self._cos_theta))
            pole = sin_theta < 1e-12
            sin_safe = np.where(pole, 1.0, sin_theta)
            lmax = self.lmax
            raw = _compute_legendre_m(self._cos_theta, m, lmax + 1, limit_range=self.limit_range)
            ell_ext = np.arange(m, lmax + 2, dtype=np.float64)
            lam_ext = raw.real * (np.sqrt(2.0 * ell_ext + 1.0) / (4.0 * math.pi))[:, None]
            ell = ell_ext[:-1]

            def eps(l_arr):
                return np.sqrt(np.maximum(l_arr * l_arr - m * m, 0.0) / (4.0 * l_arr * l_arr - 1.0))

            lam = lam_ext[:-1]
            lam_up = lam_ext[1:]
            lam_down = np.zeros_like(lam)
            lam_down[1:] = lam_ext[:-2]
            w = (ell * eps(ell + 1.0))[:, None] * lam_up - ((ell + 1.0) * eps(ell))[
                :, None
            ] * lam_down
            w = w / sin_safe[None, :]
            x = m * lam / sin_safe[None, :]
            if np.any(pole):
                w[:, pole] = 0.0
                x[:, pole] = 0.0
                if m == 1:
                    c_ell = -np.sqrt((2.0 * ell + 1.0) * ell * (ell + 1.0) / (16.0 * math.pi))
                    for r in np.flatnonzero(pole):
                        north = self._cos_theta[r] > 0
                        x[:, r] = c_ell if north else c_ell * (-1.0) ** (ell + 1.0)
                        w[:, r] = x[:, r] if north else -x[:, r]
            tables = (
                torch.as_tensor(w, dtype=self.dtype, device=device),
                torch.as_tensor(x, dtype=self.dtype, device=device),
            )
            if self.cache_tables:
                self._tables[key] = tables
        return tables

    @staticmethod
    def _cmatmul(a: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        """Complex ``a`` times real ``table``, as two real products."""
        return torch.complex(a.real @ table, a.imag @ table)

    def _spin_synthesis(self, alm_eb: torch.Tensor) -> torch.Tensor:
        """``[B, 2K]`` (almE then almB) → ``[B, 2N]`` (u then v)."""
        n_alm = self.n_alm
        fac = self._ell_factor(alm_eb.device)
        inv = torch.where(fac > 0, 1.0 / torch.where(fac > 0, fac, 1.0), 0.0)
        chi = alm_eb[:, :n_alm] * inv  # unit-sphere potentials
        psi = alm_eb[:, n_alm:] * inv
        shape = (alm_eb.shape[0], self.n_rings, self.lmax + 1)
        ft_u = torch.zeros(shape, dtype=self.cdtype, device=alm_eb.device)
        ft_v = torch.zeros(shape, dtype=self.cdtype, device=alm_eb.device)
        for m in range(self.lmax + 1):
            w, x = self._spin_tables(m, alm_eb.device)
            sl = self._alm_slice(m)
            c, p = chi[:, sl], psi[:, sl]
            # u_m = Σ_ℓ [i χ X + ψ W],   v_m = Σ_ℓ [−χ W + i ψ X]
            u_m = 1j * self._cmatmul(c, x) + self._cmatmul(p, w)
            v_m = -self._cmatmul(c, w) + 1j * self._cmatmul(p, x)
            scale = 1.0 if m == 0 else 2.0
            ft_u[:, :, m] = scale * u_m
            ft_v[:, :, m] = scale * v_m
        maps = self._fourier_to_rings(torch.cat([ft_u, ft_v], dim=0))
        b = alm_eb.shape[0]
        return torch.cat([maps[:b], maps[b:]], dim=-1)

    def _spin_analysis(self, uv: torch.Tensor) -> torch.Tensor:
        """``[B, 2N]`` (u then v) → ``[B, 2K]`` (almE then almB)."""
        b, n = uv.shape[0], self.n_pix
        ft = self._rings_to_fourier(torch.cat([uv[:, :n], uv[:, n:]], dim=0))
        ft_u, ft_v = ft[:b], ft[b:]
        e_parts, b_parts = [], []
        for m in range(self.lmax + 1):
            w, x = self._spin_tables(m, uv.device)
            u_m, v_m = ft_u[:, :, m], ft_v[:, :, m]
            # ℓ(ℓ+1) χ = Σ_r [−W V − i X U],   ℓ(ℓ+1) ψ = Σ_r [W U − i X V]
            e_parts.append(-self._cmatmul(v_m, w.T) - 1j * self._cmatmul(u_m, x.T))
            b_parts.append(self._cmatmul(u_m, w.T) - 1j * self._cmatmul(v_m, x.T))
        fac = self._ell_factor(uv.device)
        inv = torch.where(fac > 0, 1.0 / torch.where(fac > 0, fac, 1.0), 0.0)
        # almE = √(ℓ(ℓ+1)) χ = [ℓ(ℓ+1) χ] / √(ℓ(ℓ+1));  ℓ = 0 has no vector part
        return torch.cat(
            [torch.cat(e_parts, dim=-1) * inv, torch.cat(b_parts, dim=-1) * inv], dim=-1
        )

    def _pair(self, a, b, size: int, dtype, names: tuple[str, str]) -> torch.Tensor:
        a = a if torch.is_tensor(a) else torch.as_tensor(np.asarray(a))
        b = b if torch.is_tensor(b) else torch.as_tensor(np.asarray(b))
        if a.shape != b.shape:
            raise ValueError(f"{names[0]} and {names[1]} must have the same shape.")
        if a.shape[-1] != size:
            raise ValueError(
                f"{names[0]} has {a.shape[-1]} values along its last axis; expected {size}."
            )
        return torch.cat([a.to(dtype), b.to(dtype)], dim=-1)

    @staticmethod
    def _check_spin(spin) -> None:
        if spin != 1:
            raise NotImplementedError("only spin=1 (tangent vector fields) is implemented.")

    def map2alm_spin(
        self, u, v, spin: int = 1, n_iter: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Spin-1 analysis of a tangent vector field.

        Parameters
        ----------
        u, v : arrays or tensors [..., N]
            East and north components.  On a ring at a pole (a regular
            lat/lon grid including ±90°), the value at longitude φ is the
            limit along the meridian φ, in the east/north frame of that
            meridian: a rotation about the x axis, for instance, has
            ``u = −cos φ``, ``v = sin φ`` at the north pole.
        spin : int, default 1
            Only 1 is implemented.
        n_iter : int, default 0
            Iterations of ``a ← a + A(f − S a)``, as for :meth:`map2alm`.

        Returns
        -------
        almE, almB : complex tensors [..., K]
            For ``V = ∇χ + k × ∇ψ`` on the unit sphere,
            ``almE_ℓm = √(ℓ(ℓ+1)) χ_ℓm`` and ``almB_ℓm = √(ℓ(ℓ+1)) ψ_ℓm``
            (both 0 at ℓ = 0).  These are the E and B coefficients of
            ``HEALPixSHT.map2alm_spin(Q, U, spin=1)`` with ``Q = −v``, ``U = u``.
        """
        self._check_spin(spin)
        n_iter = _check_n_iter(n_iter)
        uv = self._pair(u, v, self.n_pix, self.dtype, ("u", "v"))
        if n_iter == 0:
            out = self._batched(self._spin_analysis, uv, 2 * self.n_alm)
        else:
            run = self._iterated(self._spin_analysis, self._spin_synthesis, n_iter)
            out = self._batched(run, uv, 2 * self.n_alm)
        return out[..., : self.n_alm], out[..., self.n_alm :]

    def alm2map_spin(self, almE, almB, spin: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        """Spin-1 synthesis: ``(almE, almB)`` → east and north components ``(u, v)``.

        Exact evaluation of the band-limited vector field at the points of the
        grid; the coefficients may come from another grid.  Conventions as in
        :meth:`map2alm_spin`, including the values on a ring at a pole (the
        limit along the meridian of each point, in its east/north frame).
        """
        self._check_spin(spin)
        eb = self._pair(almE, almB, self.n_alm, self.cdtype, ("almE", "almB"))
        out = self._batched(self._spin_synthesis, eb, 2 * self.n_pix)
        return out[..., : self.n_pix], out[..., self.n_pix :]

    def curl_div_to_uv(
        self, *, alm_curl, alm_div, radius: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """East and north wind on this grid from vorticity and divergence coefficients.

        ``alm_curl`` and ``alm_div`` are the coefficients of the relative
        vorticity and of the divergence (same layout as :meth:`map2alm`, in
        s⁻¹ for a wind in m s⁻¹), on a sphere of ``radius`` metres.  See
        :func:`curl_div_to_eb`.
        """
        alm_e, alm_b = curl_div_to_eb(alm_curl=alm_curl, alm_div=alm_div, radius=radius)
        return self.alm2map_spin(alm_e, alm_b)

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


def _ell_of_layout(lmax: int) -> np.ndarray:
    return np.concatenate([np.arange(m, lmax + 1) for m in range(lmax + 1)]).astype(np.float64)


def _m_of_layout(lmax: int) -> np.ndarray:
    return np.concatenate([np.full(lmax - m + 1, m) for m in range(lmax + 1)])


def curl_div_to_eb(*, alm_curl, alm_div, radius: float, mean_tol: float = 1e-6):
    """Spin-1 coefficients ``(almE, almB)`` from vorticity and divergence coefficients.

    With ``V = ∇χ + k × ∇ψ`` on a sphere of radius ``R``, ``div = ∇²χ`` and
    ``curl = k·∇×V = ∇²ψ``, so

        almE_ℓm = −R · div_ℓm  / √(ℓ(ℓ+1)),
        almB_ℓm = −R · curl_ℓm / √(ℓ(ℓ+1)),

    the inverse of ``HEALPixSHT.uv_to_curl_div``.  Pass the result to
    :meth:`RingSHT.alm2map_spin` to get ``(u, v)``.

    Parameters
    ----------
    alm_curl, alm_div : complex arrays or tensors [..., K]
        Coefficients of the relative vorticity and of the divergence, in the
        layout of this package (orthonormal harmonics, m-major).  Coefficients
        archived by ECMWF must be converted first, see :func:`alm_from_ecmwf`.
    radius : float
        Radius of the sphere, in metres (keyword, no default: ERA5 uses the
        IFS sphere, 6 371 229 m).
    mean_tol : float, default 1e-6
        The ℓ = 0 terms (global means) carry no vector field and are dropped.
        A ``UserWarning`` is raised when one exceeds ``mean_tol`` times the
        largest coefficient.

    Returns
    -------
    almE, almB : complex tensors [..., K]
        In the common dtype of the two inputs (complex128 if both are real).
    """
    if not np.isfinite(radius) or float(radius) <= 0:
        raise ValueError("radius must be a positive finite value (metres).")
    alm_curl = alm_curl if torch.is_tensor(alm_curl) else torch.as_tensor(np.asarray(alm_curl))
    alm_div = alm_div if torch.is_tensor(alm_div) else torch.as_tensor(np.asarray(alm_div))
    if alm_curl.shape != alm_div.shape:
        raise ValueError("alm_curl and alm_div must have the same shape.")
    common = torch.promote_types(alm_curl.dtype, alm_div.dtype)
    if not common.is_complex:
        common = torch.complex128
    alm_curl, alm_div = alm_curl.to(common), alm_div.to(common)
    lmax = _lmax_from_nalm(alm_curl.shape[-1])
    for name, a in (("alm_curl", alm_curl), ("alm_div", alm_div)):
        peak = float(a.abs().max()) if a.numel() else 0.0
        mean = float(a[..., 0].abs().max()) if a.numel() else 0.0
        if peak > 0 and mean > mean_tol * peak:
            warnings.warn(
                f"{name}: the ℓ = 0 term (global mean, {mean:.3g}) is not small "
                f"({mean / peak:.2g} of the largest coefficient); it is dropped.",
                UserWarning,
                stacklevel=2,
            )
    ell = torch.as_tensor(_ell_of_layout(lmax), device=alm_curl.device)
    fac = torch.sqrt(ell * (ell + 1.0))
    scale = torch.where(fac > 0, -float(radius) / torch.where(fac > 0, fac, 1.0), 0.0)
    scale = scale.to(alm_curl.real.dtype)
    return alm_div * scale, alm_curl * scale


def alm_from_ecmwf(
    values,
    truncation: int,
    *,
    normalisation: float = math.sqrt(4.0 * math.pi),
    condon_shortley: bool = True,
) -> torch.Tensor:
    """Convert ECMWF (IFS) spherical harmonic coefficients to this package's ``a_lm``.

    **Assumed convention, to be checked on a real ERA5 field before use.**
    The IFS writes a real field as ``f = Σ_{m=−T}^{T} Σ_{n=|m|}^{T} X_n^m
    P̄_n^|m|(sin φ) e^{imλ}`` with ``X_n^{−m} = conj(X_n^m)``, Legendre
    functions normalised to ``½ ∫ (P̄_n^m)² dμ = 1`` and without the
    Condon-Shortley phase.  This package uses orthonormal harmonics with that
    phase, hence ``a_ℓm = √(4π) · (−1)^m · X_ℓ^m`` with the defaults.  The two
    keywords keep the factor and the sign explicit so that a check on real data
    can correct them without a code change.

    Parameters
    ----------
    values : array or tensor
        Either complex ``[..., K]`` or real ``[..., 2K]`` with real and
        imaginary parts interleaved (GRIB spectral data), ``K = (T+1)(T+2)/2``,
        ordered m-major: for each ``m``, ``n = m..T``.
    truncation : int
        ``T`` (639 for ERA5).
    normalisation : float, default √(4π)
        Factor between the two normalisations.
    condon_shortley : bool, default True
        Multiply by ``(−1)^m``.

    Returns
    -------
    alm : complex128 tensor [..., K]
    """
    t = int(truncation)
    n_alm = (t + 1) * (t + 2) // 2
    x = values if torch.is_tensor(values) else torch.as_tensor(np.asarray(values))
    if not x.is_complex():
        if x.shape[-1] != 2 * n_alm:
            raise ValueError(
                f"real values must hold 2K = {2 * n_alm} numbers (real, imaginary) for T={t}."
            )
        x = x.to(torch.float64).reshape(x.shape[:-1] + (n_alm, 2))
        x = torch.complex(x[..., 0], x[..., 1])
    elif x.shape[-1] != n_alm:
        raise ValueError(f"complex values must hold K = {n_alm} coefficients for T={t}.")
    x = x.to(torch.complex128)
    factor = np.full(n_alm, float(normalisation))
    if condon_shortley:
        factor = factor * (-1.0) ** _m_of_layout(t)
    return x * torch.as_tensor(factor, device=x.device)
