"""Put gridded values on a mixed-level HEALPix leaf set.

This is the "leaf-set building" part of the package.  Its own code imports only
the public leaf-set function :func:`healpix_analyse.leaf_set.leaves_containing`,
the ellipsoid-name helper of the package and ``healpix_geo``; it has no
convolution or filter code of its own.  (``leaf_set`` itself builds on
``multiorder_filter``, so a separate repository would still depend on the
leaf-set tools of the package.)

Generic helpers that bring a field already on HEALPix (one fine level), a
latitude/longitude raster or a model field regridded to HEALPix onto the
*leaves* of a leaf set, given as NESTED ``(levels, cell_ids)`` or as ``zuniq``.
Typical uses: the bathymetry of a map on HEALPix level 14 summarised per leaf
(mean, minimum, share of cells deeper than 20 m, wet fraction), and an
ocean-model temperature at level 10 read at each leaf.

* :func:`aggregate_to_leaves`: statistics of a single-level HEALPix field
  per leaf.
* :func:`raster_to_leaves`: statistics of a lat/lon raster per leaf.
* :func:`field_to_leaves`: the value of a single-level field at each leaf
  (the cell that contains it, else the nearest valid cell centre), with
  leading dimensions such as time.
* :func:`source_ids_for_leaves`: the source cells the leaves read, so that a
  lazy (dask/xarray) field can be subset before it is passed.

Results follow the order of the leaves given.  Geometry is on ``ellipsoid``
(``"WGS84"`` by default, any case; passed explicitly to ``healpix_geo``);
distances are geodesic lengths in metres.

Using a pyramid
---------------
A source available at several levels (for example a map at level 14 and its
coarser levels) needs no special function: group the leaves by level and call
:func:`aggregate_to_leaves` once per group with the coarsest source level that
is not coarser than the leaves of the group.  Only ``mean`` (and ``count``-
weighted combinations of means) can come from a coarser pyramid level:
``min``, ``max``, ``std``, the shares above a threshold and ``valid_fraction``
are exact only from the finest level, because a coarser level holds means and
a coarser mask.

Memory
------
Covered cells are gathered and cast leaf block by leaf block (at most
``2**20`` cells for :func:`aggregate_to_leaves` and :func:`raster_to_leaves`,
``2**22`` values for :func:`field_to_leaves`; a single leaf that covers more
cells than that is a block of its own), so the peak is the input plus a few
block-sized arrays, not several copies of the input.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from healpix_geo import nested
from healpix_geo import zuniq as zuniq_codes

from healpix_analyse._ellipsoid import canonicalize_ellipsoid, geod_of
from healpix_analyse.leaf_set import leaves_containing

__all__ = [
    "aggregate_to_leaves",
    "raster_to_leaves",
    "field_to_leaves",
    "source_ids_for_leaves",
    "FieldOnLeaves",
]

_STATS = ("count", "mean", "std", "min", "max")
_RESERVED = set(_STATS) | {
    "valid_count",
    "valid_fraction",
    "pixels",
    "from_fallback",
    "nearest_distance_m",
}
_OPS = {
    ">": np.greater,
    ">=": np.greater_equal,
    "<": np.less,
    "<=": np.less_equal,
}
_BLOCK = 1 << 20  # covered cells per block (aggregate, raster)
_BLOCK_FIELD = 1 << 22  # covered values per block (field)


# ---------------------------------------------------------------------------
# argument checks
# ---------------------------------------------------------------------------


def _resolve_leaves(levels, cell_ids, *, zuniq=None):
    """``(levels, cell_ids)`` int64 arrays from either form of a leaf set.

    Checks integer dtype, level and id ranges, duplicates and overlap, in the
    order of the input.  The 2:1 balance of ``validate_leaves`` is not needed
    to read values and is not checked.
    """
    if zuniq is not None:
        if levels is not None or cell_ids is not None:
            raise ValueError("Give the leaves as 'levels' and 'cell_ids' or as 'zuniq', not both.")
        code = np.asarray(zuniq)
        if code.ndim != 1 or not np.issubdtype(code.dtype, np.unsignedinteger):
            raise ValueError("'zuniq' must be a one-dimensional unsigned integer array.")
        ids, depth = zuniq_codes.to_nested(code.astype(np.uint64))
        levels, cell_ids = np.asarray(depth), np.asarray(ids)
    elif levels is None or cell_ids is None:
        raise ValueError("Give the leaves as 'levels' and 'cell_ids', or as 'zuniq'; got neither.")
    levels, cell_ids = np.asarray(levels), np.asarray(cell_ids)
    if levels.ndim != 1 or levels.shape != cell_ids.shape:
        raise ValueError("'levels' and 'cell_ids' must be one-dimensional of the same length.")
    if not (np.issubdtype(levels.dtype, np.integer) and np.issubdtype(cell_ids.dtype, np.integer)):
        raise ValueError("'levels' and 'cell_ids' must be integer arrays.")
    if levels.size == 0:
        raise ValueError("The cell set is empty.")
    levels, cell_ids = levels.astype(np.int64), cell_ids.astype(np.int64)
    if levels.min() < 0 or levels.max() > 29:
        raise ValueError("Refinement levels must lie between 0 and 29.")
    if (cell_ids < 0).any() or (cell_ids >= 12 * 4**levels).any():
        raise ValueError("Cell ids must lie in [0, 12 * 4**level) for their level.")
    shift = 2 * (29 - levels)
    start, end = cell_ids << shift, (cell_ids + 1) << shift
    order = np.argsort(start, kind="stable")
    bad = np.flatnonzero(start[order][1:] < end[order][:-1])
    if bad.size:
        i, j = sorted((int(order[bad[0]]), int(order[bad[0] + 1])))
        raise ValueError(
            f"The leaves overlap or repeat: leaf {i} (level {levels[i]}, id {cell_ids[i]}) "
            f"and leaf {j} (level {levels[j]}, id {cell_ids[j]})."
        )
    return levels, cell_ids


def _check_ellipsoid(ellipsoid) -> str:
    """Canonical ellipsoid name (any case), validated against ``healpix_geo``."""
    if not isinstance(ellipsoid, str):
        raise TypeError("'ellipsoid' must be a string (for example 'WGS84' or 'sphere').")
    name = canonicalize_ellipsoid(ellipsoid)
    try:
        nested.healpix_to_lonlat(np.zeros(1, dtype=np.uint64), 0, ellipsoid=name)
        geod_of(name)
    except Exception as exc:
        raise ValueError(f"unknown ellipsoid: {ellipsoid!r}") from exc
    return name


def _check_stats(stats) -> tuple[str, ...]:
    if isinstance(stats, str):
        stats = (stats,)
    stats = tuple(stats)
    bad = [s for s in stats if s not in _STATS]
    if bad:
        raise ValueError(f"Unknown statistic(s) {bad}; choose among {list(_STATS)}.")
    return stats


def _check_thresholds(thresholds) -> dict:
    """``{name: (ufunc, value)}`` from the user's ``thresholds``."""
    if thresholds is None:
        return {}
    out = {}
    for name, spec in dict(thresholds).items():
        name = str(name)
        if name in _RESERVED:
            raise ValueError(f"Threshold name {name!r} is reserved for an output of the same name.")
        if isinstance(spec, str):
            raise ValueError(
                f"Threshold {name!r}: give a number or an (operator, value) pair such as "
                f"('>', 20.0), not the string {spec!r}."
            )
        if isinstance(spec, (int, float, np.integer, np.floating)):
            op, value = ">", float(spec)
        else:
            try:
                op, value = spec
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Threshold {name!r}: give a number or an (operator, value) pair."
                ) from exc
        if op not in _OPS:
            raise ValueError(
                f"Threshold {name!r}: operator must be one of {list(_OPS)}; got {op!r}."
            )
        out[name] = (_OPS[op], float(value))
    return out


def _check_values(values, name="values") -> np.ndarray:
    if np.ma.isMaskedArray(values):
        raise ValueError(
            f"'{name}' is a masked array, which is not supported: pass "
            f"{name}.filled(numpy.nan) and the mask as valid=~{name}.mask."
        )
    arr = np.asarray(values)
    if not (np.issubdtype(arr.dtype, np.number) or arr.dtype == bool):
        raise ValueError(f"'{name}' must be numeric; got dtype {arr.dtype}.")
    return arr


def _check_valid(valid, shape, *, allow_rows=False):
    """Boolean mask of ``shape`` (or, with ``allow_rows``, of its last axis only)."""
    if valid is None:
        return None
    if np.ma.isMaskedArray(valid):
        raise ValueError("'valid' must be a plain boolean array, not a masked array.")
    arr = np.asarray(valid)
    if arr.dtype != bool:
        raise ValueError(
            f"'valid' must be a boolean array; got dtype {arr.dtype} "
            "(NaN or numbers would be read as True)."
        )
    if arr.shape != tuple(shape) and not (allow_rows and arr.shape == tuple(shape)[-1:]):
        raise ValueError(f"'valid' must have the shape {tuple(shape)}; got {arr.shape}.")
    return arr


def _check_level(level, name) -> int:
    if isinstance(level, (bool, np.bool_)) or not isinstance(level, (int, np.integer)):
        raise ValueError(f"'{name}' must be an integer; got {level!r}.")
    if not 0 <= int(level) <= 29:
        raise ValueError(f"'{name}' must lie between 0 and 29.")
    return int(level)


def _prepare_source(source_level, source_ids, n_values):
    source_level = _check_level(source_level, "source_level")
    ids = np.asarray(source_ids)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("The source cell ids must be a one-dimensional integer array.")
    if ids.size != n_values:
        raise ValueError(
            f"The source has {ids.size} cell ids but the values have {n_values} cells (last axis)."
        )
    if ids.size == 0:
        raise ValueError("The source is empty: no cell ids.")
    ids = ids.astype(np.int64)
    if ids.min() < 0 or ids.max() >= 12 * 4**source_level:
        raise ValueError(f"Source cell ids must lie in [0, 12 * 4**{source_level}).")
    order = None
    if ids.size > 1 and not np.all(ids[1:] > ids[:-1]):
        order = np.argsort(ids, kind="stable")
        ids = ids[order]
        dup = ids[1:] == ids[:-1]
        if dup.any():
            raise ValueError(f"The source cell ids hold duplicates (id {int(ids[1:][dup][0])}).")
    return source_level, ids, order


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------


def _centres(levels, cell_ids, ellipsoid):
    lon = np.empty(levels.size)
    lat = np.empty(levels.size)
    for level in np.unique(levels):
        member = levels == level
        x, y = nested.healpix_to_lonlat(
            cell_ids[member].astype(np.uint64), int(level), ellipsoid=ellipsoid
        )
        lon[member], lat[member] = np.asarray(x), np.asarray(y)
    return lon, lat


def _ecef(lon, lat, geod) -> np.ndarray:
    """Earth-centred Cartesian coordinates (metres) of geodetic points on ``geod``."""
    phi, lam = np.radians(lat), np.radians(lon)
    e2 = geod.f * (2.0 - geod.f)
    n = geod.a / np.sqrt(1.0 - e2 * np.sin(phi) ** 2)
    return np.stack(
        (
            n * np.cos(phi) * np.cos(lam),
            n * np.cos(phi) * np.sin(lam),
            n * (1.0 - e2) * np.sin(phi),
        ),
        axis=-1,
    )


class _PointIndex:
    """Exact k-nearest search by chord length on points in 3-D (a hash grid).

    The points are binned in cubes of side ``h``.  A query looks at the
    ``(2r + 1)**3`` cubes around the cube of each target and accepts its ``k``
    nearest when the ``k``-th lies within ``r * h`` (every point outside the
    block is farther than that), doubling ``r`` for the targets that are not
    settled; past ``r = 8`` the remaining targets are compared with every
    point.  ``h`` is chosen so that a cube holds a few points.
    """

    _MAX_R = 8
    _CHUNK = 2_000_000  # candidate pairs per step

    def __init__(self, xyz):
        xyz = np.asarray(xyz, dtype=np.float64)
        self.xyz = xyz
        n = xyz.shape[0]
        self.low = xyz.min(axis=0)
        ext = xyz.max(axis=0) - self.low
        area = ext[0] * ext[1] + ext[1] * ext[2] + ext[0] * ext[2]
        self.h = max(float(np.sqrt(max(area, 1e-300) / n * 8.0)), 1e-6)
        cube = np.floor((xyz - self.low) / self.h).astype(np.int64)
        self.dims = cube.max(axis=0) + 1
        key = self._key(cube)
        self.order = np.argsort(key, kind="stable")
        self.keys, self.start, counts = np.unique(
            key[self.order], return_index=True, return_counts=True
        )
        self.stop = self.start + counts

    def _key(self, cube):
        return (cube[:, 0] * int(self.dims[1]) + cube[:, 1]) * int(self.dims[2]) + cube[:, 2]

    def _take(self, tgt, pts, d2, size, k):
        """Rows of the ``k`` nearest per target from (target, point, d2) triples."""
        sort = np.lexsort((pts, d2, tgt))
        tgt, pts, d2 = tgt[sort], pts[sort], d2[sort]
        n_per = np.bincount(tgt, minlength=size)
        first = np.cumsum(n_per) - n_per
        ok = n_per >= k
        kth = np.full(size, np.inf)
        kth[ok] = d2[first[ok] + k - 1]
        rows = np.zeros((size, k), dtype=np.int64)
        rows[ok] = pts[first[ok][:, None] + np.arange(k)[None, :]]
        return ok, kth, rows

    def _block_bound(self, cube, r, targets):
        """Squared lower bound of the distance from each target to any point
        outside the searched block of cubes ``cube +- r`` (``inf``: none)."""
        lo = self.low + (cube - r) * self.h
        hi = self.low + (cube + r + 1) * self.h
        grid_hi = self.low + self.dims * self.h
        below = np.where(lo > self.low, targets - lo, np.inf)  # points under the block
        above = np.where(hi < grid_hi, hi - targets, np.inf)  # points over the block
        bound = np.minimum(below, above).min(axis=1)
        return np.where(bound > 0, bound, 0.0) ** 2

    def _scan(self, block, cube, offsets, targets, k):
        """(settled mask, rows) for ``block`` searched over ``cube + offsets``;
        halves the block when it would make more than ``4 * _CHUNK`` pairs."""
        cells = (cube[block][:, None, :] + offsets[None, :, :]).reshape(-1, 3)
        inside = np.all((cells >= 0) & (cells < self.dims), axis=1)
        owner = np.repeat(np.arange(block.size), offsets.shape[0])[inside]
        key = self._key(cells[inside])
        at = np.searchsorted(self.keys, key)
        hit = (at < self.keys.size) & (self.keys[np.minimum(at, self.keys.size - 1)] == key)
        owner, at = owner[hit], at[hit]
        a, b = self.start[at], self.stop[at]
        count = b - a
        if count.sum() > 4 * self._CHUNK and block.size > 1:
            half = block.size // 2
            ok1, rows1 = self._scan(block[:half], cube, offsets, targets, k)
            ok2, rows2 = self._scan(block[half:], cube, offsets, targets, k)
            return np.concatenate([ok1, ok2]), np.concatenate([rows1, rows2])
        tgt = np.repeat(owner, count)
        pos = np.repeat(a - np.cumsum(count) + count, count) + np.arange(count.sum())
        pts = self.order[pos]
        d2 = np.sum((self.xyz[pts] - targets[block][tgt]) ** 2, axis=1)
        return self._take(tgt, pts, d2, block.size, k)[::2]

    def query(self, targets, k):
        """Indices ``[m, k]`` of the ``k`` nearest points (by chord) of each target."""
        targets = np.asarray(targets, dtype=np.float64)
        m, n = targets.shape[0], self.xyz.shape[0]
        k = int(min(k, n))
        out = np.empty((m, k), dtype=np.int64)
        # a target outside the grid starts from the nearest cube of the grid
        cube = np.clip(np.floor((targets - self.low) / self.h).astype(np.int64), 0, self.dims - 1)
        pending = np.arange(m)
        r = 1
        while pending.size and r <= self._MAX_R:
            off = np.arange(-r, r + 1)
            offsets = np.stack(np.meshgrid(off, off, off, indexing="ij"), -1).reshape(-1, 3)
            step = max(1, self._CHUNK // (offsets.shape[0] * 8))
            settled = np.zeros(pending.size, dtype=bool)
            for lo in range(0, pending.size, step):
                block = pending[lo : lo + step]
                ok, rows = self._scan(block, cube, offsets, targets, k)
                d2 = np.sum((self.xyz[rows] - targets[block][:, None, :]) ** 2, axis=2)
                kth = np.where(ok, d2[:, -1], np.inf)
                ok &= kth <= self._block_bound(cube[block], r, targets[block])
                out[block[ok]] = rows[ok]
                settled[lo : lo + block.size] = ok
            pending = pending[~settled]
            r *= 2
        self._brute(pending, targets, k, out)
        return out

    def _brute(self, pending, targets, k, out):
        """Targets far from every point: all points, by blocked matrix products.

        ``|t - p|**2 = |t|**2 + |p|**2 - 2 t.p`` selects ``k + 8`` candidates
        (BLAS, fast but with rounding of about 1e-3 m**2 at the Earth's radius);
        their exact squared distances then give the ``k`` nearest.
        """
        if not pending.size:
            return
        n = self.xyz.shape[0]
        extra = min(n, k + 8)
        p2 = np.sum(self.xyz**2, axis=1)
        step = max(1, self._CHUNK // n)
        for lo in range(0, pending.size, step):
            block = pending[lo : lo + step]
            t = targets[block]
            approx = p2[None, :] - 2.0 * (t @ self.xyz.T)
            if extra < n:
                cand = np.argpartition(approx, extra - 1, axis=1)[:, :extra]
            else:
                cand = np.tile(np.arange(n), (block.size, 1))
            d2 = np.sum((self.xyz[cand] - t[:, None, :]) ** 2, axis=2)
            order = np.lexsort((cand, d2), axis=-1)[:, :k]
            out[block] = np.take_along_axis(cand, order, axis=1)


def _point_index(xyz):
    """A k-nearest index on ``xyz``: SciPy's ``cKDTree`` when installed, else
    :class:`_PointIndex` (exact, NumPy only, much slower on large sets)."""
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        if len(xyz) > 100_000:
            warnings.warn(
                f"nearest search on {len(xyz)} points without SciPy: the NumPy index used "
                "instead is exact but slow (pip install scipy).",
                UserWarning,
                stacklevel=3,
            )
        return _PointIndex(xyz)

    class _Tree:
        def __init__(self, pts):
            self.tree = cKDTree(pts)

        def query(self, targets, k):
            _, idx = self.tree.query(targets, k=k, workers=-1)
            return np.asarray(idx).reshape(len(targets), k)

    return _Tree(xyz)


def _nearest_from_trees(parts, src_lon, src_lat, dst_xyz, dst_lon, dst_lat, geod, candidates):
    """Index of, and geodesic distance (m) to, the nearest source point of each target.

    ``parts`` lists ``(cells, tree)``: a k-d tree on the ellipsoidal Cartesian
    coordinates of the source points ``cells`` (positions in ``src_lon``).  The
    ``candidates`` nearest points of every tree, by chord length, are compared
    by exact geodesic distance and the nearest wins.  The union of the
    per-tree candidates contains the overall ``candidates`` nearest, so
    splitting the points over several trees changes nothing.

    Chord ``c`` and geodesic ``s`` satisfy ``s = c * asin(x) / x`` with ``x =
    c / (2R)`` (R the radius of curvature), that is ``s ~ c * (1 + x**2 / 6)``:
    the two orders differ only between points whose distances agree to a
    relative ``x**2 / 6`` (2.6e-4 at 500 km), so the result is exact unless more
    than ``candidates`` points lie within that margin of the nearest.
    """
    n = dst_lon.size
    found = []
    for cells, tree in parts:
        k = int(min(max(int(candidates), 1), cells.size))
        cand = tree.query(dst_xyz, k)
        found.append(cells[cand.reshape(n, k)])
    cand = np.concatenate(found, axis=1)
    k = cand.shape[1]
    dist = geod.inv(
        np.repeat(dst_lon, k),
        np.repeat(dst_lat, k),
        src_lon[cand.ravel()],
        src_lat[cand.ravel()],
    )[2].reshape(n, k)
    best = np.argmin(dist, axis=1)
    rows = np.arange(n)
    return cand[rows, best], dist[rows, best]


def _pixel_diagonal_m(lon, lat, ellipsoid):
    """Largest sampled geodesic length (m) between diagonally adjacent pixel centres."""
    ny, nx = lon.shape
    sy, sx = max(1, ny // 150), max(1, nx // 150)
    if ny > 1 and nx > 1:
        a = (lon[:-1, :-1][::sy, ::sx], lat[:-1, :-1][::sy, ::sx])
        b = (lon[1:, 1:][::sy, ::sx], lat[1:, 1:][::sy, ::sx])
    elif nx > 1:
        a, b = (
            (lon[:, :-1][:, ::sx], lat[:, :-1][:, ::sx]),
            (lon[:, 1:][:, ::sx], lat[:, 1:][:, ::sx]),
        )
    elif ny > 1:
        a, b = (lon[:-1][::sy], lat[:-1][::sy]), (lon[1:][::sy], lat[1:][::sy])
    else:
        return np.inf
    d = geod_of(ellipsoid).inv(a[0].ravel(), a[1].ravel(), b[0].ravel(), b[1].ravel())[2]
    d = d[np.isfinite(d)]
    return float(d.max()) if d.size else np.inf


def _check_candidates(candidates) -> int:
    if isinstance(candidates, (bool, np.bool_)) or not isinstance(candidates, (int, np.integer)):
        raise ValueError(f"'candidates' must be an integer >= 1; got {candidates!r}.")
    if candidates < 1:
        raise ValueError(f"'candidates' must be >= 1; got {candidates}.")
    return int(candidates)


def _check_max_distance(max_distance_m, *, allow_pixel=False):
    """``None``, ``"pixel"`` (if allowed) or a non-negative number of metres."""
    if max_distance_m is None or (allow_pixel and max_distance_m == "pixel"):
        return max_distance_m
    try:
        value = float(max_distance_m)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"'max_distance_m' must be a number of metres; got {max_distance_m!r}."
        ) from exc
    if not value >= 0.0:  # also NaN
        raise ValueError(f"'max_distance_m' must be >= 0 and not NaN; got {max_distance_m!r}.")
    return value


def _leaf_ranges(source_level, sorted_ids, levels, cell_ids):
    """Range ``[lo, hi)`` of the sorted source cells that each leaf covers.

    A leaf at or above the source level covers the source cells inside it
    (a contiguous range of sorted ids); a finer leaf covers the one source cell
    that contains it.  Also returns the number of source cells the leaf spans
    in a complete source (``4**k``, or 1 for finer leaves).
    """
    shift = 2 * (source_level - levels)
    coarse = shift >= 0
    first = np.where(coarse, cell_ids << np.maximum(shift, 0), cell_ids >> np.maximum(-shift, 0))
    last = np.where(coarse, (cell_ids + 1) << np.maximum(shift, 0), first + 1)
    lo = np.searchsorted(sorted_ids, first, side="left")
    hi = np.searchsorted(sorted_ids, last, side="left")
    total = np.where(coarse, 4.0 ** np.maximum(shift // 2, 0), 1.0)
    return lo, hi, total


def _gather_positions(lo, hi):
    """Positions ``lo[i]..hi[i]-1`` of every leaf, concatenated (ranges may overlap)."""
    lens = hi - lo
    ends = np.cumsum(lens)
    total = int(ends[-1]) if ends.size else 0
    pos = np.arange(total) - np.repeat(ends - lens, lens) + np.repeat(lo, lens)
    return pos, lens


def _blocks(lens, budget):
    """Leaf block boundaries, each block covering at most ``budget`` cells (>= 1 leaf)."""
    ends = np.cumsum(lens)
    bounds, a = [0], 0
    while a < lens.size:
        base = int(ends[a - 1]) if a else 0
        b = int(np.searchsorted(ends, base + budget, side="right"))
        a = min(max(b, a + 1), lens.size)
        bounds.append(a)
    return bounds


def source_ids_for_leaves(source_level, levels=None, cell_ids=None, *, zuniq=None) -> np.ndarray:
    """Sorted unique NESTED ids, at ``source_level``, of the cells the leaves read.

    These are the source cells that ``aggregate_to_leaves`` and
    ``field_to_leaves(rule="parent")`` use (cells inside the leaves at or above
    the source level, the containing cell for finer leaves), so a lazy field
    can be restricted to them before it is loaded.  The ``"nearest"`` rule and
    the ``fallback`` may read cells outside this set.
    """
    source_level = _check_level(source_level, "source_level")
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq=zuniq)
    shift = 2 * (source_level - levels)
    coarse = shift >= 0
    first = np.where(coarse, cell_ids << np.maximum(shift, 0), cell_ids >> np.maximum(-shift, 0))
    last = np.where(coarse, (cell_ids + 1) << np.maximum(shift, 0), first + 1)
    pos, _ = _gather_positions(first, last)
    return np.unique(pos)


# ---------------------------------------------------------------------------
# statistics of consecutive segments
# ---------------------------------------------------------------------------


def _segment_stats(v, ok, lens, stats, thresholds, with_valid) -> dict:
    """Statistics of the consecutive segments of ``v`` (length ``lens`` each).

    ``ok`` marks the valid cells; the cells that count are valid and finite.
    Empty segments, and segments with no counted value, give ``count == 0`` and
    NaN elsewhere.
    """
    n = lens.size
    m = ok & np.isfinite(v)
    leaf = np.repeat(np.arange(n), lens)
    count = np.bincount(leaf, weights=m.astype(np.float64), minlength=n)
    has = count > 0
    safe = np.where(has, count, 1.0)
    out: dict[str, np.ndarray] = {}
    mean = None
    if "mean" in stats or "std" in stats:
        total = np.bincount(leaf, weights=np.where(m, v, 0.0), minlength=n)
        mean = np.where(has, total / safe, np.nan)
    if "count" in stats:
        out["count"] = count.astype(np.int64)
    if "mean" in stats:
        out["mean"] = mean
    if "std" in stats:
        dev = np.where(m, v - np.where(has, mean, 0.0)[leaf], 0.0)
        sq = np.bincount(leaf, weights=dev * dev, minlength=n)
        out["std"] = np.where(has, np.sqrt(sq / safe), np.nan)
    if "min" in stats or "max" in stats:
        starts = (np.cumsum(lens) - lens)[lens > 0]
        for name, ufunc, fill in (("min", np.minimum, np.inf), ("max", np.maximum, -np.inf)):
            if name not in stats:
                continue
            res = np.full(n, np.nan)
            if starts.size:
                res[lens > 0] = ufunc.reduceat(np.where(m, v, fill), starts)
            out[name] = np.where(has, res, np.nan)
    for name, (op, value) in thresholds.items():
        hit = np.bincount(leaf, weights=(m & op(v, value)).astype(np.float64), minlength=n)
        out[name] = np.where(has, hit / safe, np.nan)
    if with_valid:
        out["valid_count"] = np.bincount(leaf, weights=ok.astype(np.float64), minlength=n).astype(
            np.int64
        )
    return out


def _concat(parts) -> dict:
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


# ---------------------------------------------------------------------------
# aggregate_to_leaves
# ---------------------------------------------------------------------------


def aggregate_to_leaves(
    values,
    source_level,
    source_ids,
    levels=None,
    cell_ids=None,
    *,
    zuniq=None,
    stats=_STATS,
    thresholds=None,
    valid=None,
) -> dict[str, np.ndarray]:
    """Per-leaf statistics of a field given on HEALPix at one level.

    Parameters
    ----------
    values
        One-dimensional array on the source cells (any numeric dtype, NaN
        allowed; masked arrays are refused, pass ``filled(nan)`` and ``valid``).
    source_level
        NESTED level of the source cells (an integer).
    source_ids
        NESTED ids of the source cells (same length as ``values``, any order,
        unique; the source need not be complete).
    levels, cell_ids
        The leaves (NESTED), or ``zuniq`` instead.
    stats
        Any of ``"count"``, ``"mean"``, ``"std"`` (population, ``ddof=0``),
        ``"min"``, ``"max"``.  Means are unweighted means over source cells,
        which have equal area.
    thresholds
        Mapping ``name -> value`` or ``name -> (op, value)`` with ``op`` in
        ``">"``, ``">="``, ``"<"``, ``"<="`` (a bare value means ``">"``).  The
        result ``name`` is the share of the counted source cells of the leaf
        that satisfy it, for example ``{"deeper_20": 20.0}`` on a depth field.
        A name equal to a statistic or to another output
        (``"valid_fraction"``...) raises ``ValueError``.
    valid
        Optional boolean array on the source cells (for example water).  Only
        valid, finite cells are counted in the statistics.

    Returns
    -------
    dict of numpy.ndarray
        One array per statistic and threshold, in leaf order; ``count`` is
        ``int64`` and the others ``float64``, NaN where the leaf has no counted
        cell.  With ``valid``: ``valid_count`` (valid source cells in the leaf)
        and ``valid_fraction`` (``valid_count`` over the cells the leaf spans,
        ``4**(source_level - level)``; source cells that are absent are not
        valid, so a leaf outside the source has fraction 0).

    Notes
    -----
    A leaf at or above the source level aggregates the source cells inside it
    (``id >> 2 * (source_level - level)`` equals the leaf id).  A leaf finer
    than the source takes the value of the source cell that contains it:
    ``count`` is 1 (or 0 if the cell is not valid), ``std`` is 0, and
    ``valid_fraction`` is 1 or 0; thresholds give 0 or 1.

    Cost: one sort of the source ids (skipped if already sorted), two binary
    searches per leaf and one pass over the covered source cells in blocks of
    at most ``2**20`` cells (one leaf larger than that is a block of its
    own), vectorised with ``bincount`` and ``reduceat``.
    The sort dominates for a shuffled source (see the timings in the changelog).
    """
    stats = _check_stats(stats)
    thresholds = _check_thresholds(thresholds)
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq=zuniq)
    values = _check_values(values)
    if values.ndim != 1:
        raise ValueError("'values' must be one-dimensional (use field_to_leaves for extra axes).")
    source_level, ids, order = _prepare_source(source_level, source_ids, values.size)
    valid = _check_valid(valid, values.shape)
    lo, hi, total = _leaf_ranges(source_level, ids, levels, cell_ids)
    lens = hi - lo
    parts = []
    bounds = _blocks(lens, _BLOCK)
    for a, b in zip(bounds[:-1], bounds[1:]):
        pos, ln = _gather_positions(lo[a:b], hi[a:b])
        src = pos if order is None else order[pos]
        ok = np.ones(src.size, dtype=bool) if valid is None else valid[src]
        parts.append(
            _segment_stats(
                values[src].astype(np.float64), ok, ln, stats, thresholds, valid is not None
            )
        )
    out = _concat(parts)
    if valid is not None:
        out["valid_fraction"] = out["valid_count"] / total
    return out


# ---------------------------------------------------------------------------
# raster_to_leaves
# ---------------------------------------------------------------------------


def raster_to_leaves(
    values,
    lon,
    lat,
    levels=None,
    cell_ids=None,
    *,
    zuniq=None,
    ellipsoid: str = "WGS84",
    stats=_STATS,
    thresholds=None,
    valid=None,
    fallback: str | None = None,
    max_distance_m: float | str | None = "pixel",
    candidates: int = 8,
) -> dict[str, np.ndarray]:
    """Per-leaf statistics of a latitude/longitude raster.

    Each pixel is assigned, by its centre, to the leaf that contains it
    (:func:`leaves_containing`); pixels in no leaf are ignored.  A pixel centre
    exactly on a cell boundary goes to the cell ``healpix_geo`` assigns it.

    Parameters
    ----------
    values
        Two-dimensional array ``(ny, nx)`` (masked arrays are refused).
    lon, lat
        Pixel-centre longitude and latitude in degrees: either two
        one-dimensional axes (``lon`` of length ``nx``, ``lat`` of length
        ``ny``) or two arrays of the shape of ``values``.
    levels, cell_ids, zuniq
        The leaves.
    ellipsoid
        Ellipsoid of the HEALPix grid and of the geodesics of ``fallback``
        (any case, as in :func:`leaves_containing`).
    stats, thresholds, valid
        As in :func:`aggregate_to_leaves` (``valid`` has the shape of
        ``values``).  With ``valid``, ``valid_count`` and ``valid_fraction``
        refer to the pixels used for the leaf.
    fallback
        ``None`` (default) or ``"nearest"``: see the caveat below.
    max_distance_m
        With ``fallback``: a leaf whose nearest pixel centre is farther than
        this (geodesic metres) stays without data.  The default ``"pixel"`` is
        one pixel diagonal, the largest geodesic distance between diagonally
        adjacent pixel centres among up to about 150 x 150 sampled positions of
        the raster; a leaf smaller than a pixel and inside the raster is within
        half of it of a centre, so this keeps leaves outside the raster
        footprint, or in a gap of NaN coordinates, without data.  ``None``
        removes the bound (a leaf then takes the nearest pixel however far it
        is).  Ignored, with a warning, when ``fallback`` is ``None``.
    candidates
        Candidates per leaf in the nearest search of ``fallback`` (>= 1).

    Returns
    -------
    dict of numpy.ndarray
        As :func:`aggregate_to_leaves`, plus ``pixels`` (pixels used for the
        leaf: those whose centre lies in it, or the one fallback pixel) and,
        with ``fallback``, ``from_fallback`` (bool) and ``nearest_distance_m``
        (0 for leaves filled from their own pixels).  ``valid_fraction`` is
        ``valid_count / pixels`` (0 where ``pixels`` is 0), so ``valid_count <=
        pixels`` always.

    Notes
    -----
    Statistics are unweighted means over the pixel centres in the leaf: for a
    raster that is not equal-area they are not area means, and only pixel
    *centres* are tested, so a leaf holds a count of pixels that approximates
    its area share.  A leaf with no pixel centre inside (smaller than the pixel
    spacing) has ``pixels == 0`` and gives ``count`` 0 and NaN.

    ``fallback="nearest"`` applies **only to such leaves** (``pixels == 0``)
    that lie within ``max_distance_m`` of a pixel centre (by default one pixel
    diagonal, so not to leaves outside the raster).
    Such a leaf takes the pixel whose centre is nearest to the leaf centre
    (the pixel that contains it, for a regular raster), *whatever its validity*,
    and then ``valid`` and NaN apply to that pixel: a leaf of land whose pixels
    are all invalid never gets a value.  A valid pixel gives ``count`` 1,
    ``mean``, ``min`` and ``max`` equal to its value, ``std`` 0 and thresholds 0
    or 1; an invalid one gives ``count`` 0, ``valid_count`` 0 and NaN.
    """
    stats = _check_stats(stats)
    thresholds = _check_thresholds(thresholds)
    if fallback not in (None, "nearest"):
        raise ValueError("'fallback' must be None or 'nearest'.")
    max_distance_m = _check_max_distance(max_distance_m, allow_pixel=True)
    candidates = _check_candidates(candidates)
    if fallback is None and max_distance_m != "pixel":
        warnings.warn("'max_distance_m' is ignored without fallback='nearest'.", stacklevel=2)
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq=zuniq)
    ellipsoid = _check_ellipsoid(ellipsoid)
    values = _check_values(values)
    if values.ndim != 2:
        raise ValueError("'values' must be a two-dimensional (ny, nx) array.")
    lon = _check_values(lon, "lon").astype(np.float64)
    lat = _check_values(lat, "lat").astype(np.float64)
    if lon.ndim == 1 and lat.ndim == 1:
        if (lat.size, lon.size) != values.shape:
            raise ValueError("1-D 'lat' and 'lon' must have the lengths ny and nx of 'values'.")
        lon, lat = np.meshgrid(lon, lat)
    if lon.shape != values.shape or lat.shape != values.shape:
        raise ValueError("'lon' and 'lat' must be axes of the raster or have its shape.")
    valid = _check_valid(valid, values.shape)
    lon2d, lat2d = lon, lat
    lon, lat, vflat = lon.ravel(), lat.ravel(), values.ravel()
    okflat = None if valid is None else valid.ravel()
    nl = levels.size

    leaf_of = np.empty(lon.size, dtype=np.int64)
    for s in range(0, lon.size, _BLOCK):
        leaf_of[s : s + _BLOCK] = leaves_containing(
            lon[s : s + _BLOCK], lat[s : s + _BLOCK], levels, cell_ids, ellipsoid=ellipsoid
        )
    inside = np.flatnonzero(leaf_of >= 0)
    order = inside[np.argsort(leaf_of[inside], kind="stable")]
    lens = np.bincount(leaf_of[order], minlength=nl)
    starts = np.cumsum(lens) - lens
    parts = []
    bounds = _blocks(lens, _BLOCK)
    for a, b in zip(bounds[:-1], bounds[1:]):
        src = order[starts[a] : starts[b - 1] + lens[b - 1]]
        ok = np.ones(src.size, dtype=bool) if okflat is None else okflat[src]
        parts.append(
            _segment_stats(
                vflat[src].astype(np.float64), ok, lens[a:b], stats, thresholds, valid is not None
            )
        )
    out = _concat(parts)
    pixels = lens.astype(np.int64)
    from_fb = np.zeros(nl, dtype=bool)
    dist = np.zeros(nl)
    if fallback == "nearest":
        need = np.flatnonzero(lens == 0)
        if need.size:
            clon, clat = _centres(levels[need], cell_ids[need], ellipsoid)
            usable = np.flatnonzero(np.isfinite(lon) & np.isfinite(lat))
            if usable.size == 0:
                raise ValueError("The raster has no finite pixel centre.")
            geod = geod_of(ellipsoid)
            tree = _point_index(_ecef(lon[usable], lat[usable], geod))
            idx, d = _nearest_from_trees(
                [(usable, tree)], lon, lat, _ecef(clon, clat, geod), clon, clat, geod, candidates
            )
            pix = idx
            limit = (
                _pixel_diagonal_m(lon2d, lat2d, ellipsoid)
                if max_distance_m == "pixel"
                else max_distance_m
            )
            use = np.ones(need.size, dtype=bool) if limit is None else d <= limit
            val = vflat[pix].astype(np.float64)
            pok = np.ones(need.size, dtype=bool) if okflat is None else okflat[pix]
            good = use & pok & np.isfinite(val)
            n_use = need[use]
            dist[need] = d
            from_fb[n_use] = True
            pixels[n_use] = 1
            n_good = need[good]
            for name in ("mean", "min", "max"):
                if name in out:
                    out[name][n_good] = val[good]
            if "std" in out:
                out["std"][n_good] = 0.0
            if "count" in out:
                out["count"][n_good] = 1
            for name, (op, value) in thresholds.items():
                out[name][n_good] = op(val[good], value).astype(np.float64)
            if valid is not None:
                out["valid_count"][n_use] = pok[use].astype(np.int64)
    out["pixels"] = pixels
    if valid is not None:
        out["valid_fraction"] = np.divide(
            out["valid_count"], pixels, out=np.zeros(nl), where=pixels > 0
        )
    if fallback == "nearest":
        out["from_fallback"] = from_fb
        out["nearest_distance_m"] = dist
    return out


# ---------------------------------------------------------------------------
# field_to_leaves
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FieldOnLeaves:
    """Result of :func:`field_to_leaves`.

    All three arrays have shape ``lead + (n_leaves,)``: the leading axes of the
    input followed by the leaf axis.

    Attributes
    ----------
    values
        Values on the leaves, NaN where the leaf has none.
    distance_m
        Geodesic distance in metres from the leaf centre to the field cell
        centre used when the value came from a nearest search (``"nearest"``
        rule or ``fallback``); 0 where the value came from the leaf's own cell
        or cells (``"parent"``); NaN where the leaf has no value.  Where the
        distance is greater than ``max_distance_m`` the value is NaN and the
        distance is kept.
    source_index
        Position in ``source_ids`` of the single field cell the value came from;
        ``-1`` where there is none, where the value is a mean over several cells
        (leaves coarser than the field) or where the leaf has no value.
    """

    values: np.ndarray
    distance_m: np.ndarray
    source_index: np.ndarray


def field_to_leaves(
    values,
    source_level,
    source_ids,
    levels=None,
    cell_ids=None,
    *,
    zuniq=None,
    rule: str = "parent",
    fallback: str | None = None,
    valid=None,
    ellipsoid: str = "WGS84",
    max_distance_m: float | None = None,
    candidates: int = 8,
) -> FieldOnLeaves:
    """Read a single-level HEALPix field at each leaf of a leaf set.

    Parameters
    ----------
    values
        Array ``(..., n_cells)`` on the source cells; leading axes (time,
        depth...) are carried through without a Python loop over them.  Masked
        arrays are refused.  An input with a zero-length leading axis gives
        empty results with either rule.
    source_level, source_ids
        NESTED level and ids of the field cells (any order, unique).
    levels, cell_ids, zuniq
        The leaves.
    rule
        ``"parent"``: a leaf at or finer than the field level takes the value
        of the field cell that contains it; a leaf *coarser* than the field
        level takes the **mean of the valid field cells inside it**, per leading
        index.  A leaf whose cell is absent, invalid or NaN gets NaN (and a
        coarse leaf with no valid cell inside, NaN), unless ``fallback`` is set.
        ``"nearest"``: the nearest valid field cell *centre* to the leaf
        centre by geodesic distance (not the cell that contains the leaf: a
        leaf inside a valid cell may take another cell if that centre is nearer;
        a coarse leaf is represented by its centre, not by the cells inside it).
    fallback
        ``None`` or ``"nearest"``, with ``rule="parent"`` only: a leaf that
        would get NaN at some leading index takes, at that index, the nearest
        valid cell centre at that index ("parent, else nearest": coastal and
        river leaves).  The distance is returned per index.
    valid
        Boolean mask of the usable field cells, shape ``(n_cells,)`` or the
        shape of ``values``.  A cell is usable at an index when it is ``valid``
        **and finite there**: validity is per leading index (a ``(time, depth,
        cells)`` model that is NaN below the seabed has a different usable set
        at each depth), so the nearest cell is searched among the cells usable
        at that index, never among cells that are NaN there.
    ellipsoid
        Ellipsoid of the grid and of the distances (any case).
    max_distance_m
        A value taken by a nearest search from farther than this (metres, >= 0)
        is replaced by NaN (the distance is still reported).  Ignored, with a
        warning, for ``rule="parent"`` without ``fallback``.
    candidates
        Candidates per leaf (>= 1) proposed by a k-d tree on ellipsoidal
        Cartesian coordinates before the exact geodesic comparison; see the
        bound in the notes.

    Returns
    -------
    FieldOnLeaves
        ``values``, ``distance_m`` (so the caller can refuse far matches) and
        ``source_index``, each of shape ``lead + (n_leaves,)`` where ``lead``
        is the shape of the leading axes of ``values``.  They are materialised
        ``(T, n_leaves)`` arrays for ``T`` leading combinations: mind the memory
        for a long time axis (8 bytes per element each, and ``need``, a bool
        array of the same size, while the call runs).

    Notes
    -----
    **Nearest search.**  Candidates are the ``candidates`` nearest cells by
    chord length; the nearest by geodesic distance among them is returned,
    which is the true nearest unless more than ``candidates`` cells are within
    a relative ``x**2 / 6`` of its distance ``s`` (``x = s / 2R``, R the radius
    of curvature: 2.6e-4 at 500 km).  The Cartesian coordinates of the cells
    are computed once.

    **Cost.**  Rows (leading combinations) with the same usable-cell pattern
    share one search.  One k-d tree holds the cells usable in *every* row and a
    small tree per pattern holds the cells that change, so a pattern that
    differs from the others by few cells is cheap.  Worst case, every row has a
    different pattern that changes many cells (intertidal cells at 744 hourly
    steps): about 0.2 to 0.6 s per distinct pattern on 10**6 cells, 2.5 to
    8 minutes for 744 patterns.

    **Memory.**  Only covered cells are gathered and cast, in blocks of at most
    ``2**22`` values (the time axis is chunked as well when one leaf covers
    many cells), and the usable mask is built in row chunks of about 64 MiB and
    kept packed (1/8 byte per value).  Measured with ``tracemalloc`` on a
    ``(200, 10**6)`` float32 field (763 MiB) and 18,000 leaves, with 20 % of
    the cells NaN in every row: peak allocation during the call, outputs
    included (82 MiB), 181 MiB for ``"parent"``, 334 MiB for ``"parent"`` with
    ``fallback`` and 293 MiB for ``"nearest"``; on 40 rows with a distinct
    pattern each, 161 MiB for a 153 MiB input.  The peak grows with the outputs
    (``3 * T * n_leaves * 8`` bytes) and the cell count, not with the input
    size times a constant.  :func:`source_ids_for_leaves` gives the cells the
    ``"parent"`` rule reads, to subset a lazy field.
    """
    if rule not in ("parent", "nearest"):
        raise ValueError("'rule' must be 'parent' or 'nearest'.")
    if fallback not in (None, "nearest"):
        raise ValueError("'fallback' must be None or 'nearest'.")
    if fallback is not None and rule != "parent":
        raise ValueError("'fallback' goes with rule='parent'; rule='nearest' already searches.")
    max_distance_m = _check_max_distance(max_distance_m)
    candidates = _check_candidates(candidates)
    if max_distance_m is not None and rule == "parent" and fallback is None:
        warnings.warn("'max_distance_m' is ignored without fallback='nearest'.", stacklevel=2)
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq=zuniq)
    ellipsoid = _check_ellipsoid(ellipsoid)
    values = _check_values(values)
    if values.ndim < 1:
        raise ValueError("'values' must have at least one axis (the cells).")
    n_cells = values.shape[-1]
    if n_cells == 0:
        raise ValueError("The field is empty: no cells on the last axis.")
    source_level, ids, order = _prepare_source(source_level, source_ids, n_cells)
    valid = _check_valid(valid, values.shape, allow_rows=True)
    lead = values.shape[:-1]
    t_n = int(np.prod(lead)) if lead else 1
    nl = levels.size
    shape = lead + (nl,)
    if t_n == 0:
        return FieldOnLeaves(
            np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape, -1, dtype=np.intp)
        )
    flat = values.reshape(t_n, n_cells)
    vmask = None
    if valid is not None:
        vmask = valid if valid.ndim == 1 else valid.reshape(t_n, n_cells)

    def usable_rows(rows):
        """Finite and valid cells of the rows ``rows`` (a slice): bool ``(rows, n_cells)``."""
        ok = np.isfinite(flat[rows])
        if vmask is not None:
            ok &= vmask if vmask.ndim == 1 else vmask[rows]
        return ok

    out = np.full((t_n, nl), np.nan)
    src_idx = np.full((t_n, nl), -1, dtype=np.intp)
    dist = np.full((t_n, nl), np.nan)

    if rule == "parent":
        lo, hi, _ = _leaf_ranges(source_level, ids, levels, cell_ids)
        lens = hi - lo
        single = (levels >= source_level) & (lens == 1)
        own = np.full(nl, -1, dtype=np.intp)
        own[single] = lo[single] if order is None else order[lo[single]]
        tc = int(min(t_n, max(1, _BLOCK_FIELD // max(int(lens.max()), 1))))
        bounds = _blocks(lens * tc, _BLOCK_FIELD)
        for t0 in range(0, t_n, tc):
            t1 = min(t0 + tc, t_n)
            chunk = flat[t0:t1]
            for a, b in zip(bounds[:-1], bounds[1:]):
                pos, ln = _gather_positions(lo[a:b], hi[a:b])
                srcpos = pos if order is None else order[pos]
                v = chunk[:, srcpos].astype(np.float64)
                ok = np.isfinite(v)
                if vmask is not None:
                    ok &= vmask[srcpos] if vmask.ndim == 1 else vmask[t0:t1][:, srcpos]
                nz = ln > 0
                starts = (np.cumsum(ln) - ln)[nz]
                if starts.size:
                    s = np.add.reduceat(np.where(ok, v, 0.0), starts, axis=1)
                    k = np.add.reduceat(ok.astype(np.float64), starts, axis=1)
                    blk = out[t0:t1, a:b]
                    blk[:, nz] = np.divide(s, k, out=np.full_like(s, np.nan), where=k > 0)
        got = np.isfinite(out)
        dist[got] = 0.0
        src_idx[:] = np.where(got & single[None, :], own[None, :], -1)
        need = ~got if fallback == "nearest" else None
    else:
        need = np.ones((t_n, nl), dtype=bool)

    if need is not None and need.any():
        geod = geod_of(ellipsoid)
        cell_lon, cell_lat = (
            np.asarray(c)
            for c in nested.healpix_to_lonlat(
                np.asarray(source_ids).astype(np.uint64), source_level, ellipsoid=ellipsoid
            )
        )
        cell_xyz = _ecef(cell_lon, cell_lat, geod)
        leaf_lon, leaf_lat = _centres(levels, cell_ids, ellipsoid)
        leaf_xyz = _ecef(leaf_lon, leaf_lat, geod)
        # usable-cell patterns per row, from row chunks (never the full bool matrix)
        rc = max(1, (1 << 26) // n_cells)
        packs = []
        base = np.ones(n_cells, dtype=bool)  # usable in every row
        for r0 in range(0, t_n, rc):
            ok = usable_rows(slice(r0, r0 + rc))
            base &= ok.all(axis=0)
            packs.append(np.packbits(ok, axis=1))
        packed = np.ascontiguousarray(np.concatenate(packs))
        if rule == "nearest" and not packed.any():
            raise ValueError("There is no valid cell to take a nearest value from.")
        rows_void = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
        _, first, inverse = np.unique(rows_void, return_index=True, return_inverse=True)
        inverse = inverse.ravel()
        del packs, packed, rows_void
        base_cells = np.flatnonzero(base)
        base_tree = _point_index(cell_xyz[base_cells]) if base_cells.size else None
        for g, row0 in enumerate(first):
            rows = np.flatnonzero(inverse == g)
            cells = np.flatnonzero(usable_rows(slice(int(row0), int(row0) + 1))[0])
            leaves = np.flatnonzero(need[rows].any(axis=0))
            if cells.size == 0 or leaves.size == 0:
                continue
            parts = [(base_cells, base_tree)] if base_cells.size else []
            extra = cells[~base[cells]]
            if extra.size:
                parts.append((extra, _point_index(cell_xyz[extra])))
            chosen, d = _nearest_from_trees(
                parts,
                cell_lon,
                cell_lat,
                leaf_xyz[leaves],
                leaf_lon[leaves],
                leaf_lat[leaves],
                geod,
                candidates,
            )
            within = (
                np.ones(leaves.size, dtype=bool) if max_distance_m is None else d <= max_distance_m
            )
            step = max(1, _BLOCK_FIELD // leaves.size)
            for r0 in range(0, rows.size, step):
                sel = np.ix_(rows[r0 : r0 + step], leaves)
                want = need[sel]
                take = want & within[None, :]
                cur = out[sel]
                np.copyto(cur, flat[np.ix_(rows[r0 : r0 + step], chosen)], where=take)
                out[sel] = cur
                cur = src_idx[sel]
                np.copyto(cur, np.broadcast_to(chosen, cur.shape), where=take)
                src_idx[sel] = cur
                cur = dist[sel]
                np.copyto(cur, np.broadcast_to(d, cur.shape), where=want)
                dist[sel] = cur

    return FieldOnLeaves(out.reshape(shape), dist.reshape(shape), src_idx.reshape(shape))
