"""Put gridded values on a mixed-level HEALPix leaf set.

This is the "leaf-set building" part of the package: it uses only the public
leaf-set API (:mod:`healpix_analyse.leaf_set`) and ``healpix_geo``, and imports
nothing from the convolution or filter code, so that it can move to its own
repository as a file copy.

Generic helpers that bring a field already on HEALPix (one fine level), a
latitude/longitude raster or a model field regridded to HEALPix onto the
*leaves* of a leaf set (see :mod:`healpix_analyse.leaf_set`), given as NESTED
``(levels, cell_ids)`` or as ``zuniq``.  Typical uses: the bathymetry of a
map on HEALPix level 14 summarised per leaf (mean, minimum, share of cells
deeper than 20 m, wet fraction), and an ocean-model temperature at level 10
read at each leaf.

* :func:`aggregate_to_leaves`: statistics of a single-level HEALPix field
  per leaf.
* :func:`raster_to_leaves`: statistics of a lat/lon raster per leaf.
* :func:`field_to_leaves`: the value of a single-level field at each leaf
  (the cell that contains it, or the nearest valid cell), with leading
  dimensions such as time.

All results follow the order of the leaves given.  Geometry is on
``ellipsoid`` (``"WGS84"`` by default, passed explicitly to ``healpix_geo``);
distances are geodesic lengths in metres.

Using a pyramid
---------------
A source available at several levels (for example a map at level 14 and its
coarser levels) needs no special function: group the leaves by level and call
:func:`aggregate_to_leaves` once per group with the *coarsest source level that
is not coarser than the leaves of the group* (a source level equal to the leaf
level, or finer, never loses information).  ``min``, ``max`` and the shares
above a threshold are exact only from the finest level, because a coarser
pyramid level holds means; use the finest level for them and a coarser one
only for ``mean`` (and for ``count``-weighted combinations of means).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from healpix_geo import nested
from healpix_geo import zuniq as zuniq_codes
from pyproj import Geod

from healpix_analyse.leaf_set import leaves_containing

__all__ = [
    "aggregate_to_leaves",
    "raster_to_leaves",
    "field_to_leaves",
    "FieldOnLeaves",
]

_STATS = ("count", "mean", "std", "min", "max")
_OPS = {
    ">": np.greater,
    ">=": np.greater_equal,
    "<": np.less,
    "<=": np.less_equal,
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _resolve_leaves(levels, cell_ids, *, zuniq=None):
    """``(levels, cell_ids)`` int64 arrays from either form of a leaf set.

    Checks integer dtype, level and id ranges, duplicates and overlap, in the
    order of the input.  The 2:1 balance of `validate_leaves` is not
    needed to read values and is not checked.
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
    if not isinstance(ellipsoid, str):
        raise TypeError("'ellipsoid' must be a string (for example 'WGS84' or 'sphere').")
    return ellipsoid


def _geodesic_m(lon1, lat1, lon2, lat2, ellipsoid) -> np.ndarray:
    """Geodesic distance in metres between points (Karney, as in healpix-geo)."""
    try:
        geod = Geod(ellps=ellipsoid)
    except Exception as exc:
        raise ValueError(f"unknown ellipsoid: {ellipsoid!r}") from exc
    return geod.inv(lon1, lat1, lon2, lat2)[2]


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
        if isinstance(spec, (int, float, np.integer, np.floating)):
            op, value = ">", float(spec)
        else:
            op, value = spec
        if op not in _OPS:
            raise ValueError(
                f"Threshold {name!r}: operator must be one of {list(_OPS)}; got {op!r}."
            )
        out[str(name)] = (_OPS[op], float(value))
    return out


def _segment_stats(v, m, lens, stats, thresholds) -> dict:
    """Statistics of the consecutive segments of ``v`` (length ``lens`` each).

    ``m`` marks the values that count.  Empty segments, and segments with no
    counted value, give ``count == 0`` and NaN elsewhere.
    """
    n = lens.size
    leaf = np.repeat(np.arange(n), lens)
    mf = m.astype(np.float64)
    count = np.bincount(leaf, weights=mf, minlength=n)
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
        out["std"] = np.where(
            has, np.sqrt(np.bincount(leaf, weights=dev * dev, minlength=n) / safe), np.nan
        )
    if "min" in stats or "max" in stats:
        starts = (np.cumsum(lens) - lens)[lens > 0]
        for name, ufunc, fill in (("min", np.minimum, np.inf), ("max", np.maximum, -np.inf)):
            if name not in stats:
                continue
            res = np.full(n, np.nan)
            if starts.size:
                red = ufunc.reduceat(np.where(m, v, fill), starts)
                res[lens > 0] = red
            out[name] = np.where(has, res, np.nan)
    for name, (op, value) in thresholds.items():
        hit = np.bincount(leaf, weights=(m & op(v, value)).astype(np.float64), minlength=n)
        out[name] = np.where(has, hit / safe, np.nan)
    return out


def _unit_vectors(lon, lat) -> np.ndarray:
    lo, la = np.radians(lon), np.radians(lat)
    return np.stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)), axis=-1)


def _nearest_valid(src_lon, src_lat, dst_lon, dst_lat, ellipsoid, candidates):
    """Index of, and geodesic distance (m) to, the nearest source point.

    A k-d tree on unit vectors proposes ``candidates`` points per target; the
    nearest of them by exact geodesic distance wins.  Returns ``(index,
    distance_m)`` with positions in the source arrays.
    """
    try:
        from scipy.spatial import cKDTree
    except ImportError as exc:  # pragma: no cover
        raise ImportError("The nearest-neighbour search needs SciPy (pip install scipy).") from exc
    if src_lon.size == 0:
        raise ValueError("There is no valid cell or pixel to take a nearest value from.")
    k = int(min(max(candidates, 1), src_lon.size))
    tree = cKDTree(_unit_vectors(src_lon, src_lat))
    _, cand = tree.query(_unit_vectors(dst_lon, dst_lat), k=k, workers=-1)
    cand = cand.reshape(dst_lon.size, k)
    dist = _geodesic_m(
        np.repeat(dst_lon, k),
        np.repeat(dst_lat, k),
        src_lon[cand.ravel()],
        src_lat[cand.ravel()],
        ellipsoid,
    ).reshape(dst_lon.size, k)
    best = np.argmin(dist, axis=1)
    rows = np.arange(dst_lon.size)
    return cand[rows, best], dist[rows, best]


def _prepare_source(source_level, source_ids, n_values):
    source_level = int(source_level)
    if not 0 <= source_level <= 29:
        raise ValueError("'source_level' must lie between 0 and 29.")
    ids = np.asarray(source_ids)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("The source cell ids must be a one-dimensional integer array.")
    if ids.size != n_values:
        raise ValueError(
            f"The source has {ids.size} cell ids but the values have {n_values} cells (last axis)."
        )
    ids = ids.astype(np.int64)
    if ids.size and (ids.min() < 0 or ids.max() >= 12 * 4**source_level):
        raise ValueError(f"Source cell ids must lie in [0, 12 * 4**{source_level}).")
    order = None
    if ids.size > 1 and not np.all(ids[1:] > ids[:-1]):
        order = np.argsort(ids, kind="stable")
        ids = ids[order]
        dup = ids[1:] == ids[:-1]
        if dup.any():
            raise ValueError(f"The source cell ids hold duplicates (id {int(ids[1:][dup][0])}).")
    return source_level, ids, order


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
    pos = (
        np.arange(ends[-1] if ends.size else 0) - np.repeat(ends - lens, lens) + np.repeat(lo, lens)
    )
    return pos, lens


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
        allowed).
    source_level
        NESTED level of the source cells.
    source_ids
        NESTED ids of the source cells (same length as ``values``, any order,
        unique; the source need not be complete).
    levels, cell_ids
        The leaves (NESTED), or ``zuniq`` instead.
    stats
        Any of ``"count"``, ``"mean"``, ``"std"`` (population, ``ddof=0``),
        ``"min"``, ``"max"``.
    thresholds
        Mapping ``name -> value`` or ``name -> (op, value)`` with ``op`` in
        ``">"``, ``">="``, ``"<"``, ``"<="`` (a bare value means ``">"``).  The
        result ``name`` is the share of the counted source cells of the leaf
        that satisfy it, for example ``{"deeper_20": 20.0}`` on a depth field.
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
    searches per leaf and one pass over the covered source cells, vectorised
    with ``bincount`` and ``reduceat``; memory is a few copies of the covered
    values.
    """
    stats = _check_stats(stats)
    thresholds = _check_thresholds(thresholds)
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq=zuniq)
    values = np.asarray(values)
    if values.ndim != 1:
        raise ValueError("'values' must be one-dimensional (use field_to_leaves for extra axes).")
    source_level, ids, order = _prepare_source(source_level, source_ids, values.size)
    if levels.max() > 29:
        raise ValueError("Refinement levels must lie between 0 and 29.")
    lo, hi, total = _leaf_ranges(source_level, ids, levels, cell_ids)
    pos, lens = _gather_positions(lo, hi)
    src = pos if order is None else order[pos]
    v = values[src].astype(np.float64)
    ok = np.ones(v.size, dtype=bool)
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != values.shape:
            raise ValueError("'valid' must have the shape of 'values'.")
        ok = valid[src]
    m = ok & np.isfinite(v)
    out = _segment_stats(v, m, lens, stats, thresholds)
    if valid is not None:
        leaf = np.repeat(np.arange(lens.size), lens)
        vc = np.bincount(leaf, weights=ok.astype(np.float64), minlength=lens.size)
        out["valid_count"] = vc.astype(np.int64)
        out["valid_fraction"] = vc / total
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
    candidates: int = 8,
) -> dict[str, np.ndarray]:
    """Per-leaf statistics of a latitude/longitude raster.

    Each pixel is assigned, by its centre, to the leaf that contains it
    (:func:`leaves_containing`); pixels in no leaf are ignored.  A pixel centre
    exactly on a cell boundary goes to the cell ``healpix_geo`` assigns it.

    Parameters
    ----------
    values
        Two-dimensional array ``(ny, nx)``.
    lon, lat
        Pixel-centre longitude and latitude in degrees: either two
        one-dimensional axes (``lon`` of length ``nx``, ``lat`` of length
        ``ny``) or two arrays of the shape of ``values``.
    levels, cell_ids, zuniq
        The leaves.
    ellipsoid
        Ellipsoid of the HEALPix grid (and of the geodesics of ``fallback``).
    stats, thresholds, valid
        As in :func:`aggregate_to_leaves` (``valid`` has the shape of
        ``values``).  With ``valid``, ``valid_count`` and ``valid_fraction``
        refer to the pixels inside the leaf.
    fallback
        ``None`` (default) or ``"nearest"``.  See the caveat below.
    candidates
        Candidates per leaf in the nearest search of ``fallback``.

    Returns
    -------
    dict of numpy.ndarray
        As :func:`aggregate_to_leaves`, plus ``pixels`` (pixels assigned to the
        leaf) and, with ``fallback``, ``nearest_distance_m`` (0 for leaves
        that were filled from their own pixels).

    Notes
    -----
    Sampling caveat: only pixel *centres* are tested, so a leaf smaller than a
    pixel spacing may hold no pixel, and a leaf holds a count of pixels that
    approximates, not equals, its area share.  A leaf with no counted pixel
    gives ``count`` 0 and NaN.  With ``fallback="nearest"`` such a leaf takes
    the value of the nearest valid, finite pixel (by geodesic distance from the
    leaf centre, searched among the pixels inside any leaf or not): ``count`` is
    1, ``mean``, ``min`` and ``max`` are that value, ``std`` is 0, thresholds are
    0 or 1, and ``nearest_distance_m`` says how far the pixel is.
    """
    stats = _check_stats(stats)
    thresholds = _check_thresholds(thresholds)
    if fallback not in (None, "nearest"):
        raise ValueError("'fallback' must be None or 'nearest'.")
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq=zuniq)
    ellipsoid = _check_ellipsoid(ellipsoid)
    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError("'values' must be a two-dimensional (ny, nx) array.")
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    if lon.ndim == 1 and lat.ndim == 1:
        if (lat.size, lon.size) != values.shape:
            raise ValueError("1-D 'lat' and 'lon' must have the lengths ny and nx of 'values'.")
        lon, lat = np.meshgrid(lon, lat)
    if lon.shape != values.shape or lat.shape != values.shape:
        raise ValueError("'lon' and 'lat' must be axes of the raster or have its shape.")
    lon, lat, v = lon.ravel(), lat.ravel(), values.ravel().astype(np.float64)
    ok = np.ones(v.size, dtype=bool)
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != values.shape:
            raise ValueError("'valid' must have the shape of 'values'.")
        ok = valid.ravel()
    leaf_of = leaves_containing(lon, lat, levels, cell_ids, ellipsoid=ellipsoid)
    inside = np.flatnonzero(leaf_of >= 0)
    order = inside[np.argsort(leaf_of[inside], kind="stable")]
    lens = np.bincount(leaf_of[order], minlength=levels.size)
    vs, oks = v[order], ok[order]
    out = _segment_stats(vs, oks & np.isfinite(vs), lens, stats, thresholds)
    out["pixels"] = lens.astype(np.int64)
    if valid is not None:
        leaf = leaf_of[order]
        vc = np.bincount(leaf, weights=oks.astype(np.float64), minlength=levels.size)
        out["valid_count"] = vc.astype(np.int64)
        out["valid_fraction"] = np.divide(vc, lens, out=np.zeros(levels.size), where=lens > 0)
    if fallback == "nearest":
        good = ok & np.isfinite(v)
        need = np.flatnonzero(
            _segment_stats(vs, oks & np.isfinite(vs), lens, ("count",), {})["count"] == 0
        )
        dist = np.zeros(levels.size)
        if need.size:
            clon, clat = _centres(levels[need], cell_ids[need], ellipsoid)
            gi = np.flatnonzero(good)
            idx, d = _nearest_valid(lon[gi], lat[gi], clon, clat, ellipsoid, candidates)
            val = v[gi[idx]]
            dist[need] = d
            for name in ("mean", "min", "max"):
                if name in out:
                    out[name][need] = val
            if "std" in out:
                out["std"][need] = 0.0
            if "count" in out:
                out["count"][need] = 1
            for name, (op, value) in thresholds.items():
                out[name][need] = op(val, value).astype(np.float64)
        out["nearest_distance_m"] = dist
    return out


# ---------------------------------------------------------------------------
# field_to_leaves
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FieldOnLeaves:
    """Result of :func:`field_to_leaves`.

    Attributes
    ----------
    values
        ``(..., n_leaves)`` values on the leaves (the leading axes of the input).
    distance_m
        ``(n_leaves,)`` geodesic distance in metres from the leaf centre to the
        field cell used for ``"nearest"``; for ``"parent"`` it is 0 where the
        leaf got a value and NaN where it did not.
    source_index
        ``(n_leaves,)`` position in ``field_ids`` of the field cell the leaf
        took its value from (``"nearest"`` and, for leaves at or finer than the
        field level, ``"parent"``); ``-1`` where there is none or, for leaves
        coarser than the field, where the value is a mean over several cells.
    """

    values: np.ndarray
    distance_m: np.ndarray
    source_index: np.ndarray


def field_to_leaves(
    values,
    field_level,
    field_ids,
    levels=None,
    cell_ids=None,
    *,
    zuniq=None,
    rule: str = "parent",
    valid=None,
    ellipsoid: str = "WGS84",
    candidates: int = 8,
) -> FieldOnLeaves:
    """Read a single-level HEALPix field at each leaf of a leaf set.

    Parameters
    ----------
    values
        Array ``(..., n_cells)`` on the field cells; leading axes (for example
        time) are carried through without a Python loop over them.
    field_level, field_ids
        NESTED level and ids of the field cells (any order, unique).
    levels, cell_ids, zuniq
        The leaves.
    rule
        ``"parent"``: a leaf at or finer than the field level takes the value
        of the field cell that contains it; a leaf *coarser* than the field
        level takes the **mean of the valid field cells inside it**, per leading
        index.  A leaf whose cell is absent, invalid or NaN gets NaN (and a
        coarse leaf with no valid cell inside, NaN).
        ``"nearest"``: the nearest valid field cell to the leaf centre by
        geodesic distance on ``ellipsoid`` (leaves of any level; a coarse leaf
        is represented by its centre, not by the cells inside it).
    valid
        Boolean ``(n_cells,)`` mask of the usable field cells.  Default: for
        ``"parent"`` the finite values (per leading index); for ``"nearest"``
        the cells finite at every leading index, so one match serves all of
        them (pass ``valid`` to choose otherwise).
    ellipsoid
        Ellipsoid of the grid and of the distances.
    candidates
        ``"nearest"``: candidates per leaf proposed by a k-d tree on unit
        vectors before the exact geodesic comparison.  The result is exact when
        the true nearest cell is among them, which holds for 8 away from
        degenerate ties; raise it to be safer.  Needs SciPy.

    Returns
    -------
    FieldOnLeaves
        ``values``, ``distance_m`` (so the caller can refuse far matches, for
        example ``np.where(result.distance_m > 20e3, np.nan, result.values)``)
        and ``source_index``.
    """
    if rule not in ("parent", "nearest"):
        raise ValueError("'rule' must be 'parent' or 'nearest'.")
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq=zuniq)
    ellipsoid = _check_ellipsoid(ellipsoid)
    values = np.asarray(values)
    if values.ndim < 1:
        raise ValueError("'values' must have at least one axis (the cells).")
    field_level, ids, order = _prepare_source(field_level, field_ids, values.shape[-1])
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != (values.shape[-1],):
            raise ValueError("'valid' must be one-dimensional with one entry per field cell.")
    n = levels.size
    lead = values.shape[:-1]
    flat = values.reshape((-1, values.shape[-1])).astype(np.float64, copy=False)
    if rule == "parent":
        if order is not None:
            flat = flat[:, order]
        ok = np.isfinite(flat)
        if valid is not None:
            ok = ok & (valid if order is None else valid[order])
        lo, hi, _ = _leaf_ranges(field_level, ids, levels, cell_ids)
        pos, lens = _gather_positions(lo, hi)
        v = np.where(ok, flat, 0.0)[:, pos]
        c = ok[:, pos].astype(np.float64)
        starts = (np.cumsum(lens) - lens)[lens > 0]
        s = np.zeros((flat.shape[0], n))
        k = np.zeros((flat.shape[0], n))
        if starts.size:
            s[:, lens > 0] = np.add.reduceat(v, starts, axis=1)
            k[:, lens > 0] = np.add.reduceat(c, starts, axis=1)
        out = np.divide(s, k, out=np.full_like(s, np.nan), where=k > 0)
        fine = (levels >= field_level) & (lens == 1)
        src = np.full(n, -1, dtype=np.int64)
        src[fine] = lo[fine] if order is None else order[lo[fine]]
        got = k.any(axis=0)
        return FieldOnLeaves(
            out.reshape(lead + (n,)),
            np.where(got, 0.0, np.nan),
            src,
        )
    mask = np.isfinite(flat).all(axis=0) if valid is None else valid
    cells = np.flatnonzero(mask)
    clon, clat = nested.healpix_to_lonlat(
        np.asarray(field_ids).astype(np.uint64)[cells], field_level, ellipsoid=ellipsoid
    )
    llon, llat = _centres(levels, cell_ids, ellipsoid)
    idx, dist = _nearest_valid(
        np.asarray(clon), np.asarray(clat), llon, llat, ellipsoid, candidates
    )
    src = cells[idx]
    out = flat[:, src].reshape(lead + (n,))
    return FieldOnLeaves(out, dist, src.astype(np.int64))
