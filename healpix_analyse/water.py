"""Water on the leaves of a mixed-level HEALPix set (leaf-set building).

This module is the "leaf-set building" part of the package.  It depends only
on the public leaf-set API (:mod:`healpix_analyse.leaf_set`), on the public
:class:`MultiorderDistances` and on ``healpix_geo``, and its tests are in
``tests/test_water.py``, so that it can be moved to its own repository by
copying these two files.

:func:`multiorder_water_distances` and :func:`multiorder_filter_operator` take
``wet_fraction`` (the share of each leaf that is water) and ``water_contacts``
(the pairs of leaves joined by water, needed where a river is narrower than a
leaf).  This module derives both from water polygons or from a fine HEALPix
water mask, keeps the connected water network, and interpolates values known at
a few leaves along it:

- :func:`water_fraction_from_polygons`, :func:`water_fraction_from_mask`
- :func:`water_contacts_from_polygons`
- :func:`water_component`
- :func:`interpolate_along_water`

Cell geometry comes from ``healpix_geo`` on the ellipsoid given (``"WGS84"`` by
default); lengths are metres.  Polygons are ``shapely`` geometries in
longitude/latitude degrees (the coordinates of the data, not a projection) and
must not cross the antimeridian.  ``shapely`` is an optional dependency, needed
by the two polygon functions only: ``pip install "healpix-analyse[water]"``.
"""

from __future__ import annotations

import numpy as np
from healpix_geo import nested
from healpix_geo import zuniq as zuniq_codes

from healpix_analyse.leaf_set import (
    leaf_area,
    leaves_containing,
    validate_leaves,
)
from healpix_analyse.multiorder_filter import MultiorderDistances, leaf_adjacency

__all__ = [
    "water_fraction_from_polygons",
    "water_fraction_from_mask",
    "water_contacts_from_polygons",
    "water_component",
    "interpolate_along_water",
]

_MAX_SAMPLES = 2_000_000  # sub-cell centres per chunk of leaves


def _shapely():
    try:
        import shapely
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "shapely is needed to work with water polygons; install it with "
            "pip install 'healpix-analyse[water]' (or conda install shapely)."
        ) from exc
    return shapely


def _water_geometry(polygons):
    """One prepared geometry: the union of the water polygons."""
    shapely = _shapely()
    if isinstance(polygons, shapely.geometry.base.BaseGeometry):
        geometry = polygons
    else:
        parts = list(polygons)
        if not parts or not all(isinstance(p, shapely.geometry.base.BaseGeometry) for p in parts):
            raise TypeError(
                "'polygons' must be a shapely geometry or a non-empty iterable of them."
            )
        geometry = shapely.union_all(parts)
    if geometry.is_empty:
        raise ValueError("'polygons' is empty.")
    if not geometry.is_valid:
        geometry = shapely.make_valid(geometry)
    shapely.prepare(geometry)
    return geometry


def _wrap_lon(lon):
    return (np.asarray(lon) + 180.0) % 360.0 - 180.0


def _ellipsoid_name(ellipsoid) -> str:
    if not isinstance(ellipsoid, str):
        raise TypeError("'ellipsoid' must be a string (for example 'WGS84' or 'sphere').")
    return ellipsoid


def _resolve_leaves(levels, cell_ids, zuniq):
    """Validated ``(levels, cell_ids)`` (``int64``) from either form of a leaf set."""
    if zuniq is not None:
        if levels is not None or cell_ids is not None:
            raise ValueError(
                "Give the leaves either as 'levels' and 'cell_ids' or as 'zuniq', not both."
            )
        validate_leaves(zuniq=zuniq)
        ids, depth = zuniq_codes.to_nested(np.asarray(zuniq).astype(np.uint64))
        return np.asarray(depth).astype(np.int64), np.asarray(ids).astype(np.int64)
    if levels is None or cell_ids is None:
        raise ValueError("Give the leaves as 'levels' and 'cell_ids', or as 'zuniq'; got neither.")
    validate_leaves(levels, cell_ids)
    return np.asarray(levels).astype(np.int64), np.asarray(cell_ids).astype(np.int64)


def _positions_pair(pair, n):
    try:
        first, second = pair
    except (TypeError, ValueError):
        raise ValueError("'water_contacts' must be a pair (first, second) of arrays.") from None
    first, second = np.asarray(first), np.asarray(second)
    if first.ndim != 1 or first.shape != second.shape:
        raise ValueError("'water_contacts' must be two one-dimensional arrays of the same length.")
    if first.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    if not (np.issubdtype(first.dtype, np.integer) and np.issubdtype(second.dtype, np.integer)):
        raise ValueError("'water_contacts' must hold integer positions.")
    first, second = first.astype(np.int64), second.astype(np.int64)
    if min(first.min(), second.min()) < 0 or max(first.max(), second.max()) >= n:
        raise ValueError(
            "'water_contacts' positions must lie in [0, n) with n the number of leaves."
        )
    return first, second


# ---------------------------------------------------------------------------
# Water fraction
# ---------------------------------------------------------------------------


def water_fraction_from_polygons(
    levels: np.ndarray | None = None,
    cell_ids: np.ndarray | None = None,
    polygons=None,
    *,
    zuniq: np.ndarray | None = None,
    refine: int = 4,
    ellipsoid: str = "WGS84",
) -> np.ndarray:
    """Share of each leaf that lies inside water polygons.

    The share is estimated by sampling.  Each leaf is cut into ``4**refine``
    sub-cells of level ``level + refine``; HEALPix cells of one level have
    equal area on the ellipsoid, so the fraction of sub-cell centres that fall
    inside the polygons is an unbiased estimate of the share of the *area* of
    the leaf (on ``ellipsoid``, not in the plane of longitude and latitude).
    The error is the share of the sub-cells that a polygon boundary cuts:
    about ``2**-refine`` of a leaf for each stretch of boundary that crosses it
    (the default 4 gives steps of 1/256 and an error of a few percent on a
    leaf cut across; ``refine=6`` gives under one percent).  A leaf wholly
    inside or wholly outside, with a boundary further than a sub-cell away, is
    exact.  A river much narrower than a sub-cell can be missed: its share
    counts as 0 (the leaf may still be joined to its neighbours by
    :func:`water_contacts_from_polygons`).

    Parameters
    ----------
    levels, cell_ids
        NESTED refinement level and cell id of each leaf.
    polygons
        A ``shapely`` geometry or an iterable of them, in longitude and
        latitude degrees; overlapping polygons are merged (no double count).
    zuniq
        The leaves as ZUNIQ codes, instead of ``levels`` and ``cell_ids``.
    refine
        Sub-cell depth, ``level + refine <= 29``; the cost is ``4**refine``
        point tests per leaf.
    ellipsoid
        Ellipsoid of the HEALPix grid.

    Returns
    -------
    numpy.ndarray
        ``float64`` array in ``[0, 1]`` in the order of the input.  The
        ``wet_fraction`` of the water functions must lie in ``(0, 1]``: pass
        the leaves with ``0`` as ``blocked`` and ``fraction[fraction > 0]`` for
        the others.
    """
    shapely = _shapely()
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq)
    ellipsoid = _ellipsoid_name(ellipsoid)
    if isinstance(refine, bool) or not isinstance(refine, (int, np.integer)) or refine < 0:
        raise ValueError("'refine' must be a non-negative integer.")
    if levels.max() + refine > 29:
        raise ValueError(f"level + refine must not exceed 29; got {int(levels.max()) + refine}.")
    water = _water_geometry(polygons)
    out = np.empty(levels.size)
    sub = 4**refine
    step = max(1, _MAX_SAMPLES // sub)
    offsets = np.arange(sub, dtype=np.int64)
    for level in np.unique(levels):
        member = np.flatnonzero(levels == level)
        for start in range(0, member.size, step):
            part = member[start : start + step]
            children = (cell_ids[part, None] << (2 * refine)) + offsets
            lon, lat = nested.healpix_to_lonlat(
                children.ravel().astype(np.uint64), int(level) + refine, ellipsoid=ellipsoid
            )
            inside = shapely.contains_xy(water, _wrap_lon(lon), np.asarray(lat))
            out[part] = inside.reshape(part.size, sub).mean(axis=1)
    return out


def water_fraction_from_mask(
    levels: np.ndarray,
    cell_ids: np.ndarray,
    fine_ids: np.ndarray,
    fine_level: int,
    fine_is_water: np.ndarray,
) -> np.ndarray:
    """Share of each leaf made of water cells of a fine HEALPix mask.

    Parameters
    ----------
    levels, cell_ids
        NESTED refinement level and cell id of each leaf; every level must be
        at most ``fine_level``.
    fine_ids
        NESTED ids at ``fine_level`` of the cells of the mask.
    fine_level
        Refinement level of ``fine_ids``.
    fine_is_water
        Boolean array of the same length: ``True`` for a water cell.  A cell
        that is not listed counts as dry.

    Returns
    -------
    numpy.ndarray
        ``float64`` in ``[0, 1]``: the number of water cells inside the leaf
        over ``4**(fine_level - level)``.  Equal-area cells make this the
        share of the area, exactly.  See :func:`water_fraction_from_polygons`
        for how to use the result as ``wet_fraction``.
    """
    levels, cell_ids = _resolve_leaves(levels, cell_ids, None)
    fine_ids = np.asarray(fine_ids)
    wet = np.asarray(fine_is_water)
    if fine_ids.ndim != 1 or wet.shape != fine_ids.shape:
        raise ValueError("'fine_ids' and 'fine_is_water' must be one-dimensional, same length.")
    if wet.dtype != bool:
        raise ValueError("'fine_is_water' must be a boolean array.")
    if not np.issubdtype(fine_ids.dtype, np.integer):
        raise ValueError("'fine_ids' must hold integers.")
    if not 0 <= int(fine_level) <= 29:
        raise ValueError("'fine_level' must lie between 0 and 29.")
    if levels.max() > fine_level:
        raise ValueError(f"leaf levels must not exceed fine_level={int(fine_level)}.")
    water = np.unique(fine_ids[wet].astype(np.int64))
    depth = (int(fine_level) - levels).astype(np.int64)
    low = cell_ids << (2 * depth)
    high = (cell_ids + 1) << (2 * depth)
    count = np.searchsorted(water, high) - np.searchsorted(water, low)
    return count / 4.0**depth


# ---------------------------------------------------------------------------
# Contacts
# ---------------------------------------------------------------------------


def _shared_sides(levels, cell_ids, first, second, ellipsoid, points):
    """Polyline of the side the finer leaf of each edge pair shares with the other.

    Returns ``(pair, coords)``: the index of the pair for each polyline and
    ``coords`` of shape ``(m, points + 1, 2)`` (lon, lat), from one corner of
    the side to the other.  A pair has several polylines only in degenerate
    base-cell geometries.
    """
    fine_is_first = levels[first] >= levels[second]
    fine = np.where(fine_is_first, first, second)
    coarse = np.where(fine_is_first, second, first)
    pair_list: list[np.ndarray] = []
    coord_list: list[np.ndarray] = []
    for level in np.unique(levels[fine]):
        level = int(level)
        sel = np.flatnonzero(levels[fine] == level)
        f_ids = cell_ids[fine[sel]]
        c_ids = cell_ids[coarse[sel]]
        c_level = levels[coarse[sel]]
        # The side of the finer leaf that faces the other leaf: the side whose
        # two corners are both corners of the other leaf, taken at the level of
        # the finer one (the other leaf cut into the cells of that level).
        cut = level - c_level  # 0 or 1 (2:1 balance)
        width = 4**cut
        own = f_ids.astype(np.uint64)
        corners = np.asarray(nested.vertex_indices(own, level))  # (n, 4)
        shared = np.zeros((sel.size, 4), dtype=bool)
        for part in range(4):
            member = np.flatnonzero(part < width)
            if member.size == 0:
                continue
            piece = (c_ids[member] * width[member] + part).astype(np.uint64)
            other = np.asarray(nested.vertex_indices(piece, level))
            shared[member] |= (corners[member][:, :, None] == other[:, None, :]).any(axis=2)
        wanted = shared & np.roll(shared, -1, axis=1)  # side j joins corners j and j+1
        rows, sides = np.nonzero(wanted)
        if rows.size == 0:
            continue
        v_lon, v_lat = nested.vertices(
            f_ids.astype(np.uint64), level, ellipsoid=ellipsoid, step=points
        )
        v = np.stack([_wrap_lon(v_lon), np.asarray(v_lat)], axis=-1)  # (n, 4*points, 2)
        index = (sides[:, None] * points + np.arange(points + 1)) % (4 * points)
        coord_list.append(v[rows[:, None], index])
        pair_list.append(sel[rows])
    if not pair_list:
        return np.empty(0, np.int64), np.empty((0, points + 1, 2))
    return np.concatenate(pair_list), np.concatenate(coord_list)


def water_contacts_from_polygons(
    levels: np.ndarray | None = None,
    cell_ids: np.ndarray | None = None,
    polygons=None,
    *,
    zuniq: np.ndarray | None = None,
    wet_fraction: np.ndarray | None = None,
    edge_points: int = 8,
    end_margin: float = 1e-3,
    ellipsoid: str = "WGS84",
) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of leaves that water joins, for ``water_contacts=``.

    Two leaves are joined when they share an *edge* (not only a corner, see
    :func:`leaf_adjacency`) and the water polygons meet the shared stretch of
    that edge.  The shared stretch is the side of the finer leaf of the pair
    that faces the other one (the whole edge when the levels are equal),
    drawn as a polyline through ``edge_points`` segments on the HEALPix
    boundary, and shortened at both ends by ``end_margin`` of its length.
    Hence:

    - a river narrower than a leaf joins the leaves it enters and leaves, since
      it crosses their common edges;
    - a sea that covers the edge joins the two leaves;
    - two leaves that touch on land are not joined, even if there is water in
      both: the edge must meet water;
    - water that reaches a corner of a leaf only (two water bodies touching at
      a vertex on land) joins nothing, because the shortening removes the
      vertex from the edge.  A stream that runs exactly through a vertex does
      not join the leaves either.

    "Meets" is ``shapely`` ``intersects``: a polygon boundary lying on the edge
    counts.  Pass ``wet_fraction`` (as from
    :func:`water_fraction_from_polygons`) to drop the pairs in which a leaf has
    no water at all (a polygon that touches the edge without entering one of
    the leaves).  The straight pieces of the polyline follow the boundary to
    about ``1/edge_points**2`` of a leaf; the test is exact for those pieces.

    Parameters
    ----------
    levels, cell_ids, zuniq
        The leaves (a valid, 2:1 balanced set; see :func:`validate_leaves`).
    polygons
        A ``shapely`` geometry or an iterable of them in longitude and
        latitude degrees, merged into one.
    wet_fraction
        Optional share of water per leaf; pairs with a leaf at ``0`` are
        dropped.
    edge_points
        Number of polyline segments per side (at least 1).
    end_margin
        Fraction of the shared edge removed at each end, in ``[0, 0.5)``.
    ellipsoid
        Ellipsoid of the HEALPix grid.

    Returns
    -------
    first, second
        Positions in the input with ``first < second``, sorted, each pair
        once: the form that :func:`multiorder_water_distances` takes as
        ``water_contacts``.  Give ``water_contacts`` also when no pair is
        found (two empty arrays), which isolates every leaf.
    """
    shapely = _shapely()
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq)
    ellipsoid = _ellipsoid_name(ellipsoid)
    if isinstance(edge_points, bool) or not isinstance(edge_points, (int, np.integer)):
        raise ValueError("'edge_points' must be a positive integer.")
    if edge_points < 1:
        raise ValueError("'edge_points' must be a positive integer.")
    if not 0.0 <= end_margin < 0.5:
        raise ValueError("'end_margin' must lie in [0, 0.5).")
    water = _water_geometry(polygons)
    first, second, edge = leaf_adjacency(levels, cell_ids)
    first, second = first[edge], second[edge]
    if wet_fraction is not None:
        wet = np.asarray(wet_fraction, dtype=np.float64)
        if wet.shape != levels.shape or not np.all((wet >= 0) & (wet <= 1)):
            raise ValueError(
                "'wet_fraction' must be an array over the leaves with values in [0, 1]."
            )
        keep = (wet[first] > 0) & (wet[second] > 0)
        first, second = first[keep], second[keep]
    joined = np.zeros(first.size, dtype=bool)
    if first.size:
        points = int(edge_points)
        pair, coords = _shared_sides(levels, cell_ids, first, second, ellipsoid, points)
        if end_margin > 0 and coords.shape[0]:
            a = coords[:, 0] + (coords[:, 1] - coords[:, 0]) * (end_margin * points)
            b = coords[:, -1] + (coords[:, -2] - coords[:, -1]) * (end_margin * points)
            coords = np.concatenate([a[:, None], coords[:, 1:-1], b[:, None]], axis=1)
        lines = shapely.linestrings(coords)
        np.logical_or.at(joined, pair, shapely.intersects(water, lines))
    return first[joined].astype(np.int64), second[joined].astype(np.int64)


# ---------------------------------------------------------------------------
# Connected water
# ---------------------------------------------------------------------------


def water_component(
    levels: np.ndarray,
    cell_ids: np.ndarray,
    wet_fraction: np.ndarray,
    water_contacts: tuple[np.ndarray, np.ndarray],
    *,
    containing: tuple[float, float] | None = None,
    ellipsoid: str = "WGS84",
) -> np.ndarray:
    """Keep the connected water network that holds a point, or the largest.

    The nodes are the leaves with ``wet_fraction > 0``; the links are the
    pairs of ``water_contacts`` between two such leaves.  Isolated lakes,
    ponds and the water of other basins fall outside the selected component.

    Parameters
    ----------
    levels, cell_ids
        NESTED leaves.
    wet_fraction
        Share of water per leaf in ``[0, 1]`` (``0``: dry).
    water_contacts
        ``(first, second)`` positions, as from
        :func:`water_contacts_from_polygons`.
    containing
        ``(lon, lat)`` in degrees: keep the component of the leaf that holds
        this point.  ``None`` (default) keeps the component of the largest
        wet area (``wet_fraction`` times the area of the leaf; the first one
        on a tie).
    ellipsoid
        Ellipsoid of the HEALPix grid (point location, area).

    Returns
    -------
    numpy.ndarray
        Boolean array over the leaves: ``True`` inside the component.  Use
        ``~mask`` (and the dry leaves) as ``blocked``.

    Raises
    ------
    ValueError
        When the point lies in no leaf or in a dry leaf.
    ImportError
        Without SciPy (``pip install scipy``).
    """
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("water_component needs SciPy (pip install scipy).") from exc
    levels, cell_ids = _resolve_leaves(levels, cell_ids, None)
    ellipsoid = _ellipsoid_name(ellipsoid)
    n = levels.size
    wet = np.asarray(wet_fraction, dtype=np.float64)
    if wet.shape != (n,) or not np.all((wet >= 0) & (wet <= 1)):
        raise ValueError("'wet_fraction' must be an array over the leaves with values in [0, 1].")
    first, second = _positions_pair(water_contacts, n)
    is_wet = wet > 0
    keep = is_wet[first] & is_wet[second]
    graph = coo_matrix(
        (np.ones(int(keep.sum())), (first[keep], second[keep])), shape=(n, n)
    ).tocsr()
    count, label = connected_components(graph, directed=False)
    if containing is None:
        if not is_wet.any():
            raise ValueError("no leaf holds water.")
        area = np.bincount(
            label[is_wet],
            weights=(wet * leaf_area(levels, ellipsoid=ellipsoid))[is_wet],
            minlength=count,
        )
        chosen = int(np.argmax(area))
    else:
        lon, lat = containing
        at = int(
            leaves_containing(
                np.float64(lon), np.float64(lat), levels, cell_ids, ellipsoid=ellipsoid
            )
        )
        if at < 0:
            raise ValueError(f"the point {containing} lies in no leaf.")
        if not is_wet[at]:
            raise ValueError(f"the leaf that holds the point {containing} (position {at}) is dry.")
        chosen = int(label[at])
    return is_wet & (label == chosen)


# ---------------------------------------------------------------------------
# Interpolation along water
# ---------------------------------------------------------------------------


def interpolate_along_water(
    distances: MultiorderDistances,
    known_leaves: np.ndarray,
    known_values: np.ndarray,
    *,
    rtol: float = 1e-6,
) -> np.ndarray:
    """Spread values known at a few leaves along the water network.

    For a leaf ``x`` and two known leaves ``i`` and ``j`` that bracket it, i.e.
    ``d(x, i) + d(x, j) <= (1 + rtol) * d(i, j)`` (``x`` lies on a shortest
    path between them, with ``d`` the distance through water), the value is
    linear in that distance::

        (v_i * d(x, j) + v_j * d(x, i)) / (d(x, i) + d(x, j))

    Among the bracketing pairs the one with the smallest ``d(x, i) + d(x, j)``
    (the nearest known leaves on both sides) is used.  A leaf that no pair
    brackets (beyond the last known leaf of a river, or on a side branch) takes
    the value of its nearest known leaf.  A leaf with no known leaf within
    ``distances.max_distance_m`` is ``nan``.

    Complex values (tidal constants) are interpolated as amplitude, linearly,
    and phase, linearly along the shorter arc between the two phases (the
    phase change between neighbouring known leaves is taken to be less than
    half a turn: add known leaves otherwise).

    Parameters
    ----------
    distances
        From :func:`multiorder_water_distances`, with ``max_distance_m`` at
        least the distance between each known leaf and the next ones along the
        network (and to the leaves to fill).  The distances are those of the
        object: through water, ``blocked`` leaves excluded.
    known_leaves
        Positions of the leaves with a known value (unique, not blocked).
    known_values
        Real or complex values, same length.
    rtol
        Relative tolerance of the bracketing test (sums of path lengths made in
        different orders).

    Returns
    -------
    numpy.ndarray
        Array over all leaves (``float64``, or ``complex128`` for complex
        values), equal to the known value at a known leaf.  The cost is
        ``O(K**2 * n)`` for ``K`` known leaves and ``n`` leaves, with a
        ``K * n`` table of distances.
    """
    n = distances.n_leaves
    known = np.asarray(known_leaves)
    values = np.asarray(known_values)
    if known.ndim != 1 or known.size == 0 or not np.issubdtype(known.dtype, np.integer):
        raise ValueError("'known_leaves' must be a non-empty one-dimensional integer array.")
    if values.shape != known.shape:
        raise ValueError("'known_values' must have the shape of 'known_leaves'.")
    if known.min() < 0 or known.max() >= n:
        raise ValueError(f"'known_leaves' must lie in [0, {n}).")
    if np.unique(known).size != known.size:
        raise ValueError("'known_leaves' must be unique.")
    blocked = np.asarray(distances.blocked)[known]
    if blocked.any():
        raise ValueError(f"known leaf {int(known[blocked][0])} is blocked.")
    complex_values = np.iscomplexobj(values)
    values = values.astype(np.complex128 if complex_values else np.float64)
    count = known.size
    table = np.full((count, n), np.inf)
    for k, leaf in enumerate(known.tolist()):
        source, distance = distances.distances_from(leaf)
        table[k, source] = distance
    nearest = table.argmin(axis=0)
    reach = np.isfinite(table[nearest, np.arange(n)])
    # Weight of the first known leaf of the best bracketing pair.
    best = np.full(n, np.inf)
    weight = np.full(n, np.nan)
    pick_i = np.zeros(n, dtype=np.int64)
    pick_j = np.zeros(n, dtype=np.int64)
    for i in range(count):
        for j in range(i + 1, count):
            span = table[i, known[j]]
            if not np.isfinite(span):
                continue
            di, dj = table[i], table[j]
            total = di + dj
            ok = np.isfinite(total) & (total <= (1.0 + rtol) * span) & (total < best)
            if not ok.any():
                continue
            best[ok] = total[ok]
            weight[ok] = np.where(total[ok] > 0, dj[ok] / total[ok], 0.5)
            pick_i[ok], pick_j[ok] = i, j
    bracketed = np.isfinite(best)
    vi, vj = values[pick_i], values[pick_j]
    if complex_values:
        amplitude = weight * np.abs(vi) + (1 - weight) * np.abs(vj)
        turn = np.angle(vj / np.where(vi == 0, 1, vi))
        turn = np.where((vi == 0) | (vj == 0), 0.0, turn)
        phase = np.angle(vi) + (1 - weight) * turn
        between = amplitude * np.exp(1j * phase)
        out = np.full(n, np.nan + 0j)
    else:
        between = weight * vi + (1 - weight) * vj
        out = np.full(n, np.nan)
    out = np.where(reach, values[nearest], out)
    out = np.where(bracketed, between, out)
    out[known] = values  # exact at the known leaves
    return out
