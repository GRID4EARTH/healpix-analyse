"""Obstacles on the leaves of a mixed-level HEALPix set (leaf-set building).

This module is the "leaf-set building" part of the package.  It depends only
on the public leaf-set API (:mod:`healpix_analyse.leaf_set`,
:func:`leaf_adjacency`), the ellipsoid-name helper of the package and
``healpix_geo``, and its tests are in ``tests/test_obstacles.py``, so that it can
be moved to its own repository by copying these two files.

"Obstacle" is the place that cannot be crossed (land for a marine animal,
water for a land animal, a mountain range for a vehicle); the "open" area is
the rest.  :func:`multiorder_obstacle_distances` and
:func:`multiorder_filter_operator` take ``open_fraction`` (the share of each
leaf that is open) and ``passages`` (the pairs of leaves joined through the
open area, needed where an open strip, such as a river, is narrower than a
leaf).  This module derives both from polygons of the open area or of the
obstacles, or from a fine HEALPix mask, keeps the leaves reachable from a
point, and interpolates values known at a few leaves around the obstacles:

- :func:`open_fraction_from_polygons`, :func:`open_fraction_from_cells`
- :func:`passages_from_polygons`, :func:`renumber_passages`
- :func:`reachable_leaves`
- :func:`interpolate_around_obstacles`

Cell geometry comes from ``healpix_geo`` on the ellipsoid given (``"WGS84"`` by
default); lengths are metres.  Polygons are ``shapely`` geometries in
longitude and latitude degrees (the coordinates of the data, not a projection),
with longitudes in ``[-180, 180]``; a polygon that crosses the antimeridian is
given as two polygons, one on each side.  The edges of a polygon are straight
lines in longitude and latitude: densify a long edge (``shapely.segmentize``)
so that it follows the parallel or the geodesic that it stands for.  The
polygon functions are not reliable for leaves that touch a pole.  ``shapely``
is an optional dependency, needed by the polygon functions only:
``pip install "healpix-analyse[obstacles]"``.
"""

from __future__ import annotations

import heapq
import warnings

import numpy as np
from healpix_geo import nested
from healpix_geo import zuniq as zuniq_codes

from healpix_analyse._ellipsoid import canonicalize_ellipsoid
from healpix_analyse.leaf_set import (
    _geodesic_m,
    leaf_area,
    leaves_containing,
    validate_leaves,
)
from healpix_analyse.multiorder_filter import leaf_adjacency

__all__ = [
    "open_fraction_from_polygons",
    "open_fraction_from_cells",
    "passages_from_polygons",
    "renumber_passages",
    "reachable_leaves",
    "interpolate_around_obstacles",
]

_MAX_SAMPLES = 2_000_000  # sub-cell centres per chunk of leaves
_AREA_TOLERANCE = 1e-9  # share of a leaf below which an overlap is a rounding sliver


# ---------------------------------------------------------------------------
# Common helpers
# ---------------------------------------------------------------------------


def _shapely():
    try:
        import shapely
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "shapely is needed to work with open-area polygons; install it with "
            "pip install 'healpix-analyse[obstacles]' (or conda install shapely)."
        ) from exc
    return shapely


def _components(n, first, second):
    """Connected-component label of each of ``n`` nodes of an undirected graph.

    Returns ``(count, label)`` with labels ``0 .. count - 1`` in the order of
    the smallest node of each component.  Each round hooks the larger root of
    every edge onto the smaller one, then compresses the paths fully; it stops
    when no edge joins two roots (a few rounds).
    """
    label = np.arange(n, dtype=np.int64)
    a = np.asarray(first, dtype=np.int64)
    b = np.asarray(second, dtype=np.int64)
    while a.size:
        ra, rb = label[a], label[b]
        differ = ra != rb
        if not differ.any():
            break
        a, b, ra, rb = a[differ], b[differ], ra[differ], rb[differ]
        np.minimum.at(label, np.maximum(ra, rb), np.minimum(ra, rb))
        while True:
            jumped = label[label]
            if np.array_equal(jumped, label):
                break
            label = jumped
    if not n:
        return 0, label
    _, label = np.unique(label, return_inverse=True)
    return int(label.max()) + 1, label.reshape(-1)


def _nearest_source(n, first, second, length, sources):
    """For each node, the nearest of ``sources`` along the graph (``-1``: none).

    Multi-source Dijkstra on the undirected graph with edge lengths ``length``;
    ties go to the source reached first.
    """
    tail = np.concatenate([first, second])
    order = np.argsort(tail, kind="stable")
    tail = tail[order]
    head = np.concatenate([second, first])[order].tolist()
    weight = np.concatenate([length, length])[order].tolist()
    start = np.searchsorted(tail, np.arange(n + 1)).tolist()
    dist = [np.inf] * n
    owner = [-1] * n
    heap = []
    for src in np.asarray(sources, dtype=np.int64).tolist():
        if owner[src] < 0:
            dist[src], owner[src] = 0.0, src
            heap.append((0.0, src))
    heapq.heapify(heap)
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for e in range(start[u], start[u + 1]):
            v, nd = head[e], d + weight[e]
            if nd < dist[v]:
                dist[v], owner[v] = nd, owner[u]
                heapq.heappush(heap, (nd, v))
    return np.asarray(owner, dtype=np.int64)


def _polygon_union(polygons, name):
    """The valid union of ``polygons`` (a shapely geometry or an iterable of them)."""
    shapely = _shapely()
    base = shapely.geometry.base.BaseGeometry
    if isinstance(polygons, base):
        geometry = polygons
    else:
        parts = list(polygons)
        if not parts or not all(isinstance(p, base) for p in parts):
            raise TypeError(f"'{name}' must be a shapely geometry or a non-empty iterable of them.")
        geometry = shapely.union_all(parts)
    if geometry.is_empty:
        raise ValueError(f"'{name}' is empty.")
    x0, y0, x1, y1 = geometry.bounds
    if x0 < -180.0 or x1 > 180.0 or y0 < -90.0 or y1 > 90.0:
        raise ValueError(
            f"'{name}' must lie within longitude [-180, 180] and latitude [-90, 90] "
            f"degrees; got bounds ({x0}, {y0}, {x1}, {y1}).  Shift longitudes given in "
            "[0, 360) and split a polygon that crosses the antimeridian in two."
        )
    if not geometry.is_valid:
        geometry = shapely.make_valid(geometry)
    return geometry


def _open_geometry(open_polygons, obstacle_polygons):
    """The open area as one geometry, with its copies shifted by +-360 degrees.

    Exactly one of ``open_polygons`` (the open area) and ``obstacle_polygons``
    (its complement on ``[-180, 180] x [-90, 90]``) is given.  The copies make
    a leaf that straddles the antimeridian (drawn with longitudes beyond
    +-180) meet the open area on the other side.  Prepared.
    """
    shapely = _shapely()
    if (open_polygons is None) == (obstacle_polygons is None):
        raise ValueError(
            "Give exactly one of 'open_polygons' and 'obstacle_polygons' "
            "(shapely geometries in longitude and latitude degrees)."
        )
    if open_polygons is not None:
        geometry = _polygon_union(open_polygons, "open_polygons")
    else:
        obstacles = _polygon_union(obstacle_polygons, "obstacle_polygons")
        geometry = shapely.box(-180.0, -90.0, 180.0, 90.0).difference(obstacles)
        if geometry.is_empty:
            raise ValueError("'obstacle_polygons' cover the whole sphere: nothing is open.")
    shifted = [shapely.transform(geometry, lambda a, d=d: a + [d, 0.0]) for d in (360.0, -360.0)]
    extended = shapely.union_all([geometry, *shifted])
    shapely.prepare(extended)
    return extended


def _wrap_lon(lon):
    return (np.asarray(lon) + 180.0) % 360.0 - 180.0


def _ellipsoid_name(ellipsoid) -> str:
    if not isinstance(ellipsoid, str):
        raise TypeError("'ellipsoid' must be a string (for example 'WGS84' or 'sphere').")
    return canonicalize_ellipsoid(ellipsoid)


def _basic_leaves(levels, cell_ids):
    """Shape, dtype, range and overlap checks (no 2:1 balance); ``int64`` arrays."""
    levels, cell_ids = np.asarray(levels), np.asarray(cell_ids)
    if levels.ndim != 1 or cell_ids.shape != levels.shape:
        raise ValueError(
            "'levels' and 'cell_ids' must be one-dimensional arrays of the same length."
        )
    if levels.size == 0:
        raise ValueError("The cell set is empty.")
    if not (np.issubdtype(levels.dtype, np.integer) and np.issubdtype(cell_ids.dtype, np.integer)):
        raise ValueError("'levels' and 'cell_ids' must be integer arrays.")
    if levels.min() < 0 or levels.max() > 29:
        raise ValueError("Refinement levels must lie between 0 and 29.")
    levels, cell_ids = levels.astype(np.int64), cell_ids.astype(np.int64)
    if cell_ids.min() < 0 or np.any(cell_ids >= 12 * 4**levels):
        raise ValueError("A cell id is out of range for its level.")
    key = 4 * 4**levels + cell_ids
    if np.unique(key).size != key.size:
        raise ValueError("The cell set has duplicates.")
    present = np.sort(key)
    for level in np.unique(levels):
        mine = cell_ids[levels == level]
        for up in range(1, int(level) + 1):
            ancestor = 4 * 4 ** (int(level) - up) + (mine >> (2 * up))
            if np.isin(ancestor, present).any():
                raise ValueError("The cell set overlaps: a leaf lies inside another leaf.")
    return levels, cell_ids


def _resolve_leaves(levels, cell_ids, zuniq, *, balanced: bool):
    """``(levels, cell_ids)`` as ``int64`` from either form of a leaf set.

    ``balanced=True`` runs :func:`validate_leaves` (duplicates, overlap, 2:1
    balance); ``False`` checks duplicates and overlap only, which is what the
    open area fractions need (they are computed before the set is balanced).
    """
    if zuniq is not None:
        if levels is not None or cell_ids is not None:
            raise ValueError(
                "Give the leaves either as 'levels' and 'cell_ids' or as 'zuniq', not both."
            )
        code = np.asarray(zuniq)
        if code.ndim != 1 or not np.issubdtype(code.dtype, np.unsignedinteger):
            raise ValueError("'zuniq' must be a one-dimensional unsigned integer array.")
        ids, depth = zuniq_codes.to_nested(code.astype(np.uint64))
        levels, cell_ids = np.asarray(depth).astype(np.int64), np.asarray(ids).astype(np.int64)
    elif levels is None or cell_ids is None:
        raise ValueError("Give the leaves as 'levels' and 'cell_ids', or as 'zuniq'; got neither.")
    if balanced:
        validate_leaves(levels, cell_ids)
        return np.asarray(levels).astype(np.int64), np.asarray(cell_ids).astype(np.int64)
    return _basic_leaves(levels, cell_ids)


def _positions_pair(pair, n):
    try:
        first, second = pair
    except (TypeError, ValueError):
        raise ValueError("'passages' must be a pair (first, second) of arrays.") from None
    first, second = np.asarray(first), np.asarray(second)
    if first.ndim != 1 or first.shape != second.shape:
        raise ValueError("'passages' must be two one-dimensional arrays of the same length.")
    if first.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    if not (np.issubdtype(first.dtype, np.integer) and np.issubdtype(second.dtype, np.integer)):
        raise ValueError("'passages' must hold integer positions.")
    first, second = first.astype(np.int64), second.astype(np.int64)
    if min(first.min(), second.min()) < 0 or max(first.max(), second.max()) >= n:
        raise ValueError("'passages' positions must lie in [0, n) with n the number of leaves.")
    return first, second


def _centres(levels, cell_ids, ellipsoid):
    lon = np.empty(levels.size)
    lat = np.empty(levels.size)
    for level in np.unique(levels):
        m = levels == level
        x, y = nested.healpix_to_lonlat(
            cell_ids[m].astype(np.uint64), int(level), ellipsoid=ellipsoid
        )
        lon[m], lat[m] = np.asarray(x), np.asarray(y)
    return lon, lat


def _continuous(lon, reference):
    """``lon`` shifted by multiples of 360 to lie within 180 of ``reference``."""
    return reference + _wrap_lon(lon - reference)


def _leaf_polygons(levels, cell_ids, ellipsoid, points):
    """Leaf outlines as shapely polygons, longitudes continuous along each ring."""
    shapely = _shapely()
    ring = np.empty((levels.size, 4 * points + 1, 2))
    for level in np.unique(levels):
        m = np.flatnonzero(levels == level)
        lon, lat = nested.vertices(
            cell_ids[m].astype(np.uint64), int(level), ellipsoid=ellipsoid, step=points
        )
        lon = _continuous(np.asarray(lon), np.asarray(lon)[:, :1])
        ring[m, :-1, 0], ring[m, :-1, 1] = lon, np.asarray(lat)
    ring[:, -1] = ring[:, 0]
    return shapely.polygons(ring)


def _sampled_fraction(open_area, levels, cell_ids, refine, ellipsoid):
    shapely = _shapely()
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
            inside = shapely.contains_xy(open_area, _wrap_lon(lon), np.asarray(lat))
            out[part] = inside.reshape(part.size, sub).mean(axis=1)
    return out


def _meets_open(open_area, levels, cell_ids, sampled, ellipsoid):
    """Leaves whose outline overlaps the open area with a positive area.

    A leaf with a sampled share above 0 does; the others are tested with the
    outline (``edge`` pieces of the HEALPix boundary, straight in longitude and
    latitude), so that a river narrower than a sub-cell is found.
    """
    shapely = _shapely()
    meets = sampled > 0
    todo = np.flatnonzero(~meets)
    if todo.size:
        outline = _leaf_polygons(levels[todo], cell_ids[todo], ellipsoid, 4)
        outline = shapely.make_valid(outline)
        touch = shapely.intersects(open_area, outline)
        if touch.any():
            overlap = shapely.area(shapely.intersection(outline[touch], open_area))
            big = overlap > _AREA_TOLERANCE * shapely.area(outline[touch])
            meets[todo[np.flatnonzero(touch)[big]]] = True
    return meets


# ---------------------------------------------------------------------------
# Open fraction
# ---------------------------------------------------------------------------


def open_fraction_from_polygons(
    levels: np.ndarray | None = None,
    cell_ids: np.ndarray | None = None,
    *,
    open_polygons=None,
    obstacle_polygons=None,
    zuniq: np.ndarray | None = None,
    refine: int = 4,
    ellipsoid: str = "WGS84",
) -> np.ndarray:
    """Share of each leaf that lies inside open-area polygons.

    Each leaf is cut into ``4**refine`` sub-cells of level ``level + refine``.
    HEALPix cells of one level have equal area on the ellipsoid, so the share
    of sub-cell centres inside the polygons is the share of the *area* of the
    leaf on ``ellipsoid`` (not in the plane of longitude and latitude), by a
    deterministic midpoint rule.  Its error is the share of the sub-cells that
    a polygon boundary cuts: about ``2**-refine`` of a leaf for each stretch of
    boundary that crosses it (steps of 1/256 at the default 4; ``refine=6``
    gives under one percent).

    A leaf that the open area *meets* never gets 0.  A leaf whose outline overlaps
    the polygons with a positive area, but whose sample centres all miss them
    (a river narrower than a sub-cell), gets half a sub-cell,
    ``0.5 / 4**refine``.  That is a floor, not an estimate: the true share of
    such a leaf is smaller than a sub-cell.  Every leaf that a river crosses is
    therefore open.  The result is in ``[0, 1]`` and ``0`` means that no open area
    meets the leaf.  Select the open leaves with ``share > 0`` and pass the subset
    (leaves, ``share[keep]``, renumbered contacts) to the functions that take
    ``open_fraction`` and ``blocked``, as the ``docs/conv`` recipe does:
    ``multiorder_obstacle_distances`` refuses an ``open_fraction`` of 0, so the whole
    set with ``blocked=share == 0`` does not work there.  The overlap test uses the outline of the leaf drawn with 4
    segments per side, straight in longitude and latitude.

    Parameters
    ----------
    levels, cell_ids
        NESTED refinement level and cell id of each leaf; duplicates and
        overlaps are refused, 2:1 balance is not required.
    open_polygons, obstacle_polygons
        Exactly one is required: the open area, or the obstacles (the open
        area is then their complement).  A ``shapely`` geometry or an iterable
        of them, in longitude and latitude degrees within ``[-180, 180]``;
        overlapping polygons are merged (no double count).  Polygon edges are
        straight in longitude and latitude: densify long edges.
    zuniq
        The leaves as ZUNIQ codes, instead of ``levels`` and ``cell_ids``.
    refine
        Sub-cell depth, ``level + refine <= 29``; the cost is ``4**refine``
        point tests per leaf.
    ellipsoid
        Ellipsoid of the HEALPix grid (any spelling of its name).

    Returns
    -------
    numpy.ndarray
        ``float64`` array in ``[0, 1]`` in the order of the input.
    """
    open_area = _open_geometry(open_polygons, obstacle_polygons)
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq, balanced=False)
    ellipsoid = _ellipsoid_name(ellipsoid)
    if isinstance(refine, bool) or not isinstance(refine, (int, np.integer)) or refine < 0:
        raise ValueError("'refine' must be a non-negative integer.")
    if levels.max() + refine > 29:
        raise ValueError(f"level + refine must not exceed 29; got {int(levels.max()) + refine}.")
    sampled = _sampled_fraction(open_area, levels, cell_ids, refine, ellipsoid)
    meets = _meets_open(open_area, levels, cell_ids, sampled, ellipsoid)
    return np.where(meets, np.maximum(sampled, 0.5 / 4.0**refine), 0.0)


def open_fraction_from_cells(
    levels: np.ndarray | None = None,
    cell_ids: np.ndarray | None = None,
    fine_ids: np.ndarray | None = None,
    fine_level: int | None = None,
    fine_is_open: np.ndarray | None = None,
    *,
    fine_is_obstacle: np.ndarray | None = None,
    zuniq: np.ndarray | None = None,
) -> np.ndarray:
    """Share of each leaf made of open cells of a fine HEALPix mask.

    Parameters
    ----------
    levels, cell_ids
        NESTED refinement level and cell id of each leaf; every level must be
        at most ``fine_level``.  Duplicates and overlaps are refused, 2:1
        balance is not required.
    fine_ids
        NESTED ids at ``fine_level`` of the cells of the mask (in range; an id
        listed both as open and as an obstacle is refused).
    fine_level
        Refinement level of ``fine_ids``.
    fine_is_open, fine_is_obstacle
        Exactly one is required: a boolean array of the same length as
        ``fine_ids``, ``True`` for an open cell (``fine_is_open``) or for an
        obstacle cell (``fine_is_obstacle``).  A cell that is not listed
        counts as an obstacle in both cases.
    zuniq
        The leaves as ZUNIQ codes, instead of ``levels`` and ``cell_ids``.

    Returns
    -------
    numpy.ndarray
        ``float64`` in ``[0, 1]``: the number of open cells inside the leaf
        over ``4**(fine_level - level)``.  Equal-area cells make this the share
        of the area, exactly.  A leaf with an open cell is open (``> 0``);
        select the open leaves with ``share > 0``.
    """
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq, balanced=False)
    if fine_ids is None or fine_level is None:
        raise ValueError("'fine_ids' and 'fine_level' are required.")
    if (fine_is_open is None) == (fine_is_obstacle is None):
        raise ValueError("Give exactly one of 'fine_is_open' and 'fine_is_obstacle'.")
    name = "fine_is_open" if fine_is_obstacle is None else "fine_is_obstacle"
    fine_ids = np.asarray(fine_ids)
    share = np.asarray(fine_is_open if fine_is_obstacle is None else fine_is_obstacle)
    if fine_ids.ndim != 1 or share.shape != fine_ids.shape:
        raise ValueError(f"'fine_ids' and '{name}' must be one-dimensional, same length.")
    if share.dtype != bool:
        raise ValueError(f"'{name}' must be a boolean array.")
    if fine_is_obstacle is not None:
        share = ~share
    if not np.issubdtype(fine_ids.dtype, np.integer):
        raise ValueError("'fine_ids' must hold integers.")
    if not 0 <= int(fine_level) <= 29:
        raise ValueError("'fine_level' must lie between 0 and 29.")
    if levels.max() > fine_level:
        raise ValueError(f"leaf levels must not exceed fine_level={int(fine_level)}.")
    if fine_ids.size and (fine_ids.min() < 0 or fine_ids.max() >= 12 * 4 ** int(fine_level)):
        raise ValueError("'fine_ids' holds an id out of range for 'fine_level'.")
    fine_ids = fine_ids.astype(np.int64)
    open_ids = np.unique(fine_ids[share])
    if np.intersect1d(open_ids, fine_ids[~share]).size:
        raise ValueError("'fine_ids' lists a cell both as open and as an obstacle.")
    depth = (int(fine_level) - levels).astype(np.int64)
    low = cell_ids << (2 * depth)
    high = (cell_ids + 1) << (2 * depth)
    count = np.searchsorted(open_ids, high) - np.searchsorted(open_ids, low)
    return count / 4.0**depth


# ---------------------------------------------------------------------------
# Contacts
# ---------------------------------------------------------------------------


def _shared_sides(levels, cell_ids, first, second, ellipsoid, points):
    """Polyline of the side the finer leaf of each edge pair shares with the other.

    Returns ``(pair, coords)``: the index of the pair for each polyline and
    ``coords`` of shape ``(m, points + 1, 2)`` (lon, lat), from one corner of
    the side to the other, with longitudes continuous along the line.  A pair
    has several polylines only in degenerate base-cell geometries.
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
        v_lon, v_lat = nested.vertices(own, level, ellipsoid=ellipsoid, step=points)
        v_lon, v_lat = np.asarray(v_lon), np.asarray(v_lat)
        index = (sides[:, None] * points + np.arange(points + 1)) % (4 * points)
        lon, lat = v_lon[rows[:, None], index], v_lat[rows[:, None], index]
        lon = _continuous(lon, lon[:, :1])
        coord_list.append(np.stack([lon, lat], axis=-1))
        pair_list.append(sel[rows])
    if not pair_list:
        return np.empty(0, np.int64), np.empty((0, points + 1, 2))
    return np.concatenate(pair_list), np.concatenate(coord_list)


def passages_from_polygons(
    levels: np.ndarray | None = None,
    cell_ids: np.ndarray | None = None,
    *,
    open_polygons=None,
    obstacle_polygons=None,
    zuniq: np.ndarray | None = None,
    edge_points: int = 8,
    end_margin: float = 1e-3,
    ellipsoid: str = "WGS84",
) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of leaves that a passage joins, for ``passages=``.

    Two leaves are joined when they share an *edge* (not only a corner, see
    :func:`leaf_adjacency`), the open-area polygons meet the shared stretch of that
    edge, and open area enters both leaves (their outlines overlap the polygons with
    a positive area).  The shared stretch is the side of the finer leaf of the
    pair that faces the other one (the whole edge when the levels are equal),
    drawn as a polyline of ``edge_points`` segments on the HEALPix boundary.
    Hence:

    - a river narrower than a leaf (or than a sub-cell) joins the leaves it
      enters and leaves, since it crosses their common edges;
    - a sea that covers the edge joins the two leaves;
    - two leaves that touch on land are not joined, even if there is open area in
      both: the edge must meet open area;
    - open area that only reaches the end of an edge (two open areas that touch
      at a vertex on land) joins nothing: an end of the polyline is shortened by
      ``end_margin`` of the edge unless it lies strictly inside the open area, so a
      boundary of a polygon that passes through the vertex is cut off, while a
      river that covers the vertex (or the hanging vertex in the middle of a
      coarse side) is not.

    "Meets" is ``shapely`` ``intersects``: a polygon boundary lying on the edge
    counts, but then the leaf on the obstacle side has no open area and the pair is
    dropped.  The polyline follows the HEALPix boundary to about
    ``1/edge_points**2`` of a leaf; the test is exact for its pieces.

    Parameters
    ----------
    levels, cell_ids, zuniq
        The leaves (a valid, 2:1 balanced set; see :func:`validate_leaves`).
    open_polygons, obstacle_polygons
        Exactly one is required: the open area, or the obstacles (the open
        area is then their complement).  A ``shapely`` geometry or an iterable
        of them in longitude and latitude degrees within ``[-180, 180]``,
        merged into one.  Leaves across the antimeridian meet the open area on
        the other side.
    edge_points
        Number of polyline segments per side (at least 1).
    end_margin
        Fraction of the shared edge removed at an end that is not inside the
        open area; ``0 <= end_margin * edge_points < 1``.
    ellipsoid
        Ellipsoid of the HEALPix grid (any spelling of its name).

    Returns
    -------
    first, second
        Positions in the input with ``first < second``, sorted, each pair
        once: the form that :func:`multiorder_obstacle_distances` takes as
        ``passages``.  Give ``passages`` also when no pair is
        found (two empty arrays), which isolates every leaf.
    """
    shapely = _shapely()
    open_area = _open_geometry(open_polygons, obstacle_polygons)
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq, balanced=True)
    ellipsoid = _ellipsoid_name(ellipsoid)
    if isinstance(edge_points, bool) or not isinstance(edge_points, (int, np.integer)):
        raise ValueError("'edge_points' must be a positive integer.")
    if edge_points < 1:
        raise ValueError("'edge_points' must be a positive integer.")
    if not 0.0 <= end_margin * edge_points < 1.0:
        raise ValueError("'end_margin' must satisfy 0 <= end_margin * edge_points < 1.")
    first, second, edge = leaf_adjacency(levels, cell_ids)
    first, second = first[edge], second[edge]
    joined = np.zeros(first.size, dtype=bool)
    if first.size:
        points = int(edge_points)
        pair, coords = _shared_sides(levels, cell_ids, first, second, ellipsoid, points)
        if end_margin > 0 and coords.shape[0]:
            coords = coords.copy()
            ends = ((0, 1), (-1, -2))
            for end, inner in ends:
                at = coords[:, end]
                keep = shapely.contains_xy(open_area, at[:, 0], at[:, 1])
                cut = at + (coords[:, inner] - at) * (end_margin * points)
                coords[:, end] = np.where(keep[:, None], at, cut)
        lines = shapely.linestrings(coords)
        np.logical_or.at(joined, pair, shapely.intersects(open_area, lines))
    first, second = first[joined], second[joined]
    if first.size:
        used = np.unique(np.concatenate([first, second]))
        sampled = _sampled_fraction(open_area, levels[used], cell_ids[used], 2, ellipsoid)
        share = np.zeros(levels.size, dtype=bool)
        share[used] = _meets_open(open_area, levels[used], cell_ids[used], sampled, ellipsoid)
        both = share[first] & share[second]
        first, second = first[both], second[both]
    return first.astype(np.int64), second.astype(np.int64)


def renumber_passages(
    passages: tuple[np.ndarray, np.ndarray], keep: np.ndarray
) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
    """Renumber contacts after keeping a subset of the leaves.

    Parameters
    ----------
    passages
        ``(first, second)`` positions in the full leaf set.
    keep
        Boolean mask over the full leaf set: the leaves kept, in their order
        (``levels[keep]``, ``cell_ids[keep]``).

    Returns
    -------
    passages, new_position
        The pairs whose two leaves are both kept, numbered in the subset
        (``first < second``, sorted), and an ``int64`` array over the full set
        with the position of each leaf in the subset (``-1`` if dropped), to
        renumber other positions such as the leaves of gauges.
    """
    keep = np.asarray(keep)
    if keep.ndim != 1 or keep.dtype != bool:
        raise ValueError("'keep' must be a one-dimensional boolean mask over the leaves.")
    first, second = _positions_pair(passages, keep.size)
    new_position = np.full(keep.size, -1, dtype=np.int64)
    new_position[keep] = np.arange(int(keep.sum()))
    a, b = new_position[first], new_position[second]
    both = (a >= 0) & (b >= 0)
    low, high = np.minimum(a[both], b[both]), np.maximum(a[both], b[both])
    order = np.lexsort((high, low))
    return (low[order], high[order]), new_position


# ---------------------------------------------------------------------------
# Reachable leaves
# ---------------------------------------------------------------------------


def reachable_leaves(
    levels: np.ndarray | None = None,
    cell_ids: np.ndarray | None = None,
    *,
    open_fraction: np.ndarray | None = None,
    passages: tuple[np.ndarray, np.ndarray],
    containing: tuple[float, float] | None = None,
    zuniq: np.ndarray | None = None,
    ellipsoid: str = "WGS84",
) -> np.ndarray:
    """Keep the connected network of open leaves that holds a point, or the largest.

    The nodes are the leaves with ``open_fraction > 0`` and the leaves that
    appear in ``passages`` (a contact says that a passage joins the two
    leaves); the links are the contacts.  Isolated open areas (lakes, ponds) and the open area of
    other basins fall outside the selected component.

    Parameters
    ----------
    levels, cell_ids, zuniq
        The leaves (duplicates and overlaps refused; 2:1 balance not required).
    open_fraction
        Open share per leaf in ``[0, 1]`` (``0``: obstacle), for instance from
        :func:`open_fraction_from_polygons`; ``None``: only the leaves of the
        contacts are open area.
    passages
        ``(first, second)`` positions, as from
        :func:`passages_from_polygons`.
    containing
        ``(lon, lat)`` in degrees: keep the component of the leaf that holds
        this point.  ``None`` (default) keeps the component of the largest
        open area (``open_fraction`` times the area of the leaf, or the area of
        the leaf where ``open_fraction`` is ``None``; the first one on a tie).
    ellipsoid
        Ellipsoid of the HEALPix grid (point location, area).

    Returns
    -------
    numpy.ndarray
        Boolean array over the leaves: ``True`` inside the component.  Use
        ``~mask`` as ``blocked`` (or keep ``mask`` and :func:`renumber_passages`).

    Raises
    ------
    ValueError
        When the point lies in no leaf or in a leaf that is not open.
    """
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq, balanced=False)
    ellipsoid = _ellipsoid_name(ellipsoid)
    n = levels.size
    if open_fraction is None:
        share = np.zeros(n)
    else:
        share = np.asarray(open_fraction, dtype=np.float64)
        if share.shape != (n,) or not np.all((share >= 0) & (share <= 1)):
            raise ValueError(
                "'open_fraction' must be an array over the leaves with values in [0, 1]."
            )
    first, second = _positions_pair(passages, n)
    is_open = share > 0
    is_open[first] = True
    is_open[second] = True
    count, label = _components(n, first, second)
    if containing is None:
        weight = leaf_area(levels, ellipsoid=ellipsoid)
        if open_fraction is not None:
            weight = weight * share
        area = np.bincount(label[is_open], weights=weight[is_open], minlength=count)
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
        if not is_open[at]:
            raise ValueError(
                f"the leaf that holds the point {containing} (position {at}) is not open."
            )
        chosen = int(label[at])
    return is_open & (label == chosen)


# ---------------------------------------------------------------------------
# Interpolation around obstacles
# ---------------------------------------------------------------------------


_DENSE_MAX = 4000  # free leaves up to which the Laplacian system is solved densely
_CG_RTOL = 1e-13  # relative residual of the conjugate gradient


def _factorised_solver(n, first, second, weight, fixed):
    """Solver of the graph Laplacian with fixed nodes, prepared once.

    Returns ``solve(values)`` for ``values`` of shape ``(len(fixed),)`` or
    ``(len(fixed), m)``: the harmonic field over the leaves, ``nan`` where no
    fixed node reaches (the fixed nodes keep their values).

    The reduced Laplacian ``L_FF`` of the free nodes that a fixed node reaches
    is symmetric positive definite.  With SciPy it is factorised once
    (``scipy.sparse.linalg.splu``, fast on any size).  Without SciPy, up to
    ``_DENSE_MAX`` free nodes it is factorised densely (Cholesky,
    ``torch.linalg``); above, each solve runs a conjugate gradient with a
    diagonal (Jacobi) preconditioner, all right-hand sides at once, to a
    relative residual of ``_CG_RTOL``: exact to that tolerance, but its
    iterations grow with the length of the network (seconds for a river of
    10**4 leaves), so a ``UserWarning`` suggests installing SciPy.
    """
    first = np.asarray(first, dtype=np.int64)
    second = np.asarray(second, dtype=np.int64)
    weight = np.asarray(weight, dtype=np.float64)
    fixed = np.asarray(fixed, dtype=np.int64)
    _, label = _components(n, first, second)
    reached = np.zeros(label.max() + 1 if n else 0, dtype=bool)
    reached[label[fixed]] = True
    is_fixed = np.zeros(n, dtype=bool)
    is_fixed[fixed] = True
    free = np.flatnonzero(~is_fixed & reached[label])
    degree = np.bincount(first, weight, n) + np.bincount(second, weight, n)
    position = np.full(n, -1, dtype=np.int64)
    position[free] = np.arange(free.size)
    slot = np.full(n, -1, dtype=np.int64)
    slot[fixed] = np.arange(fixed.size)
    # couplings free-free (both directions) and free-fixed, as (row, column, weight)
    pf, ps = position[first], position[second]
    both = (pf >= 0) & (ps >= 0)
    rows = np.concatenate([pf[both], ps[both]])
    cols = np.concatenate([ps[both], pf[both]])
    vals = np.concatenate([weight[both], weight[both]])
    to_fixed_r = np.concatenate([pf[(pf >= 0) & is_fixed[second]], ps[(ps >= 0) & is_fixed[first]]])
    to_fixed_c = np.concatenate(
        [slot[second[(pf >= 0) & is_fixed[second]]], slot[first[(ps >= 0) & is_fixed[first]]]]
    )
    to_fixed_v = np.concatenate(
        [weight[(pf >= 0) & is_fixed[second]], weight[(ps >= 0) & is_fixed[first]]]
    )
    diag = degree[free]
    m = free.size

    def rhs(values):
        b = np.zeros((m,) + values.shape[1:])
        np.add.at(
            b, to_fixed_r, to_fixed_v.reshape((-1,) + (1,) * (values.ndim - 1)) * values[to_fixed_c]
        )
        return b

    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import splu
    except ImportError:
        splu = None
    if m and splu is not None:
        reduced = coo_matrix(
            (
                np.concatenate([-vals, diag]),
                (np.concatenate([rows, np.arange(m)]), np.concatenate([cols, np.arange(m)])),
            ),
            shape=(m, m),
        ).tocsc()
        lu = splu(reduced)

        def inner(b):
            return lu.solve(np.ascontiguousarray(b))

    elif 0 < m <= _DENSE_MAX:
        import torch

        dense = np.zeros((m, m))
        np.add.at(dense, (rows, cols), -vals)
        dense[np.arange(m), np.arange(m)] += diag
        chol = torch.linalg.cholesky(torch.from_numpy(dense))

        def inner(b):
            x = torch.cholesky_solve(torch.from_numpy(b.reshape(m, -1)), chol)
            return x.numpy().reshape(b.shape)

    else:
        if m:
            warnings.warn(
                f"interpolate_around_obstacles: {m} leaves to solve without SciPy; the "
                "conjugate gradient used instead is exact but slow on long rivers "
                "(pip install scipy).",
                UserWarning,
                stacklevel=3,
            )

        def apply(x):
            y = diag.reshape((-1,) + (1,) * (x.ndim - 1)) * x
            np.subtract.at(y, rows, vals.reshape((-1,) + (1,) * (x.ndim - 1)) * x[cols])
            return y

        def inner(b):
            shape = (-1,) + (1,) * (b.ndim - 1)
            inv = (1.0 / diag).reshape(shape)
            x = np.zeros_like(b)
            r = b.copy()
            z = inv * r
            p = z.copy()
            rz = np.sum(r * z, axis=0)
            norm_b = np.sqrt(np.sum(b * b, axis=0))
            target = _CG_RTOL * np.where(norm_b > 0, norm_b, 1.0)
            for _ in range(10 * m + 100):
                if np.all(np.sqrt(np.sum(r * r, axis=0)) <= target):
                    break
                q = apply(p)
                alpha = rz / np.where(np.sum(p * q, axis=0) != 0, np.sum(p * q, axis=0), 1.0)
                x += alpha * p
                r -= alpha * q
                z = inv * r
                rz_new = np.sum(r * z, axis=0)
                beta = rz_new / np.where(rz != 0, rz, 1.0)
                p = z + beta * p
                rz = rz_new
            else:  # pragma: no cover - not reached on a connected Laplacian
                warnings.warn(
                    "interpolate_around_obstacles: the conjugate gradient did not "
                    "converge; the result is approximate.",
                    RuntimeWarning,
                    stacklevel=4,
                )
            return x

    def solve(values):
        values = np.asarray(values, dtype=np.float64)
        out = np.full((n,) + values.shape[1:], np.nan)
        out[fixed] = values
        if m:
            out[free] = inner(rhs(values))
        return out

    return solve


def _leaf_sides(levels, cell_ids, ellipsoid):
    """Mean length (m) of the four sides of each leaf, geodesic between its corners."""
    out = np.empty(levels.size)
    for level in np.unique(levels):
        m = np.flatnonzero(levels == level)
        lon, lat = nested.vertices(
            cell_ids[m].astype(np.uint64), int(level), ellipsoid=ellipsoid, step=1
        )
        lon, lat = np.asarray(lon), np.asarray(lat)
        nxt = np.roll(np.arange(4), -1)
        out[m] = _geodesic_m(lon, lat, lon[:, nxt], lat[:, nxt], ellipsoid).mean(axis=1)
    return out


def _contact_widths(levels, cell_ids, first, second, share, ellipsoid):
    """Width (m) of the open area that carries each contact (finite-volume conductance).

    The width is the length of the edge that the two leaves share (the side of
    the finer leaf that faces the other one, measured on the ellipsoid; the side
    of the finer leaf when the pair is not an edge pair of a 2:1 balanced set).
    When ``share`` (the open share of each leaf) is given, the width is cut
    where the open area is narrower than the edge: the open width of a leaf is its
    open share times its mean side (at least the side of the finer leaf of the
    pair, so that a fully open leaf is never narrower than the edge), and the
    contact width is the edge times ``min(1, narrowest open width / side of the
    finer leaf)``.  For a river of width ``w`` crossing leaves of any level this
    gives about ``w``; for open area that covers the leaves it is the edge.
    """
    size = _leaf_sides(levels, cell_ids, ellipsoid)
    fine = np.where(levels[first] >= levels[second], first, second)
    edge = size[fine].copy()  # fallback: the side of the finer leaf
    near = np.flatnonzero(np.abs(levels[first] - levels[second]) <= 1)
    if near.size:
        pair, coords = _shared_sides(levels, cell_ids, first[near], second[near], ellipsoid, 4)
        if pair.size:
            seg = _geodesic_m(
                coords[:, :-1, 0], coords[:, :-1, 1], coords[:, 1:, 0], coords[:, 1:, 1], ellipsoid
            ).sum(axis=1)
            total = np.zeros(near.size)
            np.add.at(total, pair, seg)
            edge[near[total > 0]] = total[total > 0]
    if share is None:
        return edge
    ref = size[fine]
    narrow = np.minimum(
        share[first] * np.maximum(size[first], ref), share[second] * np.maximum(size[second], ref)
    )
    return edge * np.clip(narrow / ref, 1e-3, 1.0)


def interpolate_around_obstacles(
    levels: np.ndarray | None = None,
    cell_ids: np.ndarray | None = None,
    *,
    passages: tuple[np.ndarray, np.ndarray],
    known_leaves: np.ndarray,
    known_values: np.ndarray,
    open_fraction: np.ndarray | None = None,
    blocked: np.ndarray | None = None,
    zuniq: np.ndarray | None = None,
    ellipsoid: str = "WGS84",
) -> np.ndarray:
    """Spread values known at a few leaves (stations) over the network of open leaves.

    The field is harmonic on the passage graph: the leaves are the nodes, the
    contacts are the links, the known leaves have fixed values, and at every
    other leaf the weighted mean of its neighbours holds.  The conductance of a
    contact is that of a finite-volume scheme: ``width / length``, with
    ``length`` the geodesic distance in metres between the centres of the two
    leaves and ``width`` the width in metres of the open area that carries the
    contact, on ``ellipsoid``.  ``width`` is the length of the edge that the two
    leaves share (the side of the finer leaf that faces the other one), cut to
    the width of the open area where the open area is narrower than the edge (see
    ``open_fraction``).  In an open area wider than a leaf the field is thus the
    solution of the Laplace equation of the 2-D open area body (a straight channel
    gives the linear field in distance) whatever the sizes of the leaves: it no
    longer jumps where the level changes.  On a chain of leaves (a narrow
    river) it is the linear interpolation in the length along the river between
    two known leaves, and the value of the last known leaf beyond it, also
    where the level of the leaves changes, if ``open_fraction`` is given (the
    river is then ``width`` wide everywhere).  At a junction or around an
    island it is the smooth field with no jump between neighbours that a rule
    based on the two nearest gauges cannot give.  It needs only the leaves and
    their contacts: no all-pairs distances.  The cost is one sparse
    factorisation (SciPy ``splu``), reused for the amplitude and the phase of
    complex values.

    What the result still depends on: the passage graph (which leaves are joined),
    the geometry of the leaves (the centre of a leaf, not the open area inside it,
    sets the length of a link), and the open width estimate for open area narrower
    than the leaves (from ``open_fraction``, which is sampled).  It is only
    approximately the same for two meshes of the same open area, to the accuracy of
    these three; for a river whose bends are smaller than a leaf the length
    along the river is that of the chain of centres.  Leaves that touch a pole
    are not handled reliably: opposite leaves at a pole touch only at a corner,
    so a meridional channel through the pole splits into two components that
    exchange nothing.

    A leaf that no known leaf reaches through contacts is ``nan``.

    Complex values (tidal constants) are interpolated as two real fields:
    the amplitude, and the phase, unwrapped along the graph first: each known
    leaf takes the phase of the nearest known leaf it is linked to (through the
    open area, nearest by length) plus the difference in the shorter arc, so a
    phase step between two neighbouring gauges is less than half a turn.  A
    constituent whose phase changes faster than that between gauges (M4, M6,
    or a river much longer than the wavelength) needs more known leaves.
    A known value of amplitude ``0`` has no phase and does not fix the phase.

    Parameters
    ----------
    levels, cell_ids, zuniq
        The leaves (duplicates and overlaps refused; 2:1 balance not required).
    passages
        ``(first, second)`` positions of the leaves joined by a passage, as from
        :func:`passages_from_polygons`.  Contacts that involve a
        ``blocked`` leaf are ignored.
    known_leaves
        Positions of the leaves with a known value (unique, not blocked, on
        open area: a leaf with no contact, or with ``open_fraction`` 0, gives a
        ``UserWarning``, since it influences nothing: move the station to the
        nearest open leaf).
    known_values
        Real or complex values, same length, all finite.
    open_fraction
        Optional open share per leaf in ``[0, 1]`` over the leaves (the
        subset kept, as in the recipe of the ``docs/conv`` page, not the whole
        set with ``blocked`` for the obstacle leaves: a value of 0 is not open).
        It narrows the width of a contact where a river is narrower than the
        shared edge: the open width of a leaf is its open share times its mean
        side, so a river of width ``w`` carries ``w`` through leaves of any
        level.  Without it the width is the shared edge, which is right for
        open area that fills the leaves and for a chain of leaves of one level.
    blocked
        Optional boolean array over the leaves: ``True`` for a leaf that is not
        open area; its value is ``nan``.
    ellipsoid
        Ellipsoid of the HEALPix grid and of the lengths.

    Returns
    -------
    numpy.ndarray
        Array over the leaves (``float64``, or ``complex128`` for complex
        values), equal to the known value at a known leaf.

    Raises
    ------
    ValueError
        For inconsistent inputs, a known value that is ``nan`` or infinite
        (the message names the station), or a blocked known leaf.
    """
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq, balanced=False)
    ellipsoid = _ellipsoid_name(ellipsoid)
    n = levels.size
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
    known = known.astype(np.int64)
    bad = np.flatnonzero(~np.isfinite(values))
    if bad.size:
        raise ValueError(
            f"the known value of station {int(bad[0])} (leaf {int(known[bad[0]])}) "
            f"is not finite ({values[bad[0]]}); remove it or give a finite value."
        )
    off = np.zeros(n, dtype=bool)
    if blocked is not None:
        off = np.asarray(blocked)
        if off.shape != (n,) or off.dtype != bool:
            raise ValueError("'blocked' must be a boolean array over the leaves.")
        if off[known].any():
            raise ValueError(f"known leaf {int(known[off[known]][0])} is blocked.")
    share = None
    if open_fraction is not None:
        share = np.asarray(open_fraction, dtype=np.float64)
        if share.shape != (n,) or not np.all((share >= 0) & (share <= 1)):
            raise ValueError(
                "'open_fraction' must be an array over the leaves with values in [0, 1]."
            )
    first, second = _positions_pair(passages, n)
    low, high = np.minimum(first, second), np.maximum(first, second)
    pairs = np.unique(low[low != high] * n + high[low != high])
    first, second = pairs // n, pairs % n
    ok = ~(off[first] | off[second])
    first, second = first[ok], second[ok]

    in_open = np.zeros(n, dtype=bool)
    in_open[first] = in_open[second] = True
    if share is not None:
        in_open &= share > 0
    closed = np.flatnonzero(~in_open[known])
    if closed.size:
        names = ", ".join(f"{int(d)} (leaf {int(known[d])})" for d in closed[:10])
        more = f" and {closed.size - 10} more" if closed.size > 10 else ""
        warnings.warn(
            f"station(s) {names}{more} on a leaf with no passage: they influence "
            "nothing and the value there stays as given; move the station to the nearest "
            "open leaf.",
            UserWarning,
            stacklevel=2,
        )

    lon, lat = _centres(levels, cell_ids, ellipsoid)
    length = _geodesic_m(lon[first], lat[first], lon[second], lat[second], ellipsoid)
    length = np.maximum(length, np.finfo(float).tiny)
    width = _contact_widths(levels, cell_ids, first, second, share, ellipsoid)
    weight = width / length

    if not np.iscomplexobj(values):
        solve = _factorised_solver(n, first, second, weight, known)
        return solve(values.astype(np.float64))

    values = values.astype(np.complex128)
    # unwrap the phases along the graph, from gauge to neighbouring gauge
    phased = np.flatnonzero(np.abs(values) > 0)
    angle = np.angle(values)
    unwrapped = np.zeros(known.size)
    if phased.size:
        nearest = _nearest_source(n, first, second, length, known[phased])
        slot = np.full(n, -1, dtype=np.int64)
        slot[known[phased]] = np.arange(phased.size)
        owner = np.where(nearest >= 0, slot[np.maximum(nearest, 0)], -1)
        a, b = owner[first], owner[second]
        cross = (a >= 0) & (b >= 0) & (a != b)
        neighbours: list[set[int]] = [set() for _ in range(phased.size)]
        for x, y in zip(a[cross].tolist(), b[cross].tolist()):
            neighbours[x].add(y)
            neighbours[y].add(x)
        seen = np.zeros(phased.size, dtype=bool)
        theta = angle[phased]
        done = np.empty(phased.size)
        for root in range(phased.size):
            if seen[root]:
                continue
            seen[root], done[root] = True, theta[root]
            queue = [root]
            while queue:
                a_ = queue.pop(0)
                for b_ in sorted(neighbours[a_]):
                    if not seen[b_]:
                        step = (theta[b_] - theta[a_] + np.pi) % (2 * np.pi) - np.pi
                        seen[b_], done[b_] = True, done[a_] + step
                        queue.append(b_)
        unwrapped[phased] = done
    solve = _factorised_solver(n, first, second, weight, known)
    if phased.size == known.size:
        # same fixed leaves: one factorisation, two right-hand sides
        both = solve(np.stack([np.abs(values), unwrapped], axis=1))
        amplitude, phase = both[:, 0], both[:, 1]
    else:
        amplitude = solve(np.abs(values))
        solve_phase = _factorised_solver(n, first, second, weight, known[phased])
        phase = solve_phase(unwrapped[phased])
    phase = np.where(np.isfinite(amplitude) & ~np.isfinite(phase), 0.0, phase)
    out = amplitude * np.exp(1j * phase)
    out[known] = values
    return out
