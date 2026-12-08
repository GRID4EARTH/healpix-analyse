"""Gaussian filter operator on a mixed-level (multi-order) HEALPix cell set.

The cells are *leaves* of a quad-tree: every leaf has its own refinement
level, leaves do not overlap, and a place that is not covered by any leaf is
an obstacle, for example land (or simply outside the domain).  The operator
spreads weight around the obstacles: the kernel sees the length of the
shortest path over neighbouring leaves, never a straight line across an
obstacle.

Graph
-----
Two leaves are neighbours when they share an edge or a corner, whatever their
levels.  For a leaf at level ``l`` the eight neighbouring cells at level ``l``
are taken from ``healpix-geo`` (via :func:`nested_neighbours`); each is then
looked up in the set: the cell itself, or its parent.  A leaf that is finer
than its neighbour finds the neighbour as the parent of one of its own
neighbours, so the coarse side needs no search of its own.

The input must be *2:1 balanced*: two leaves that touch differ by at most one
level.  A leaf whose neighbour is covered by an ancestor two or more levels
up raises ``ValueError``.

A contact through a corner only is passable when the two leaves have a common
neighbouring *leaf* that is not blocked, in both ``correction`` modes: a
diagonal chain of land would otherwise leak, the rule of
:func:`gaussian_filter_operator` with ``blocked_cells``.

Distance
--------
Edge lengths are the geodesic distance between the centres of the two leaves.
``correction="none"`` uses the shortest path as it is: absence of a leaf
and blocked leaves both force detours, and the metrication error of the
lattice (a path along cells is longer than the straight line, by up to
10 % within 30 degrees of the equator and up to 40 % elsewhere) stays.
``correction="lattice"`` is the correction of ``blocked_cells``: the
path around the obstacles ``D`` is divided by the path ``D0`` over the same graph
with the blocked leaves made passable (the corner rule still applies to
``D0``), and multiplied by the straight geodesic, so that ``d`` is exactly
the straight distance wherever blocked leaves do not matter.  Only blocked
leaves are land in that mode: a place without a leaf adds nothing to ``D`` or
to ``D0``, so the ratio ignores it and it does not lengthen ``d``, across an
edge or a corner contact alike.  **Land must therefore be given as ``blocked``
leaves in this mode.**  A hole in the set is not a barrier as long as the
detour around it stays within the limits below: the distance across it is
the straight distance.  The search stops at ``1.5 * radius``
(``D0 / straight`` is below 1.5 without holes); when a hole, or the edge of the
set, lies within reach of a source, that source is searched again up to
``3 * radius``.  A pair whose ``D`` or ``D0`` exceeds the limit is dropped, so
a hole that forces a detour longer than three radii acts as a barrier.  Use
``correction="none"`` for land made of absent leaves.

Several widths
--------------
The search around the obstacles is the expensive part and does not depend on
``sigma_m`` except through its radius.  :func:`multiorder_obstacle_distances`
runs it once, up to a maximum distance, and
:func:`multiorder_filter_operator_from_distances` makes the operator of any
``sigma_m`` whose radius ``truncate * sigma_m`` fits in it, with the weights
and the normalisation of :func:`multiorder_filter_operator`, which is itself
built from these two functions.  The result is the same as a direct build,
pair for pair and weight for weight, also across the search limits of
``correction="lattice"`` (see :class:`MultiorderDistances`).
"""

from __future__ import annotations

import heapq
import os
import warnings
from dataclasses import dataclass

import numpy as np
from healpix_geo import nested
from healpix_geo import zuniq as zuniq_codes

from healpix_analyse._ellipsoid import canonicalize_ellipsoid, geodesic_m
from healpix_analyse._topology import nested_neighbours
from healpix_analyse.radial_filter import (
    FilterOperator,
    _normalise,
    _validate_normalization,
    _validate_positive_finite,
)

_NORMALIZATIONS = ("present", "source")
_CORRECTIONS = ("none", "lattice")
_SHORTEST_PATHS = ("builtin", "scipy", "auto")
_SCIPY_CHUNK = 256
_EDGE_SLOTS = (0, 2, 4, 6)

# Bound of D0 / straight on the HEALPix 8-neighbour lattice, as in the land
# barrier of the one-level operators (measured at one level, see
# ``healpix_analyse._land_barrier``).  Used only with ``correction="lattice"``.
_SEARCH_FACTOR = 1.5

# Search limit, in radii, for the sources that have a hole (or the edge of the
# set) within reach of the first search: the paths around a hole are longer
# than ``_SEARCH_FACTOR`` allows, in ``D`` and in ``D0``.
_HOLE_SEARCH_FACTOR = 3.0


def _validate_leaves(levels: np.ndarray, cell_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    levels = np.asarray(levels)
    cell_ids = np.asarray(cell_ids)
    if levels.ndim != 1 or cell_ids.shape != levels.shape:
        raise ValueError(
            "'levels' and 'cell_ids' must be one-dimensional arrays of the " "same length."
        )
    if levels.size == 0:
        raise ValueError("The cell set is empty.")
    if not np.issubdtype(levels.dtype, np.integer) or not np.issubdtype(cell_ids.dtype, np.integer):
        raise ValueError("'levels' and 'cell_ids' must be integer arrays.")
    if levels.min() < 0 or levels.max() > 29:
        raise ValueError("Refinement levels must lie between 0 and 29.")
    if cell_ids.min() < 0:
        raise ValueError("Cell ids must be non-negative.")
    levels = levels.astype(np.int64)
    cell_ids = cell_ids.astype(np.int64)
    if np.any(cell_ids >= 12 * 4**levels):
        raise ValueError("A cell id is out of range for its level.")
    return levels, cell_ids


def _key(level: np.ndarray | int, ids: np.ndarray) -> np.ndarray:
    """Unique key of a cell (NUNIQ: ``4 * 4**level + id``)."""
    return 4 * np.int64(4) ** level + ids


def _check_no_overlap(levels: np.ndarray, cell_ids: np.ndarray) -> None:
    """Raise ``ValueError`` on a duplicate or on a leaf inside another leaf.

    The message names the first offending leaves in input order.
    """
    keys = _key(levels, cell_ids)
    order = np.argsort(keys, kind="stable")
    same = keys[order][1:] == keys[order][:-1]
    if same.any():
        # the first leaf, in input order, that repeats an earlier one
        b = int(order[1:][same].min())
        a = int(np.flatnonzero(keys[:b] == keys[b])[0])
        raise ValueError(
            "The cell set contains duplicate cells: the leaf of level "
            f"{int(levels[a])} with id {int(cell_ids[a])} appears at positions {a} and {b}."
        )
    sorted_keys = keys[order]
    inside = np.zeros(levels.size, dtype=bool)
    outer = np.full(levels.size, -1, dtype=np.int64)
    for level in np.unique(levels):
        if level == 0:
            continue
        member = np.flatnonzero(levels == level)
        ids = cell_ids[member]
        for up in range(1, int(level) + 1):
            ancestors = _key(level - up, ids >> (2 * up))
            at = np.minimum(np.searchsorted(sorted_keys, ancestors), sorted_keys.size - 1)
            hit = sorted_keys[at] == ancestors
            fresh = hit & ~inside[member]
            inside[member[fresh]] = True
            outer[member[fresh]] = order[at[fresh]]
    if inside.any():
        i = int(np.argmax(inside))
        j = int(outer[i])
        raise ValueError(
            "The cell set overlaps: the leaf of level "
            f"{int(levels[i])} with id {int(cell_ids[i])} (position {i}) lies inside the "
            f"leaf of level {int(levels[j])} with id {int(cell_ids[j])} (position {j})."
        )


def _to_zuniq(levels: np.ndarray, cell_ids: np.ndarray) -> np.ndarray:
    """ZUNIQ codes (``uint64``) of NESTED leaves, in the input order."""
    return np.asarray(nested.to_zuniq(cell_ids.astype(np.uint64), levels.astype(np.uint8)))


def _resolve_leaves(levels, cell_ids, zuniq) -> tuple[np.ndarray, np.ndarray]:
    """Validated ``(levels, cell_ids)`` from either form of a leaf set.

    The caller gives ``(levels, cell_ids)`` (NESTED) or ``zuniq`` (a
    one-dimensional unsigned integer array of unique codes), not both.  The
    order of the input is kept.
    """
    if zuniq is None:
        if levels is None and cell_ids is None:
            raise ValueError(
                "Give the leaves as 'levels' and 'cell_ids', or as 'zuniq'; got neither."
            )
        if levels is None or cell_ids is None:
            missing = "levels" if levels is None else "cell_ids"
            raise ValueError(
                f"'{missing}' is missing: give both 'levels' and 'cell_ids', or 'zuniq'."
            )
        return _validate_leaves(levels, cell_ids)
    if levels is not None or cell_ids is not None:
        raise ValueError(
            "Give the leaves either as 'levels' and 'cell_ids' or as 'zuniq', not both."
        )
    code = np.asarray(zuniq)
    if code.ndim != 1:
        raise ValueError("'zuniq' must be a one-dimensional array.")
    if not np.issubdtype(code.dtype, np.unsignedinteger):
        raise ValueError(f"'zuniq' must be an unsigned integer array; got dtype {code.dtype}.")
    if code.size == 0:
        raise ValueError("The cell set is empty.")
    order = np.argsort(code, kind="stable")
    same = code[order][1:] == code[order][:-1]
    if same.any():
        b = int(order[1:][same].min())
        a = int(np.flatnonzero(code[:b] == code[b])[0])
        raise ValueError(
            f"'zuniq' holds duplicates: value {int(code[a])} at positions {a} and {b}."
        )
    ids, depth = zuniq_codes.to_nested(code.astype(np.uint64))
    ids = np.asarray(ids)
    depth = np.asarray(depth).astype(np.int64)
    if depth.min() < 0 or depth.max() > 29:
        raise ValueError("'zuniq' holds a code that is not a valid cell (refinement level > 29).")
    levels, cell_ids = _validate_leaves(depth, ids.astype(np.int64))
    again = _to_zuniq(levels, cell_ids)
    if not np.array_equal(again, code):
        k = int(np.argmax(again != code))
        raise ValueError(
            f"'zuniq' holds a code that is not canonical: {int(code[k])} at position {k} "
            f"decodes to level {int(levels[k])}, id {int(cell_ids[k])}, which is "
            f"{int(again[k])}."
        )
    return levels, cell_ids


def leaf_adjacency(
    levels: np.ndarray | None = None,
    cell_ids: np.ndarray | None = None,
    *,
    zuniq: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the neighbour pairs of a mixed-level leaf set.

    Parameters
    ----------
    levels, cell_ids
        NESTED refinement level and cell id of each leaf (one-dimensional
        integer arrays).
    zuniq
        The same leaves as ZUNIQ codes (one-dimensional, unsigned, unique),
        instead of ``levels`` and ``cell_ids``: give exactly one of the two
        forms.

    Returns
    -------
    first, second, edge
        Positions in the input with ``first < second`` (each pair once,
        sorted by ``first * n + second``), and a boolean that is ``True`` when
        the two leaves share (part of) an edge and ``False`` when they only
        touch at a corner.  The contact of a pair is an edge contact as soon as
        one of the leaf-level neighbour cells shares an edge.

    Raises
    ------
    ValueError
        When the set has duplicates, overlaps or is not 2:1 balanced (see
        :func:`validate_leaves`).  A one-leaf set gives three empty arrays.
    """
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq)
    return _leaf_contacts_validated(levels, cell_ids)[:3]


def _leaf_contacts(levels: np.ndarray, cell_ids: np.ndarray):
    """``leaf_adjacency`` plus ``rim``: leaves with a neighbouring place that
    no leaf covers (a hole of the set, or its edge)."""
    levels, cell_ids = _validate_leaves(levels, cell_ids)
    return _leaf_contacts_validated(levels, cell_ids)


def _as_int64_ids(cell_ids) -> np.ndarray:
    """Cell ids as int64 (uint64 + int64 arithmetic would give float64)."""
    ids = np.asarray(cell_ids)
    if ids.dtype == np.uint64 and ids.size and ids.max() >= 2**63:
        raise ValueError("Cell ids must be below 2**63.")
    return ids.astype(np.int64, copy=False)


def _leaf_contacts_validated(levels: np.ndarray, cell_ids: np.ndarray):
    """:func:`_leaf_contacts` for arrays that ``_validate_leaves`` has returned."""
    cell_ids = _as_int64_ids(cell_ids)
    _check_no_overlap(levels, cell_ids)
    position = {k: i for i, k in enumerate(_key(levels, cell_ids).tolist())}

    firsts: list[np.ndarray] = []
    seconds: list[np.ndarray] = []
    edges: list[np.ndarray] = []
    rim = np.zeros(levels.size, dtype=bool)
    too_coarse = np.zeros(levels.size, dtype=np.int64)  # levels of imbalance, per finer leaf
    coarse_of = np.full(levels.size, -1, dtype=np.int64)
    for level in np.unique(levels):
        level = int(level)
        member = np.flatnonzero(levels == level)
        ids = cell_ids[member]
        neighbours = nested_neighbours(ids, level)
        for slot in range(8):
            cell = neighbours[:, slot]
            valid = cell >= 0
            if not valid.any():
                continue
            source = member[valid]
            cell = cell[valid]
            found = np.full(cell.size, -1, dtype=np.int64)
            for up in range(0, level + 1):
                key = _key(level - up, cell >> (2 * up)).tolist()
                hit = np.array([position.get(k, -1) for k in key], np.int64)
                if up >= 2 and np.any(hit >= 0):
                    bad = source[hit >= 0]
                    fresh = too_coarse[bad] == 0
                    too_coarse[bad[fresh]] = up
                    coarse_of[bad[fresh]] = hit[hit >= 0][fresh]
                found = np.where((found < 0) & (hit >= 0), hit, found)
            covered = found >= 0
            if level < 29:
                # A neighbouring cell that is split into leaves: only its
                # children that touch this leaf count (a child touches the
                # leaf when it neighbours one of the leaf's own children).
                own = 4 * ids[valid][:, None] + np.arange(4)
                near = nested_neighbours(own.ravel(), level + 1).reshape(own.shape[0], -1)
                for child in range(4):
                    touches = np.any(near == (4 * cell + child)[:, None], axis=1)
                    key = _key(level + 1, 4 * cell + child).tolist()
                    present = np.array([k in position for k in key])
                    covered |= touches & present
            rim[source[~covered]] = True
            keep = (found >= 0) & (found != source)
            if keep.any():
                firsts.append(source[keep])
                seconds.append(found[keep])
                edges.append(np.full(int(keep.sum()), slot in _EDGE_SLOTS))
    if too_coarse.any():
        i = int(np.argmax(too_coarse > 0))  # the first finer leaf in input order
        j = int(coarse_of[i])
        raise ValueError(
            "The cell set is not 2:1 balanced: the leaf of level "
            f"{int(levels[i])} with id {int(cell_ids[i])} (position {i}) touches a leaf "
            f"{int(too_coarse[i])} levels coarser (level {int(levels[j])}, "
            f"id {int(cell_ids[j])}, position {j})."
        )
    if not firsts:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0, dtype=bool), rim

    first = np.concatenate(firsts)
    second = np.concatenate(seconds)
    edge = np.concatenate(edges)
    low = np.minimum(first, second)
    high = np.maximum(first, second)
    n = levels.size
    pair = low * n + high
    order = np.lexsort((~edge, pair))  # edge contacts first within a pair
    pair, low, high, edge = pair[order], low[order], high[order], edge[order]
    first_of_pair = np.concatenate(([True], pair[1:] != pair[:-1]))
    return low[first_of_pair], high[first_of_pair], edge[first_of_pair], rim


def _centres(levels: np.ndarray, cell_ids: np.ndarray, ellipsoid: str):
    lon = np.empty(levels.size)
    lat = np.empty(levels.size)
    for level in np.unique(levels):
        member = levels == level
        x, y = nested.healpix_to_lonlat(cell_ids[member], int(level), ellipsoid=ellipsoid)
        lon[member] = np.asarray(x)
        lat[member] = np.asarray(y)
    return lon, lat


class _Graph:
    """Undirected graph in compressed form, with a per-edge lookup."""

    def __init__(self, n, first, second, length):
        src = np.concatenate((first, second))
        dst = np.concatenate((second, first))
        weight = np.concatenate((length, length))
        order = np.argsort(src, kind="stable")
        self.src = src[order]
        self.dst = dst[order]
        self.length = weight[order]
        self.indptr = np.concatenate(([0], np.cumsum(np.bincount(self.src, minlength=n))))

    def lists(self):
        """Python adjacency lists: ``[(neighbour, length), ...]`` per node."""
        out = []
        for i in range(self.indptr.size - 1):
            a, b = self.indptr[i], self.indptr[i + 1]
            out.append(list(zip(self.dst[a:b].tolist(), self.length[a:b].tolist())))
        return out


def _dijkstra(adjacency, source: int, limit: float) -> dict[int, float]:
    """Heap Dijkstra from ``source``, cells farther than ``limit`` are left out."""
    best = {source: 0.0}
    heap = [(0.0, source)]
    done = set()
    while heap:
        dist, node = heapq.heappop(heap)
        if node in done:
            continue
        done.add(node)
        for other, step in adjacency[node]:
            new = dist + step
            if new <= limit and new < best.get(other, np.inf):
                best[other] = new
                heapq.heappush(heap, (new, other))
    return best


def _passable(first, second, edge, blocked):
    """Per pair: usable when blocked leaves are removed.

    A pair with a blocked end is not usable.  A corner-only contact needs a
    common neighbour that is not blocked.
    """
    ok = ~blocked[first] & ~blocked[second]
    free_neighbours: dict[int, set] = {}
    for a, b in zip(first[ok].tolist(), second[ok].tolist()):
        free_neighbours.setdefault(a, set()).add(b)
        free_neighbours.setdefault(b, set()).add(a)
    for k in np.flatnonzero(ok & ~edge):
        a, b = int(first[k]), int(second[k])
        if not (free_neighbours.get(a, set()) & free_neighbours.get(b, set())):
            ok[k] = False
    return ok


def _scipy_paths(n, first, second, length, targets, limit):
    """Yield ``(target, sources, distances)`` with scipy's Dijkstra."""
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
    except ImportError as error:  # pragma: no cover - depends on the install
        raise ImportError(
            "shortest_path='scipy' needs SciPy; install it "
            "(pip install 'healpix-analyse[scipy]') or use "
            "shortest_path='builtin'."
        ) from error
    graph = coo_matrix((length, (first, second)), shape=(n, n)).tocsr()
    for start in range(0, len(targets), _SCIPY_CHUNK):
        chunk = targets[start : start + _SCIPY_CHUNK]
        dist = dijkstra(graph, directed=False, indices=chunk, limit=limit)
        for target, row in zip(chunk, dist):
            sources = np.flatnonzero(np.isfinite(row))
            yield int(target), sources, row[sources]


def _builtin_paths(adjacency, targets, limit):
    for target in targets:
        reached = _dijkstra(adjacency, int(target), limit)
        yield (
            int(target),
            np.fromiter(reached.keys(), np.int64, len(reached)),
            np.fromiter(reached.values(), np.float64, len(reached)),
        )


def _validate_passages(passages, n):
    """Return the listed pairs as two int64 arrays, or raise ``ValueError``."""
    try:
        first, second = passages
    except (TypeError, ValueError):
        raise ValueError("'passages' must be a pair (first, second) of arrays.") from None
    first, second = np.asarray(first), np.asarray(second)
    if first.ndim != 1 or second.ndim != 1 or first.shape != second.shape:
        raise ValueError("'passages' must be two one-dimensional arrays of the " "same length.")
    if first.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    if not (np.issubdtype(first.dtype, np.integer) and np.issubdtype(second.dtype, np.integer)):
        raise ValueError("'passages' must hold integer positions.")
    first, second = first.astype(np.int64), second.astype(np.int64)
    low = min(first.min(), second.min())
    high = max(first.max(), second.max())
    if low < 0 or high >= n:
        raise ValueError("'passages' positions must lie in [0, n) with n the number " "of leaves.")
    return first, second


def _obstacle_search(
    levels,
    cell_ids,
    radius,
    correction,
    blocked_mask,
    passages,
    ellipsoid,
    shortest_path="builtin",
    warn_stacklevel=3,
):
    """Pairs within ``radius`` around the obstacles, with what the cut needs.

    Returns ``(target, source, distance, around, free, rim_reach)``: the
    positions of the pairs, their distance ``d`` (the path around the obstacles
    ``D`` for ``correction="none"``, ``straight * D / D0`` for ``"lattice"``)
    sorted by ``(target, source)``, then, for ``"lattice"`` only, ``D`` and
    ``D0`` of each pair and, per leaf, the distance from it to the nearest
    leaf with an uncovered neighbouring place (``inf`` if none lies within
    ``_SEARCH_FACTOR * radius``).  ``around``, ``free`` and ``rim_reach`` are
    ``None`` for ``"none"``.
    """
    n = levels.size
    first, second, edge, rim = _leaf_contacts_validated(levels, cell_ids)
    if passages is not None:
        listed = passages  # already validated: int64 arrays in [0, n)
        listed_key = np.minimum(*listed) * n + np.maximum(*listed)
        known = np.isin(listed_key, first * n + second)
        if not known.all():
            warnings.warn(
                f"{int((~known).sum())} pair(s) of 'passages' are not "
                "geometric neighbours and are ignored.",
                UserWarning,
                stacklevel=warn_stacklevel,
            )
        keep = np.isin(first * n + second, listed_key)
        first, second = first[keep], second[keep]
        edge = np.ones(first.size, dtype=bool)
    lon, lat = _centres(levels, cell_ids, ellipsoid)
    length = geodesic_m(lon[first], lat[first], lon[second], lat[second], ellipsoid)
    ok = _passable(first, second, edge, blocked_mask)
    # D0: every leaf passable, but the corner rule still applies (a corner
    # contact needs a common leaf), so a hole is no barrier in lattice mode
    # while its detour stays within the search limit.
    ok_free = _passable(first, second, edge, np.zeros(n, dtype=bool))
    lattice = correction == "lattice"
    limit = radius * _SEARCH_FACTOR if lattice else radius
    targets = np.flatnonzero(~blocked_mask)
    if shortest_path == "builtin":
        open_lists = _Graph(n, first[ok], second[ok], length[ok]).lists()
        free_lists = (
            _Graph(n, first[ok_free], second[ok_free], length[ok_free]).lists() if lattice else None
        )

    def searches(at, at_limit):
        """Runs around the obstacles and free runs (the free ones only with ``lattice``)."""
        if shortest_path == "scipy":
            around = _scipy_paths(n, first[ok], second[ok], length[ok], at, at_limit)
            free = (
                _scipy_paths(n, first[ok_free], second[ok_free], length[ok_free], at, at_limit)
                if lattice
                else [None] * at.size
            )
        else:
            around = _builtin_paths(open_lists, at, at_limit)
            free = _builtin_paths(free_lists, at, at_limit) if lattice else [None] * at.size
        return around, free

    rows_l: list[np.ndarray] = []
    cols_l: list[np.ndarray] = []
    dw_l: list[np.ndarray] = []
    df_l: list[np.ndarray] = []
    retry: list[int] = []
    rim_reach = np.full(n, np.inf)

    def collect(open_runs, free_runs, may_retry):
        for (target, src, dist), free_run in zip(open_runs, free_runs):
            if lattice:
                _, src_f, dist_f = free_run
                if may_retry and rim[src_f].any():
                    rim_reach[target] = dist_f[rim[src_f]].min()
                    # a hole or the edge of the set is within reach: the
                    # detours around it may exceed the search limit
                    retry.append(target)
                    continue
                lookup = dict(zip(src_f.tolist(), dist_f.tolist()))
                d_free = np.array([lookup.get(x, np.nan) for x in src.tolist()])
            else:
                d_free = dist
            keep = ~blocked_mask[src] & np.isfinite(d_free)
            rows_l.append(np.full(int(keep.sum()), target, np.int64))
            cols_l.append(src[keep].astype(np.int64))
            dw_l.append(dist[keep])
            if lattice:
                df_l.append(d_free[keep])

    collect(*searches(targets, limit), may_retry=True)
    if retry:
        again = np.asarray(retry, dtype=np.int64)
        collect(*searches(again, radius * _HOLE_SEARCH_FACTOR), may_retry=False)
    empty = np.empty(0)
    rows_a = np.concatenate(rows_l) if rows_l else empty.astype(np.int64)
    columns_a = np.concatenate(cols_l) if cols_l else empty.astype(np.int64)
    d_open = np.concatenate(dw_l) if dw_l else empty
    for chunks in (rows_l, cols_l, dw_l):
        chunks.clear()  # free the pieces: the concatenations hold the data
    if lattice:
        d_free = np.concatenate(df_l) if df_l else empty
        df_l.clear()
        straight = geodesic_m(lon[rows_a], lat[rows_a], lon[columns_a], lat[columns_a], ellipsoid)
        with np.errstate(invalid="ignore", divide="ignore"):
            distance_a = np.where(rows_a == columns_a, 0.0, straight * d_open / d_free)
        del straight
    else:
        distance_a = d_open  # the path itself: no second copy
    keep = distance_a <= radius
    if not keep.all():
        rows_a, columns_a, distance_a = (
            rows_a[keep],
            columns_a[keep],
            distance_a[keep],
        )
        if lattice:
            d_open, d_free = d_open[keep], d_free[keep]
    del keep
    order = np.lexsort((columns_a, rows_a))
    rows_a, columns_a, distance_a = rows_a[order], columns_a[order], distance_a[order]
    if not lattice:
        return rows_a, columns_a, distance_a, None, None, None
    return rows_a, columns_a, distance_a, d_open[order], d_free[order], rim_reach


def _open_pairs(levels, cell_ids, *args, **kwargs):
    """Pairs ``(target, source, distance)`` within ``radius`` around the obstacles."""
    return _obstacle_search(levels, _as_int64_ids(cell_ids), *args, **kwargs)[:3]


_DISTANCES_FORMAT = 1


def _resolve_shortest_path(shortest_path: str) -> str:
    """Validate ``shortest_path`` and turn ``"auto"`` into a concrete method."""
    if shortest_path not in _SHORTEST_PATHS:
        raise ValueError(
            f"'shortest_path' must be one of {_SHORTEST_PATHS}; " f"got {shortest_path!r}."
        )
    if shortest_path != "auto":
        return shortest_path
    try:
        import scipy.sparse.csgraph  # noqa: F401
    except ImportError:
        return "builtin"
    return "scipy"


def _package_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("healpix-analyse")
    except PackageNotFoundError:  # pragma: no cover - not installed
        return "unknown"


_PAIR_ARRAYS = ("target", "source", "distance")
_LEAF_ARRAYS = ("levels", "cell_ids", "leaf_weight", "blocked")
_LATTICE_ARRAYS = ("open_path", "free_path", "rim_reach")


@dataclass(frozen=True, eq=False)
class MultiorderDistances:
    """Distances around the obstacles between the leaves of a mixed-level set.

    Made by :func:`multiorder_obstacle_distances` (or read back with
    :meth:`load`); read by :func:`multiorder_filter_operator_from_distances`
    and by :meth:`distances_from`.  The object is frozen and its arrays are
    read-only; do not build one by hand or change a copy with
    ``dataclasses.replace``, the checks of the operator rest on the fields
    agreeing.  Comparing two objects with ``==`` compares identity (arrays have
    no single truth value).  The operators made from it follow the order of the
    leaves that it was made for; :meth:`matches` tells whether a pair of arrays
    is that leaf set.

    Pairs are sorted by ``(target, source)`` and hold every pair of
    non-blocked leaves whose distance ``d`` does not exceed
    ``max_distance_m``, including each leaf with itself (``d = 0``); with
    ``correction="lattice"``, less the pairs whose paths exceed the search
    limits (see the module notes), as the operator does.

    Attributes
    ----------
    levels, cell_ids
        The leaves, as given (``int64``).
    target, source
        Positions of the two leaves of each pair, in the input order.
    distance
        Distance ``d`` of each pair in metres: the length of the shortest
        path around the obstacles, divided by the free path and multiplied by the
        straight geodesic with ``correction="lattice"``.
    leaf_weight
        Per leaf, the weight that enters the kernel: its area ``4**-level``
        times ``open_fraction`` (both only with ``area_weights``; ones
        otherwise).
    blocked
        Boolean per leaf.
    open_path, free_path
        Only with ``correction="lattice"`` (``None`` otherwise): the path
        around the obstacles ``D`` and the free path ``D0`` of each pair, in metres.
    rim_reach
        Only with ``correction="lattice"`` (``None`` otherwise): per leaf, the
        distance in metres on the free graph from the leaf to the nearest
        leaf that touches a place no leaf covers (a hole or the edge of the
        set), ``inf`` when there is none within ``1.5 * max_distance_m``.
    max_distance_m, correction, ellipsoid
        The settings.  ``ellipsoid`` is the canonical name.
    shortest_path, area_weights
        What was used: the resolved search (``"builtin"`` or ``"scipy"``,
        never ``"auto"``) and whether the area of the leaves counts.
    version
        Version of healpix-analyse that made the object.

    Notes
    -----
    **Cutting down is exact.**  A direct build for a radius ``R`` keeps the
    pair ``(t, s)`` when ``d <= R`` and, with ``correction="lattice"``, when
    ``D`` and ``D0`` were found by a search whose limit is ``1.5 * R`` or, when
    a hole or the edge of the set lies within ``1.5 * R`` of the target
    (``rim_reach``), ``3 * R``.  Both limits for ``R`` are at most those for the
    larger radius, so everything a direct build at ``R`` can see is in this
    object; and ``open_path``, ``free_path`` and ``rim_reach`` are kept so that
    the operator for ``R`` applies the limits of ``R`` and not those of
    ``max_distance_m``.  Without them the larger search would keep pairs that a
    build at ``R`` drops (a detour around a hole longer than three radii of
    ``R`` but shorter than three of ``max_distance_m``, which is then no
    barrier) and the operator would depend on ``max_distance_m``.  The cost is
    two more arrays of pairs (``open_path``, ``free_path``) and one per leaf
    (``rim_reach``) for ``"lattice"``, and the search of the largest radius
    reaches up to ``3 * max_distance_m`` around holes.

    The equality with a direct build rests on two facts.  The shortest-path
    distance of a node that lies within the limit does not depend on the limit
    (the optimal path stays within it, and the minimum is taken over the same
    floating-point sums), so ``D`` and ``D0`` of a pair are the same numbers in
    a search at ``R`` and at ``max_distance_m``.  And both back ends compare a
    distance with the limit using ``<=``, as the cut does, so a pair exactly at
    the limit is kept by all of them.
    """

    levels: np.ndarray
    cell_ids: np.ndarray
    target: np.ndarray
    source: np.ndarray
    distance: np.ndarray
    leaf_weight: np.ndarray
    blocked: np.ndarray
    open_path: np.ndarray | None
    free_path: np.ndarray | None
    rim_reach: np.ndarray | None
    max_distance_m: float
    correction: str
    ellipsoid: str
    shortest_path: str
    area_weights: bool
    version: str

    def __post_init__(self):
        n = self.levels.size
        if self.correction not in _CORRECTIONS:
            raise ValueError(f"Unknown correction {self.correction!r}.")
        if self.shortest_path not in ("builtin", "scipy"):
            raise ValueError(f"Unknown shortest_path {self.shortest_path!r}.")
        for name in _LEAF_ARRAYS[1:]:
            if getattr(self, name).shape != (n,):
                raise ValueError(f"'{name}' must have one value per leaf.")
        m = self.target.size
        for name in _PAIR_ARRAYS + (_LATTICE_ARRAYS[:2] if self.correction == "lattice" else ()):
            if getattr(self, name) is None or getattr(self, name).shape != (m,):
                raise ValueError(f"'{name}' must have one value per pair.")
        if self.correction == "lattice" and (
            self.rim_reach is None or self.rim_reach.shape != (n,)
        ):
            raise ValueError("'rim_reach' must have one value per leaf.")
        for name in _PAIR_ARRAYS[:2]:
            a = getattr(self, name)
            if a.size and (a.min() < 0 or a.max() >= n):
                raise ValueError(f"'{name}' holds positions outside the leaves.")
        for name in _LEAF_ARRAYS + _PAIR_ARRAYS + _LATTICE_ARRAYS:
            array = getattr(self, name)
            if array is not None:
                array.flags.writeable = False

    @property
    def n_leaves(self) -> int:
        """Number of leaves."""
        return int(self.levels.size)

    def matches(self, levels: np.ndarray, cell_ids: np.ndarray) -> bool:
        """Tell whether ``levels`` and ``cell_ids`` are the leaves of this object.

        The operators made from the object follow the order of its leaves, so a
        caller that holds another array of leaves (loaded from a file, say)
        can check that it is the same set in the same order.
        """
        levels, cell_ids = np.asarray(levels), np.asarray(cell_ids)
        return (
            levels.shape == self.levels.shape
            and cell_ids.shape == self.cell_ids.shape
            and bool(np.array_equal(levels, self.levels))
            and bool(np.array_equal(cell_ids, self.cell_ids))
        )

    def distances_from(self, leaf: int) -> tuple[np.ndarray, np.ndarray]:
        """Distance around the obstacles from one leaf to the leaves within reach.

        Parameters
        ----------
        leaf
            Position of the leaf in the input order.

        Returns
        -------
        sources, distance_m
            Positions of the leaves within ``max_distance_m`` of ``leaf``
            (the leaf itself included, at ``0``; with ``"lattice"``, those the
            search limits keep), in increasing order, and
            the distance ``d`` to each, in metres (the one the kernel
            sees).  Empty for a blocked leaf.  With ``correction="lattice"``
            the value across an absent hole is the corrected straight
            distance, not the length of a path around the obstacles; use
            ``correction="none"`` to have the path.  Use it to interpolate a
            field around the obstacles, for instance with weights ``exp(-d / L)``.
        """
        leaf = int(leaf)
        if not 0 <= leaf < self.n_leaves:
            raise IndexError(f"'leaf' must lie in [0, {self.n_leaves}); got {leaf}.")
        a, b = np.searchsorted(self.target, [leaf, leaf + 1])
        return self.source[a:b], self.distance[a:b]

    def save(self, path) -> None:
        """Write the object to ``path`` with :func:`numpy.savez` (no pickle).

        ``".npz"`` is appended when ``path`` is a string without it, as
        :func:`numpy.savez` does.  Read it back with :meth:`load`.
        """
        arrays = {
            name: getattr(self, name)
            for name in _LEAF_ARRAYS + _PAIR_ARRAYS + _LATTICE_ARRAYS
            if getattr(self, name) is not None
        }
        np.savez(
            path,
            format=np.array(_DISTANCES_FORMAT),
            max_distance_m=np.array(self.max_distance_m),
            correction=np.array(self.correction),
            ellipsoid=np.array(self.ellipsoid),
            shortest_path=np.array(self.shortest_path),
            area_weights=np.array(self.area_weights),
            version=np.array(self.version),
            **arrays,
        )

    @classmethod
    def load(cls, path) -> MultiorderDistances:
        """Read a file written by :meth:`save` (never unpickles anything).

        ``ValueError`` when the file is not such an object or lacks an array
        that its settings require.
        """
        if (
            isinstance(path, (str, os.PathLike))
            and not os.path.exists(path)
            and not os.fspath(path).endswith(".npz")
            and os.path.exists(os.fspath(path) + ".npz")
        ):
            path = os.fspath(path) + ".npz"  # save() adds the suffix, so load() does too
        try:
            data = np.load(path, allow_pickle=False)
        except ValueError as error:
            raise ValueError(f"{path!r} is not a saved MultiorderDistances: {error}") from error
        if not isinstance(data, np.lib.npyio.NpzFile):
            raise ValueError(  # noqa: TRY004 - a bad file is a value error
                f"{path!r} is not a saved MultiorderDistances."
            )
        with data:
            scalars = (
                "format",
                "max_distance_m",
                "correction",
                "ellipsoid",
                "shortest_path",
                "area_weights",
                "version",
            )
            missing = [k for k in scalars if k not in data.files]
            if missing:
                raise ValueError(
                    f"{path!r} is not a saved MultiorderDistances " f"(missing {missing})."
                )
            if int(data["format"]) != _DISTANCES_FORMAT:
                raise ValueError(
                    "Unsupported format of a saved MultiorderDistances: "
                    f"{int(data['format'])} (expected {_DISTANCES_FORMAT})."
                )
            correction = str(data["correction"])
            if correction not in _CORRECTIONS:
                raise ValueError(f"Unknown correction {correction!r} in the file.")
            required = _LEAF_ARRAYS + _PAIR_ARRAYS
            if correction == "lattice":
                required = required + _LATTICE_ARRAYS
            missing = [k for k in required if k not in data.files]
            if missing:
                raise ValueError(
                    f"{path!r} lacks the arrays {missing} that a saved "
                    f"MultiorderDistances with correction={correction!r} needs."
                )
            fields = {
                name: (data[name] if name in data.files else None)
                for name in _LEAF_ARRAYS + _PAIR_ARRAYS + _LATTICE_ARRAYS
            }
            if correction != "lattice":
                fields.update({k: None for k in _LATTICE_ARRAYS})
            return cls(
                max_distance_m=float(data["max_distance_m"]),
                correction=correction,
                ellipsoid=str(data["ellipsoid"]),
                shortest_path=str(data["shortest_path"]),
                area_weights=bool(data["area_weights"]),
                version=str(data["version"]),
                **fields,
            )


def _validate_blocked(blocked, n: int) -> np.ndarray:
    if blocked is None:
        return np.zeros(n, bool)
    blocked_mask = np.asarray(blocked)
    if blocked_mask.dtype != np.bool_:
        raise TypeError("'blocked' must be a boolean array.")
    if blocked_mask.shape != (n,):
        raise ValueError("'blocked' must be a boolean array over the leaves.")
    return blocked_mask


def _validate_open_fraction(open_fraction, n: int) -> np.ndarray | None:
    if open_fraction is None:
        return None
    share = np.asarray(open_fraction, dtype=np.float64)
    if share.shape != (n,) or not np.all((share > 0.0) & (share <= 1.0)):
        raise ValueError(
            "'open_fraction' must be a finite array over the leaves with " "values in (0, 1]."
        )
    return share


def multiorder_obstacle_distances(
    levels: np.ndarray | None = None,
    cell_ids: np.ndarray | None = None,
    *,
    zuniq: np.ndarray | None = None,
    max_distance_m: float,
    correction: str = "none",
    blocked: np.ndarray | None = None,
    shortest_path: str = "auto",
    area_weights: bool = True,
    open_fraction: np.ndarray | None = None,
    passages: tuple[np.ndarray, np.ndarray] | None = None,
    ellipsoid: str = "WGS84",
) -> MultiorderDistances:
    """Compute the distances around the obstacles once, up to ``max_distance_m``.

    This is the expensive part of :func:`multiorder_filter_operator`: a
    shortest-path search from every non-blocked leaf.  Do it once for the
    widest kernel and make the operator of every width from the result with
    :func:`multiorder_filter_operator_from_distances`.  The name keeps the
    ``multiorder_`` prefix of the module; "obstacle" because the shortest
    path goes around the places that cannot be crossed.

    Parameters
    ----------
    levels, cell_ids, zuniq
        As in :func:`multiorder_filter_operator`.
    max_distance_m
        Largest distance kept, in metres.  An operator for ``sigma_m`` and
        ``truncate`` needs ``truncate * sigma_m <= max_distance_m``.  The
        cost and the size grow with its square.
    correction, blocked, area_weights, open_fraction, passages, ellipsoid
        As in :func:`multiorder_filter_operator`.  They are fixed here: the
        operators made from the result use them.
    shortest_path
        ``"auto"`` (default): SciPy's Dijkstra when SciPy can be imported,
        the built-in one otherwise.  ``"scipy"`` and ``"builtin"`` choose
        explicitly (``ImportError`` for ``"scipy"`` without SciPy).  They find
        the same paths and the same set of pairs; the distances can differ
        in the last bits (sums made in another order), up to a relative
        ``1e-12`` in the tests.  SciPy was 4 to 5 times faster on the
        measured leaf sets (see the documentation).

    Returns
    -------
    MultiorderDistances
        Read-only; see its description, also for what is kept with
        ``correction="lattice"`` so that cutting down to a smaller radius
        gives exactly the operator of a direct build.  An operator made from it
        follows the order of the leaves given here (see
        :meth:`MultiorderDistances.matches`).
    """
    return _obstacle_distances(
        levels,
        cell_ids,
        zuniq=zuniq,
        max_distance_m=max_distance_m,
        correction=correction,
        blocked=blocked,
        shortest_path=shortest_path,
        area_weights=area_weights,
        open_fraction=open_fraction,
        passages=passages,
        ellipsoid=ellipsoid,
    )


def _obstacle_distances(
    levels,
    cell_ids,
    *,
    zuniq,
    max_distance_m,
    correction,
    blocked,
    shortest_path,
    area_weights,
    open_fraction,
    passages,
    ellipsoid,
) -> MultiorderDistances:
    """Body of :func:`multiorder_obstacle_distances`.

    Called by it and by :func:`multiorder_filter_operator`, one frame below
    each, so that the warning of ``_obstacle_search`` (``warn_stacklevel=4``:
    search, here, public caller, its caller) points at the user's code in both.
    """
    ellipsoid = canonicalize_ellipsoid(ellipsoid)
    shortest_path = _resolve_shortest_path(shortest_path)
    if correction not in _CORRECTIONS:
        raise ValueError(f"'correction' must be one of {_CORRECTIONS}; got {correction!r}.")
    _validate_positive_finite(max_distance_m, name="max_distance_m")
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq)
    n = levels.size
    blocked_mask = _validate_blocked(blocked, n)
    share = _validate_open_fraction(open_fraction, n)
    if passages is not None:
        passages = _validate_passages(passages, n)

    rows, columns, distance, around, free, rim_reach = _obstacle_search(
        levels,
        cell_ids,
        float(max_distance_m),
        correction,
        blocked_mask,
        passages,
        ellipsoid,
        shortest_path,
        warn_stacklevel=4,
    )
    area = 4.0 ** (-levels.astype(np.float64)) if area_weights else np.ones(n)
    if share is not None and area_weights:
        area = area * share
    return MultiorderDistances(
        levels=levels,
        cell_ids=cell_ids,
        target=rows,
        source=columns,
        distance=distance,
        leaf_weight=area,
        blocked=blocked_mask.copy(),
        open_path=around,
        free_path=free,
        rim_reach=rim_reach,
        max_distance_m=float(max_distance_m),
        correction=correction,
        ellipsoid=ellipsoid,
        shortest_path=shortest_path,
        area_weights=bool(area_weights),
        version=_package_version(),
    )


def _pairs_within(distances: MultiorderDistances, radius: float):
    """The pairs of a direct build at ``radius``: ``(target, source, d)``."""
    keep = distances.distance <= radius
    if distances.correction == "lattice":
        reach = distances.rim_reach[distances.target]
        near_hole = reach <= radius * _SEARCH_FACTOR
        limit = np.where(near_hole, radius * _HOLE_SEARCH_FACTOR, radius * _SEARCH_FACTOR)
        keep &= (distances.open_path <= limit) & (distances.free_path <= limit)
    return distances.target[keep], distances.source[keep], distances.distance[keep]


def multiorder_filter_operator_from_distances(
    distances: MultiorderDistances,
    *,
    sigma_m: float,
    truncate: float = 4.0,
    normalization: str = "source",
) -> FilterOperator:
    """Make the Gaussian operator of one width from stored distances.

    The operator is the one :func:`multiorder_filter_operator` builds for the
    same leaves, ``sigma_m``, ``truncate`` and ``normalization`` and the
    settings stored in ``distances`` (``correction``, ``blocked``,
    ``area_weights``, ``open_fraction``, ``passages``, ``ellipsoid`` and
    ``shortest_path``; note that the default ``shortest_path`` is ``"auto"``
    here and ``"builtin"`` in :func:`multiorder_filter_operator`, and the two
    searches may differ in the last bits): the same pairs in the same order, with weights that are bit-identical
    (the same floating-point operations on the same numbers).  That holds
    with holes in the set as well, see :class:`MultiorderDistances`.

    Parameters
    ----------
    distances
        From :func:`multiorder_obstacle_distances` or
        :meth:`MultiorderDistances.load`.
    sigma_m, truncate, normalization
        As in :func:`multiorder_filter_operator`.  ``ValueError`` when
        ``truncate * sigma_m`` exceeds ``distances.max_distance_m``.

    Returns
    -------
    FilterOperator
        Rows and columns follow the order of the leaves that ``distances`` was
        made for (``distances.matches(levels, cell_ids)`` checks a pair of
        arrays against it).  Transpose it with
        :func:`transpose_filter_operator` for a backward pass.
    """
    normalization = _validate_normalization(normalization, _NORMALIZATIONS)
    _validate_positive_finite(sigma_m, name="sigma_m")
    _validate_positive_finite(truncate, name="truncate")
    radius = truncate * sigma_m
    if radius > distances.max_distance_m:
        raise ValueError(
            f"truncate * sigma_m = {radius:g} m exceeds the maximum distance "
            f"of the stored distances ({distances.max_distance_m:g} m); "
            "compute them again with a larger 'max_distance_m'."
        )
    n = distances.n_leaves
    rows_a, columns_a, distance_a = _pairs_within(distances, radius)
    area = distances.leaf_weight
    weights = np.exp(-0.5 * (distance_a / sigma_m) ** 2)
    weights = weights * (area[rows_a] if normalization == "source" else area[columns_a])
    weights = _normalise(weights, rows_a, columns_a, n, n, normalization)
    row_offsets = np.concatenate(
        ([0], np.cumsum(np.bincount(rows_a, minlength=n), dtype=np.int64))
    ).astype(np.int64)
    return FilterOperator(row_offsets, columns_a, weights, n)


def _renamed(new, old, new_name, old_name):
    """The value of a keyword renamed in 2026.12 (``old_name`` -> ``new_name``)."""
    if old is None:
        return new
    if new is not None:
        raise TypeError(f"give '{new_name}' only; '{old_name}' is its former name.")
    warnings.warn(
        f"'{old_name}' is renamed '{new_name}' and will be removed in a future release.",
        DeprecationWarning,
        stacklevel=3,
    )
    return old


def multiorder_filter_operator(
    levels: np.ndarray | None = None,
    cell_ids: np.ndarray | None = None,
    *,
    zuniq: np.ndarray | None = None,
    sigma_m: float,
    truncate: float = 4.0,
    normalization: str = "source",
    correction: str = "none",
    blocked: np.ndarray | None = None,
    shortest_path: str = "builtin",
    area_weights: bool = True,
    open_fraction: np.ndarray | None = None,
    passages: tuple[np.ndarray, np.ndarray] | None = None,
    ellipsoid: str = "WGS84",
    wet_fraction: np.ndarray | None = None,
    water_contacts: tuple[np.ndarray, np.ndarray] | None = None,
) -> FilterOperator:
    """Return a Gaussian filter operator on a mixed-level set of leaves.

    Parameters
    ----------
    levels, cell_ids
        One-dimensional integer arrays: the refinement level of each leaf and
        its NESTED id at that level.  Leaves must not overlap and must be
        2:1 balanced (touching leaves differ by at most one level).  A place
        without a leaf is land.
    zuniq
        The same leaves as ZUNIQ codes (``healpix_geo`` encoding; a
        one-dimensional, unsigned, unique array), instead of ``levels`` and
        ``cell_ids``.  Give exactly one of the two forms (``ValueError``
        otherwise).  The operator is identical for both forms and follows the
        order of the input.
    sigma_m
        Standard deviation of the Gaussian, in metres of distance around
        the obstacles.
    truncate
        The kernel is cut at ``truncate * sigma_m``.
    normalization
        ``"source"`` (default): the weights that leave one leaf sum to one,
        so the total of a signal of masses (one value per leaf, such as a
        probability) is conserved exactly.  The weight to a target leaf is
        proportional to its area.  ``"present"``: the weights that reach one
        leaf sum to one; with ``area_weights`` the source leaves count with
        their area, so a signal of densities is averaged over area.
    correction
        ``"none"`` (default) or ``"lattice"``; see the module description.
        With ``"lattice"`` land must be given as ``blocked`` leaves, not as
        holes in the set.
    blocked
        Optional array of dtype ``bool`` over the leaves (``TypeError``
        otherwise): blocked leaves are land inside the set.  They neither
        receive nor give weight, their row is empty, and the output there
        is 0.
    shortest_path
        ``"builtin"`` (default): the heap Dijkstra of this module, no SciPy.
        ``"scipy"``: ``scipy.sparse.csgraph.dijkstra`` on the same graph,
        imported only then (``ImportError`` if SciPy is missing; the
        ``scipy`` extra installs it).  ``"auto"``: ``"scipy"`` when SciPy can
        be imported, ``"builtin"`` otherwise.  They give the same pairs and
        the same operator to rounding.  The default stays ``"builtin"``, so
        that nothing depends on an optional package unless asked; SciPy was
        4 to 5 times faster on the measured leaf sets.
    area_weights
        Use the area of the leaves (``4**-level``) in the weights.  With
        ``False`` every leaf counts the same, which makes a coarse leaf as
        heavy as a fine one.
    open_fraction
        Optional array over the leaves with the share of each leaf that is
        open (not an obstacle), in ``(0, 1]``; the area weight of a leaf is
        multiplied by it (a leaf that is mostly obstacle, such as a river
        cell in land, counts for the open area it holds).  Validated whenever given, but used only with
        ``area_weights``.
    passages
        Optional ``(first, second)``: two one-dimensional integer arrays of
        equal length, with values in ``[0, n)``, listing pairs of leaves that
        the caller knows to be joined through the open area.  Two leaves touch in the graph
        only when they touch geometrically *and* the pair is listed, and every
        listed pair counts as an edge contact.  A pair that is not a geometric
        contact is ignored with a ``UserWarning``.  Use it when the leaves are
        larger than the open area they hold (a river a few cells wide), where
        two leaves that touch may hold open areas that do not meet.
    ellipsoid
        Ellipsoid of the centres and of the geodesic lengths.
    wet_fraction, water_contacts
        Former names of ``open_fraction`` and ``passages`` (until 2026.12),
        still accepted with a ``DeprecationWarning``.

    Returns
    -------
    FilterOperator
        Rows and columns follow the input order.  Apply with
        :func:`apply_filter_operator`.

    Notes
    -----
    This is :func:`multiorder_obstacle_distances` with
    ``max_distance_m=truncate * sigma_m`` followed by
    :func:`multiorder_filter_operator_from_distances`.  To build operators of
    several widths on one leaf set, call those two directly and search only
    once.
    """
    normalization = _validate_normalization(normalization, _NORMALIZATIONS)
    _validate_positive_finite(sigma_m, name="sigma_m")
    _validate_positive_finite(truncate, name="truncate")
    distances = _obstacle_distances(
        levels,
        cell_ids,
        zuniq=zuniq,
        max_distance_m=truncate * sigma_m,
        correction=correction,
        blocked=blocked,
        shortest_path=shortest_path,
        area_weights=area_weights,
        open_fraction=_renamed(open_fraction, wet_fraction, "open_fraction", "wet_fraction"),
        passages=_renamed(passages, water_contacts, "passages", "water_contacts"),
        ellipsoid=ellipsoid,
    )
    return multiorder_filter_operator_from_distances(
        distances, sigma_m=sigma_m, truncate=truncate, normalization=normalization
    )
