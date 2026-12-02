"""Leaf sets and brute-force references shared by the multi-order tests.

Scenes are drawn on real HEALPix cells around lon 10, lat 45: a patch of
level-8 cells of which the half with ``u > 0`` (``u`` in level-8 cells, east
of the centre) is split once into level-9 children.  The reference does not
use the library's neighbour search (see ``test_multiorder_filter.py``).
"""

from __future__ import annotations

import heapq

import numpy as np
from healpix_geo import nested
from pyproj import Geod

from healpix_analyse.radial_filter import _cell_size_m

_WGS84 = Geod(ellps="WGS84")
LEVEL = 8
CELL = _cell_size_m(LEVEL)
EARTH = 6_371_007.1809


def _patch(k: int) -> np.ndarray:
    centre = np.asarray(
        nested.lonlat_to_healpix(
            np.array([10.0]), np.array([45.0]), LEVEL, ellipsoid="WGS84"
        ),
        dtype=np.uint64,
    )
    ring = np.asarray(nested.kth_neighbourhood(centre, LEVEL, k))[0]
    return ring[ring >= 0].astype(np.int64)


def _plane(levels, ids):
    """Tangent-plane coordinates of the centres, in level-8 cells."""
    lon = np.empty(ids.size)
    lat = np.empty(ids.size)
    for level in np.unique(levels):
        m = levels == level
        x, y = nested.healpix_to_lonlat(ids[m], int(level), ellipsoid="WGS84")
        lon[m], lat[m] = np.asarray(x), np.asarray(y)
    u = np.radians(lon - 10.0) * np.cos(np.radians(45.0)) * EARTH / CELL
    v = np.radians(lat - 45.0) * EARTH / CELL
    return u, v


def _mixed(k: int = 10):
    base = _patch(k)
    levels = np.full(base.size, LEVEL)
    u, _ = _plane(levels, base)
    split = u > 0
    children = (base[split, None] * 4 + np.arange(4)).ravel()
    ids = np.concatenate((base[~split], children))
    lev = np.concatenate(
        (np.full((~split).sum(), LEVEL), np.full(children.size, LEVEL + 1))
    )
    return lev, ids


def _uniform(k: int = 10):
    ids = _patch(k)
    return np.full(ids.size, LEVEL), ids


def _dense(op):
    n = op.n_columns
    rows = np.repeat(np.arange(op.row_offsets.size - 1), np.diff(op.row_offsets))
    matrix = np.zeros((op.row_offsets.size - 1, n))
    np.add.at(matrix, (rows, op.column_indices), op.weights)
    return matrix


def _reference_pairs(levels, ids):
    """Touching leaves by level-9 descendants: ``{(a, b): is_edge}``."""
    top = int(levels.max())
    owner = {}
    for i, (level, cell) in enumerate(zip(levels.tolist(), ids.tolist())):
        step = 4 ** (top - level)
        for d in range(cell * step, (cell + 1) * step):
            owner[d] = i
    desc = np.array(sorted(owner), dtype=np.int64)
    allneigh = np.asarray(nested.neighbours(desc, top, connectivity="all"))
    edgeneigh = np.asarray(nested.neighbours(desc, top, connectivity="edge"))
    pairs = {}
    for d, row, erow in zip(desc.tolist(), allneigh, edgeneigh):
        a = owner[d]
        edge_set = {int(c) for c in erow if c >= 0}
        for c in row:
            c = int(c)
            if c < 0 or c not in owner or owner[c] == a:
                continue
            key = tuple(sorted((a, owner[c])))
            pairs[key] = pairs.get(key, False) or (c in edge_set)
    return pairs


def _reference_graph(levels, ids, blocked, corner_rule=True):
    """Adjacency lists ``[(neighbour, length_m), ...]`` through water."""
    n = ids.size
    pairs = _reference_pairs(levels, ids)
    lon = np.empty(n)
    lat = np.empty(n)
    for level in np.unique(levels):
        m = levels == level
        x, y = nested.healpix_to_lonlat(ids[m], int(level), ellipsoid="WGS84")
        lon[m], lat[m] = np.asarray(x), np.asarray(y)
    touching = [set() for _ in range(n)]
    for (a, b) in pairs:
        if not blocked[a] and not blocked[b]:
            touching[a].add(b)
            touching[b].add(a)
    adjacency = [[] for _ in range(n)]
    for (a, b), is_edge in pairs.items():
        if blocked[a] or blocked[b]:
            continue
        if corner_rule and not is_edge and not (touching[a] & touching[b]):
            continue
        length = _WGS84.inv(lon[a], lat[a], lon[b], lat[b])[2]
        adjacency[a].append((b, length))
        adjacency[b].append((a, length))
    return adjacency


def _reference_distance(adjacency, source):
    """Unbounded Dijkstra distance (m) from ``source`` through water."""
    n = len(adjacency)
    best = np.full(n, np.inf)
    best[source] = 0.0
    heap = [(0.0, source)]
    while heap:
        d, a = heapq.heappop(heap)
        if d > best[a]:
            continue
        for b, length in adjacency[a]:
            if d + length < best[b]:
                best[b] = d + length
                heapq.heappush(heap, (d + length, b))
    return best


def _wall_scene(k, half_length):
    """One level, a wall of absent leaves (``|u| <= 0.6``, ``|v| <= half_length``)
    and a small blocked patch at ``u = 6``."""
    levels, ids = _uniform(k)
    u, v = _plane(levels, ids)
    keep = ~((np.abs(u) <= 0.6) & (np.abs(v) <= half_length))
    levels, ids, u, v = levels[keep], ids[keep], u[keep], v[keep]
    blocked = (np.abs(u - 6.0) <= 0.6) & (np.abs(v) <= 1.0)
    return levels, ids, u, v, blocked
