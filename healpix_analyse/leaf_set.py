"""Tools for mixed-level (multi-order) HEALPix leaf sets.

A *leaf set* is a list of cells of different refinement levels that do not
overlap, the leaves of a quad-tree.  It is given either as NESTED
``(levels, cell_ids)`` (two one-dimensional integer arrays) or as ``zuniq``
(``healpix_geo`` ZUNIQ codes: one-dimensional, unsigned, unique).  Every
function here takes exactly one of the two forms and keeps the order of the
caller.

The functions are the checks and the queries that the multi-order filter
(:func:`multiorder_filter_operator`) relies on, made available on their own:
:func:`validate_leaves`, :func:`balance_leaves`, :func:`leaves_containing`,
:func:`leaf_spacing` and :func:`leaf_area`.  The neighbour pairs come from
:func:`leaf_adjacency`.

Lengths are in metres and areas in square metres, on the ``ellipsoid`` given
(``"WGS84"`` by default; ``healpix_geo`` itself defaults to ``"sphere"``).
"""

from __future__ import annotations

import numpy as np
from healpix_geo import nested
from pyproj import Geod

from healpix_analyse._ellipsoid import canonicalize_ellipsoid
from healpix_analyse._neighbourhood import _wgs84_distance
from healpix_analyse._topology import nested_neighbours
from healpix_analyse.components import healpix_cell_area
from healpix_analyse.multiorder_filter import (
    _centres,
    _check_no_overlap,
    _key,
    _leaf_contacts_validated,
    _resolve_leaves,
    _to_zuniq,
)

__all__ = [
    "validate_leaves",
    "balance_leaves",
    "leaves_containing",
    "leaf_spacing",
    "leaf_area",
]

_CONNECTIVITIES = ("edge", "edge_or_vertex")


def validate_leaves(
    levels: np.ndarray | None = None,
    cell_ids: np.ndarray | None = None,
    *,
    zuniq: np.ndarray | None = None,
    balanced: bool = True,
) -> None:
    """Check that a set of leaves is valid input for the multi-order tools.

    Returns ``None`` when the set is valid and raises ``ValueError`` when it
    is not.  The checks, in this order, with the message naming the first
    offending leaves (level, id and position in the input):

    1. shape, integer dtype, levels in ``[0, 29]``, ids in range for their
       level, the set is not empty (and, for ``zuniq``, one-dimensional,
       unsigned and without repeated codes);
    2. no duplicate leaf;
    3. no overlap: no leaf lies inside another one;
    4. 2:1 balance: two leaves that touch differ by at most one level.

    The neighbourhood of check 4 is the one of :func:`leaf_adjacency` and of
    the filter operator: for a leaf of level ``l`` the eight cells of level
    ``l`` around it (sharing an edge or only a corner, ``connectivity=
    "edge_or_vertex"``) are looked up in the set; the leaf touches a leaf two
    or more levels coarser when one of those cells lies inside such a leaf.  A
    finer leaf next to a coarse one is therefore found from the finer side, and
    both an edge and a corner contact count.

    Parameters
    ----------
    levels, cell_ids
        NESTED refinement level and cell id of each leaf.
    zuniq
        The same leaves as ZUNIQ codes, instead of ``levels`` and ``cell_ids``.
    balanced
        ``True`` (default): all four checks.  ``False``: checks 1 to 3 only
        (a set that is not 2:1 balanced is accepted).  The neighbour search of
        check 4 is the expensive part (seconds for hundreds of thousands of
        leaves), so use ``False`` when only duplicates and overlap matter, for
        example for the start leaves of a refinement.

    See Also
    --------
    balance_leaves : makes an unbalanced set valid by splitting leaves.
    """
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq)
    if balanced:
        _leaf_contacts_validated(levels, cell_ids)  # duplicates, overlap, then 2:1 balance
    else:
        _check_no_overlap(levels, cell_ids)


def balance_leaves(
    levels: np.ndarray | None = None,
    cell_ids: np.ndarray | None = None,
    *,
    zuniq: np.ndarray | None = None,
    connectivity: str = "edge_or_vertex",
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Split leaves until the set is 2:1 balanced.

    A leaf that touches a leaf more than one level finer is split into its
    four children, and this is repeated until no such pair is left.  Leaves
    are never merged and the covered area does not change: the result is the
    smallest refinement of the input that is balanced, and a balanced input is
    returned unchanged (apart from the order, see below), so the function is
    idempotent.  Duplicates and overlaps are rejected, as in
    :func:`validate_leaves`.

    Parameters
    ----------
    levels, cell_ids
        NESTED refinement level and cell id of each leaf.
    zuniq
        The same leaves as ZUNIQ codes, instead of ``levels`` and ``cell_ids``.
    connectivity
        ``"edge_or_vertex"`` (default): leaves that touch only at a corner count
        as neighbours, which is what :func:`validate_leaves` and the filter
        operator require.  ``"edge"``: only edge contacts are balanced; the
        result may then still fail :func:`validate_leaves`.

    Returns
    -------
    levels, cell_ids
        ``int64`` arrays, sorted by ZUNIQ code (a space-filling order in which
        the leaves of one coarse cell are contiguous), or, when the input was
        given as ``zuniq``, the sorted ``uint64`` ZUNIQ array.  The order of
        the input is not kept (leaves are added and removed).
    """
    if connectivity not in _CONNECTIVITIES:
        raise ValueError(f"'connectivity' must be one of {_CONNECTIVITIES}; got {connectivity!r}.")
    as_zuniq = zuniq is not None
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq)
    _check_no_overlap(levels, cell_ids)
    while True:
        keys = _key(levels, cell_ids)
        order = np.argsort(keys)
        sorted_keys = keys[order]
        split = np.zeros(levels.size, dtype=bool)
        for level in np.unique(levels):
            level = int(level)
            if level < 2:
                continue
            member = np.flatnonzero(levels == level)
            around = nested_neighbours(cell_ids[member], level, connectivity=connectivity)
            around = around[around >= 0]
            for up in range(2, level + 1):
                ancestor = _key(level - up, around >> (2 * up))
                at = np.minimum(np.searchsorted(sorted_keys, ancestor), sorted_keys.size - 1)
                hit = sorted_keys[at] == ancestor
                split[order[at[hit]]] = True
        if not split.any():
            break
        children = 4 * cell_ids[split][:, None] + np.arange(4, dtype=cell_ids.dtype)
        levels, cell_ids = (
            np.concatenate([levels[~split], np.repeat(levels[split] + 1, 4)]),
            np.concatenate([cell_ids[~split], children.ravel()]),
        )
    code = _to_zuniq(levels, cell_ids)
    order = np.argsort(code)
    if as_zuniq:
        return code[order]
    return levels[order], cell_ids[order]


def leaves_containing(
    lon: np.ndarray,
    lat: np.ndarray,
    levels: np.ndarray | None = None,
    cell_ids: np.ndarray | None = None,
    *,
    zuniq: np.ndarray | None = None,
    ellipsoid: str = "WGS84",
) -> np.ndarray:
    """Find the leaf that contains each point.

    Parameters
    ----------
    lon, lat
        Longitude and geodetic latitude in degrees (arrays of the same shape,
        or scalars).
    levels, cell_ids
        NESTED refinement level and cell id of each leaf.
    zuniq
        The same leaves as ZUNIQ codes, instead of ``levels`` and ``cell_ids``.
    ellipsoid
        Ellipsoid on which the HEALPix grid is defined.

    Returns
    -------
    numpy.ndarray
        ``int64`` array of the shape of ``lon``: the position in the leaf
        arrays of the leaf that contains the point, or ``-1`` when the point is
        in no leaf (or is not finite, or has a latitude beyond ``[-90, 90]``).

    Notes
    -----
    Complexity: for each of the ``K`` distinct levels in the set, one call to
    ``healpix_geo.nested.lonlat_to_healpix`` over the ``P`` points and a binary
    search in the sorted ids of that level, ``O(K * P * log N)`` for ``N`` leaves,
    in numpy and without a Python loop over points or leaves.  The leaves must
    not overlap (use :func:`validate_leaves`; it is not checked here): with an
    overlap the leaf of the finest level that matches is returned.
    """
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq)
    ellipsoid = canonicalize_ellipsoid(ellipsoid)
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    if lon.shape != lat.shape:
        raise ValueError("'lon' and 'lat' must have the same shape.")
    shape = lon.shape
    lon, lat = lon.ravel(), lat.ravel()
    # a latitude beyond the poles is in no leaf (healpix-geo would panic on it)
    finite = np.isfinite(lon) & np.isfinite(lat) & (np.abs(lat) <= 90.0)
    out = np.full(lon.size, -1, dtype=np.int64)
    for level in np.unique(levels):
        level = int(level)
        member = np.flatnonzero(levels == level)
        ordered = np.argsort(cell_ids[member], kind="stable")
        sorted_ids = cell_ids[member][ordered]
        point = np.flatnonzero(finite)
        cell = np.asarray(
            nested.lonlat_to_healpix(lon[point], lat[point], level, ellipsoid=ellipsoid)
        ).astype(np.int64)
        at = np.minimum(np.searchsorted(sorted_ids, cell), sorted_ids.size - 1)
        hit = sorted_ids[at] == cell
        out[point[hit]] = member[ordered[at[hit]]]
    return out.reshape(shape)


def _geodesic_m(lon1, lat1, lon2, lat2, ellipsoid) -> np.ndarray:
    """Geodesic distance in metres between points, on a named ellipsoid."""
    if not isinstance(ellipsoid, str):
        raise TypeError("'ellipsoid' must be a string (for example 'WGS84' or 'sphere').")
    if ellipsoid == "WGS84":
        return _wgs84_distance(lon1, lat1, lon2, lat2)
    try:
        geod = Geod(ellps=ellipsoid)
    except Exception as exc:
        raise ValueError(f"unknown ellipsoid: {ellipsoid!r}") from exc
    return geod.inv(lon1, lat1, lon2, lat2)[2]


def leaf_spacing(
    levels: np.ndarray | None = None,
    cell_ids: np.ndarray | None = None,
    *,
    zuniq: np.ndarray | None = None,
    ellipsoid: str = "WGS84",
) -> np.ndarray:
    """Distance from each leaf centre to the nearest adjacent leaf centre.

    Adjacent means touching by an edge or by a corner, as in
    :func:`leaf_adjacency` (so the set must be valid and 2:1 balanced, see
    :func:`validate_leaves`).  The distance is the geodesic length in metres
    between the two centres (the cell centres of ``healpix_geo``, on
    ``ellipsoid``).

    Caveat: :func:`multiorder_filter_operator` measures the lengths between
    leaf centres on WGS84 whatever its ``ellipsoid`` (only the centres follow
    it), so ``leaf_spacing(...).min()`` is the spacing the filter sees on
    WGS84 only; with ``ellipsoid="sphere"`` the two differ by up to about
    0.5 %.  Making the filter follow ``ellipsoid`` is left to a follow-up.

    On a uniform set of level ``l`` the nearest adjacent centre is an edge
    neighbour, at a distance close to the cell size ``sqrt(area)`` (within
    about 30 % of it, more where HEALPix cells are most sheared, and not equal
    to it); at every leaf it equals the smallest ``healpix_geo`` geodesic
    distance to the eight neighbours of the cell to rounding.

    Parameters
    ----------
    levels, cell_ids
        NESTED refinement level and cell id of each leaf.
    zuniq
        The same leaves as ZUNIQ codes, instead of ``levels`` and ``cell_ids``.
    ellipsoid
        Ellipsoid of the centres and of the geodesics.

    Returns
    -------
    numpy.ndarray
        ``float64`` array in the order of the input; ``inf`` for a leaf that has
        no adjacent leaf.  The smallest spacing of the set, for a guard such as
        "``sigma_m`` below the leaf spacing", is ``leaf_spacing(...).min()``.
    """
    levels, cell_ids = _resolve_leaves(levels, cell_ids, zuniq)
    if not isinstance(ellipsoid, str):
        raise TypeError("'ellipsoid' must be a string (for example 'WGS84' or 'sphere').")
    ellipsoid = canonicalize_ellipsoid(ellipsoid)
    first, second, _ = _leaf_contacts_validated(levels, cell_ids)[:3]
    out = np.full(levels.size, np.inf)
    if first.size == 0:
        return out
    lon, lat = _centres(levels, cell_ids, ellipsoid)
    length = _geodesic_m(lon[first], lat[first], lon[second], lat[second], ellipsoid)
    np.minimum.at(out, first, length)
    np.minimum.at(out, second, length)
    return out


def leaf_area(
    levels: np.ndarray | None = None,
    *,
    zuniq: np.ndarray | None = None,
    ellipsoid: str = "WGS84",
) -> np.ndarray:
    """Area of each leaf in square metres.

    HEALPix cells of one level have equal area: the surface of the ellipsoid
    divided by ``12 * 4**level`` (:func:`healpix_cell_area`).  The area of a
    leaf therefore depends on its level only.

    Parameters
    ----------
    levels
        Refinement level of each leaf (one-dimensional integers in ``[0, 29]``).
    zuniq
        The leaves as ZUNIQ codes, instead of ``levels``.
    ellipsoid
        Ellipsoid whose surface is divided.

    Returns
    -------
    numpy.ndarray
        ``float64`` array in the order of the input.
    """
    if zuniq is not None:
        if levels is not None:
            raise ValueError("Give the leaves either as 'levels' or as 'zuniq', not both.")
        levels, _ = _resolve_leaves(None, None, zuniq)
    else:
        if levels is None:
            raise ValueError("Give the leaves as 'levels' or as 'zuniq'; got neither.")
        levels = np.asarray(levels)
        if levels.ndim != 1 or not np.issubdtype(levels.dtype, np.integer):
            raise ValueError("'levels' must be a one-dimensional integer array.")
        if levels.size and (levels.min() < 0 or levels.max() > 29):
            raise ValueError("Refinement levels must lie between 0 and 29.")
    ellipsoid = canonicalize_ellipsoid(ellipsoid)
    out = np.empty(levels.size)
    for level in np.unique(levels):
        out[levels == level] = healpix_cell_area(int(level), ellipsoid=ellipsoid)
    return out
