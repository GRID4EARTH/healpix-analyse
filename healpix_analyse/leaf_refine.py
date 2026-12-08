"""Leaf-set building: optimal tree, rule-based splitting, forced minimum level.

This is the "leaf-set building" part of the package (it may later move to its
own repository): it depends only on the public leaf-set API
(:func:`~healpix_analyse.leaf_set.validate_leaves`,
:func:`~healpix_analyse.leaf_set.balance_leaves`) and on ``healpix_geo``, and
nothing in it is specific to a field of study.

The caller supplies the information as functions of the cells (``levels``,
``cell_ids`` in NESTED numbering): a *cost* of keeping a cell whole
(:func:`optimal_leaves`) or a *rule* that says which cells must split
(:func:`refine_leaves`).  Both return a set of non-overlapping leaves that is
2:1 balanced (unless asked otherwise), sorted by ZUNIQ code, and given in the
form of the input: NESTED ``(levels, cell_ids)`` or ``zuniq``.

No geometry is used inside: the builders only follow the quad-tree of the
HEALPix numbering (children of ``i`` are ``4 * i + (0..3)``), so there is no
``ellipsoid`` argument.  A cost or a rule that needs positions must use
``healpix_geo`` with the ellipsoid of the caller's grid (``"WGS84"`` for the
project) and lengths in metres.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
from healpix_geo import nested
from healpix_geo import zuniq as zuniq_codes

from healpix_analyse.leaf_set import balance_leaves, validate_leaves

__all__ = ["optimal_leaves", "refine_leaves", "force_cells"]

_CHILDREN = np.arange(4, dtype=np.int64)
_COST_TOLERANCE = 1e-9  # relative to the largest |cost| of a call


def _check_level(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"'{name}' must be an integer; got {value!r}.")
    if not 0 <= value <= 29:
        raise ValueError(f"'{name}' must lie between 0 and 29; got {value}.")
    return int(value)


def _check_levels(min_level, max_level) -> tuple[int, int]:
    min_level = _check_level("min_level", min_level)
    max_level = _check_level("max_level", max_level)
    if max_level < min_level:
        raise ValueError(f"'max_level' ({max_level}) is below 'min_level' ({min_level}).")
    return min_level, max_level


def _to_zuniq(levels: np.ndarray, ids: np.ndarray) -> np.ndarray:
    return np.asarray(nested.to_zuniq(ids.astype(np.uint64), levels.astype(np.uint8)))


def _from_zuniq(code: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ids, depth = zuniq_codes.to_nested(np.asarray(code).astype(np.uint64))
    return np.asarray(depth).astype(np.int64), np.asarray(ids).astype(np.int64)


def _same_level(ids, level: int, what: str, unique: bool = False) -> np.ndarray:
    """Validated int64 ids of cells that all have ``level``: range and uniqueness only.

    With ``unique=True`` repeated ids are merged instead of rejected, and an empty
    set is accepted (a no-op for the caller).
    """
    ids = np.asarray(ids)
    if ids.size == 0 and unique:
        return np.empty(0, dtype=np.int64)  # also ``[]``, whose dtype is float
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError(f"'{what}' must be a one-dimensional integer array of NESTED ids.")
    if unique:
        ids = np.unique(ids)
    validate_leaves(np.full(ids.shape, level, dtype=np.int64), ids, balanced=False)
    return ids.astype(np.int64)


def _warn_outside(forced, covered_levels, covered_ids, what: str, stacklevel: int) -> None:
    """Warn about forced cells that overlap none of the leaves (they have no effect)."""
    if forced.cells.size == 0:
        return
    cl = forced.cell_level
    hit = np.zeros(forced.cells.size, dtype=bool)
    for level in np.unique(covered_levels):
        level = int(level)
        ids = covered_ids[covered_levels == level]
        if level <= cl:
            hit |= np.isin(forced.cells >> (2 * (cl - level)), ids)
        else:
            hit |= np.isin(forced.cells, np.unique(ids >> (2 * (level - cl))))
    if not hit.all():
        warnings.warn(
            f"{int((~hit).sum())} of the {forced.cells.size} forced 'cells' lie outside the "
            f"{what} and have no effect.",
            UserWarning,
            stacklevel=stacklevel,
        )


def _region_cells(region, region_zuniq, min_level) -> tuple[np.ndarray, bool]:
    """Sorted unique NESTED ids at ``min_level`` and whether the input was ZUNIQ."""
    if (region is None) == (region_zuniq is None):
        raise ValueError("Give the region either as 'region' (NESTED ids) or as 'region_zuniq'.")
    if region_zuniq is not None:
        validate_leaves(zuniq=region_zuniq, balanced=False)
        levels, ids = _from_zuniq(region_zuniq)
        wrong = np.flatnonzero(levels != min_level)
        if wrong.size:
            k = int(wrong[0])
            raise ValueError(
                f"'region_zuniq' must hold cells of level min_level={min_level}; the code at "
                f"position {k} is a cell of level {int(levels[k])}."
            )
        return np.sort(ids), True
    return np.sort(_same_level(region, min_level, "region")), False


class _Force:
    """Cells (at ``cell_level``) whose neighbourhood must be at ``level`` or finer."""

    def __init__(self, force, max_level: int):
        try:
            cells, cell_level, level = force
        except (TypeError, ValueError):
            raise TypeError("'force' must be a tuple (cells, cell_level, level).") from None
        cell_level = _check_level("cell_level", cell_level)
        level = _check_level("level", level)
        if level > max_level:
            raise ValueError(f"The forced level ({level}) is above 'max_level' ({max_level}).")
        self.cells = _same_level(cells, cell_level, "cells", unique=True)
        self.cell_level = cell_level
        self.level = level

    def mask(self, level: int, ids: np.ndarray) -> np.ndarray:
        """True for the cells of ``level`` (< forced level) that overlap a forced cell."""
        if level >= self.level:
            return np.zeros(ids.size, dtype=bool)
        if level <= self.cell_level:
            return np.isin(ids, np.unique(self.cells >> (2 * (self.cell_level - level))))
        return np.isin(ids >> (2 * (level - self.cell_level)), self.cells)


def _evaluate_cost(cost, level: int, ids: np.ndarray, chunk_size: int) -> np.ndarray:
    out = np.empty(ids.size, dtype=np.float64)
    for start in range(0, ids.size, chunk_size):
        part = ids[start : start + chunk_size]
        value = np.asarray(cost(np.full(part.size, level, dtype=np.int64), part), dtype=np.float64)
        if value.shape != part.shape:
            raise ValueError(
                f"'cost' must return one value per cell: got shape {value.shape} for "
                f"{part.size} cells of level {level}."
            )
        finite = np.isfinite(value)
        if finite.any():
            # rounding noise of variance / SSE formulas: -tol <= value < 0 is a zero
            tol = _COST_TOLERANCE * np.max(np.abs(value[finite]))
            value = np.where((value < 0) & (value >= -tol), 0.0, value)
        bad = ~(value >= 0) | ~finite
        if bad.any():
            k = int(np.argmax(bad))
            raise ValueError(
                f"'cost' must be finite and not negative: got {value[k]} for the cell of "
                f"level {level} with id {int(part[k])}."
            )
        out[start : start + part.size] = value
    return out


def _finish(levels, ids, as_zuniq: bool, balance: bool):
    code = _to_zuniq(levels, ids)
    if balance:
        code = balance_leaves(zuniq=code)  # sorted by zuniq
    else:
        code = np.sort(code)
    return code if as_zuniq else _from_zuniq(code)


def optimal_leaves(
    cost: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    region: np.ndarray | None = None,
    region_zuniq: np.ndarray | None = None,
    min_level: int,
    max_level: int,
    penalty: float,
    can_split: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    force: tuple | None = None,
    balance: bool = True,
    chunk_size: int = 1 << 20,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Optimal quad-tree: the leaves that minimise ``sum(cost) + penalty * n_leaves``.

    Each cell of the tree either stays a leaf, at the price ``cost(cell)``, or
    splits into its four children, each solved the same way.  Dynamic
    programming (bottom-up) finds the tree of minimal total price, where every
    leaf also costs ``penalty``: a larger ``penalty`` gives fewer, coarser
    leaves (the number of leaves is non-increasing in ``penalty``).  A cell is
    kept whole when it ties with its split (the coarser tree wins).

    Parameters
    ----------
    cost
        ``cost(levels, cell_ids) -> array``: the cost of keeping each cell as a
        leaf (for example the squared error of a field inside it).  ``levels``
        and ``cell_ids`` are ``int64`` arrays of the same length (all of one
        level in a call); the result is a ``float64``-convertible array of the
        same length, **finite and not negative**, and **extensive**: it adds up
        over area, as a sum of squared errors does (SSE = variance of the field
        in the cell times its number of sub-cells), so that a cell is worth
        splitting when its children's costs sum to less than its own.  A
        variance or a mean error does not add up and the DP then splits far too
        little.
        Rounding noise is tolerated: a value in ``[-1e-9 * max|cost|, 0)`` (of
        one call) is taken as 0; clearly negative values raise.  It must depend
        only on the cell.
    region, region_zuniq
        The starting cells, all of level ``min_level``: NESTED ids (one-dimensional
        integers, no duplicate), or ZUNIQ codes.  Give exactly one.
    min_level, max_level
        Coarsest and finest level of the leaves (``0 <= min_level <= max_level
        <= 29``).  Leaves lie between the two.
    penalty
        Price of one leaf, in the unit of ``cost`` (finite, ``>= 0``).
    can_split
        Optional ``can_split(levels, cell_ids) -> bool array``, asked, in one
        call per level, for every cell with ``cost > 3 * penalty`` (not
        chunked; forced cells are never asked: they always split).  ``False`` keeps the cell as a leaf and its descendants are
        never evaluated.  Use it to bound the
        work, for example "this cell holds no data finer than level 12".
    force
        Optional ``(cells, cell_level, level)``: every leaf that overlaps one
        of ``cells`` (NESTED ids of level ``cell_level``) has level ``>= level``
        (for example cells known to be water; an empty ``cells`` is a no-op).
        Forced cells are split whatever
        ``cost`` and ``can_split`` say, and need ``level <= max_level``.
    balance
        Return a 2:1 balanced set (:func:`balance_leaves`, default).  Balancing
        splits leaves, so the total price is then no longer the minimum.  With
        ``False`` the DP optimum is returned as it is.
    chunk_size
        Largest number of cells passed to ``cost`` in one call.

    Returns
    -------
    levels, cell_ids
        ``int64`` arrays sorted by ZUNIQ code, or the sorted ``uint64`` ZUNIQ
        array when ``region_zuniq`` was given.

    Notes
    -----
    The work is limited to the cells that can matter.  Because every leaf of a
    split costs at least ``penalty`` and the cost is not negative, a split has
    a price of at least ``4 * penalty``, against ``cost + penalty`` for the
    whole cell: a cell with ``cost <= 3 * penalty`` is a leaf, whatever its
    descendants, and they are not evaluated.  This is exact (up to the
    floating-point rounding of ``3 * penalty``, not an approximation) and is
    applied top-down, level by level, together with ``can_split``.  ``cost``
    is therefore called once for every cell of the *candidate tree* ``N``
    (except forced cells coarser than their forced level, which split anyway; not
    for all ``n_region * (4**(L + 1) - 1) / 3`` cells of the full tree, with
    ``L = max_level - min_level``), in chunks of ``chunk_size``.  Time is
    ``O(N)`` numpy operations plus the ``cost`` calls, and memory about 35
    bytes per candidate cell (measured peak 33 to 36; ids, cost, flags, best
    price, all levels kept at once).  The worst case (all costs large,
    ``penalty`` tiny, no ``can_split``) is the full tree: 247 level-8 cells
    down to level 15 are 5.4 million cells, 0.2 s and about 200 MB for the DP.
    With ``balance=True`` the balancing can dominate time and memory beyond
    about 1e5 leaves (on a noise cost over 247 level-8 cells down to level 15 the DP
    took 0.4 s and the whole call, with balancing, 11 s); a faster balance is
    a follow-up.

    See Also
    --------
    refine_leaves : rule-based splitting.
    force_cells : keep given cells at a minimum level in an existing set.
    """
    min_level, max_level = _check_levels(min_level, max_level)
    penalty = float(penalty)
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError(f"'penalty' must be finite and not negative; got {penalty}.")
    if not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1:
        raise ValueError("'chunk_size' must be a positive integer.")
    cur, as_zuniq = _region_cells(region, region_zuniq, min_level)
    forced = _Force(force, max_level) if force is not None else None
    if forced is not None:
        _warn_outside(forced, np.full(cur.size, min_level, dtype=np.int64), cur, "region", 3)

    ids_by_level, cost_by_level, expand_by_level = [], [], []
    for level in range(min_level, max_level + 1):
        fm = forced.mask(level, cur) if forced is not None else np.zeros(cur.size, dtype=bool)
        c = np.full(cur.size, np.inf)
        free = ~fm
        c[free] = _evaluate_cost(cost, level, cur[free], chunk_size)
        expand = (c > 3.0 * penalty) & ~fm if level < max_level else np.zeros(cur.size, dtype=bool)
        if can_split is not None and expand.any():
            at = np.flatnonzero(expand)
            answer = np.asarray(
                can_split(np.full(at.size, level, dtype=np.int64), cur[at]), dtype=bool
            )
            if answer.shape != at.shape:
                raise ValueError(
                    f"'can_split' must return one boolean per cell: got shape {answer.shape} "
                    f"for {at.size} cells of level {level}."
                )
            expand[at] = answer
        expand |= fm
        ids_by_level.append(cur)
        cost_by_level.append(c)
        expand_by_level.append(expand)
        cur = (4 * cur[expand][:, None] + _CHILDREN).ravel()

    # bottom-up: best price of the subtree of every candidate cell
    split_by_level = [None] * len(ids_by_level)
    best_below = None
    for k in range(len(ids_by_level) - 1, -1, -1):
        leaf_price = cost_by_level[k] + penalty
        best = leaf_price.copy()
        split = np.zeros(leaf_price.size, dtype=bool)
        expand = expand_by_level[k]
        if expand.any():
            subtree = best_below.reshape(-1, 4).sum(axis=1)
            split[expand] = subtree < leaf_price[expand]
            best[expand] = np.minimum(leaf_price[expand], subtree)
        split_by_level[k] = split
        best_below = best

    # top-down: the leaves
    out_levels, out_ids = [], []
    reach = np.ones(ids_by_level[0].size, dtype=bool)
    for k, level in enumerate(range(min_level, max_level + 1)):
        leaf = reach & ~split_by_level[k]
        out_levels.append(np.full(int(leaf.sum()), level, dtype=np.int64))
        out_ids.append(ids_by_level[k][leaf])
        reach = np.repeat((reach & split_by_level[k])[expand_by_level[k]], 4)
    return _finish(np.concatenate(out_levels), np.concatenate(out_ids), as_zuniq, balance)


def refine_leaves(
    levels: np.ndarray | None = None,
    cell_ids: np.ndarray | None = None,
    *,
    zuniq: np.ndarray | None = None,
    split: Callable[[np.ndarray, np.ndarray], np.ndarray],
    max_level: int,
    force: tuple | None = None,
    balance: bool = True,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Split the leaves selected by a rule, repeatedly, down to ``max_level``.

    ``split(levels, cell_ids) -> bool array`` is asked about the leaves; those
    for which it answers ``True`` are replaced by their four children, which
    are asked in turn, until no leaf splits or the leaf is at ``max_level``.
    Use it for rules such as "touching the coast", "intersecting this polygon"
    or "inside these boxes".

    Parameters
    ----------
    levels, cell_ids
        NESTED refinement level and cell id of the starting leaves (not
        overlapping; they need not be balanced).
    zuniq
        The same leaves as ZUNIQ codes.
    split
        The rule.  It is called with ``int64`` arrays of the same length, **all
        of one level in a call** (``levels`` is constant), and returns one
        boolean per cell.  It must depend only on the cell, because
        a leaf that did not split is not asked again.
    max_level
        Leaves of this level or finer are never split (``<= 29``).
    force
        Optional ``(cells, cell_level, level)``: leaves that overlap one of
        ``cells`` (NESTED ids of level ``cell_level``) are also split until
        their level is ``>= level`` (``level <= max_level``).
    balance
        Return a 2:1 balanced set (:func:`balance_leaves`, default).

    Returns
    -------
    levels, cell_ids
        ``int64`` arrays sorted by ZUNIQ code, or the sorted ``uint64`` ZUNIQ
        array when the input was given as ``zuniq``.  The covered area is that
        of the input.

    Notes
    -----
    The rule is evaluated once per leaf created, in exactly one call per level
    (levels in increasing order, each call holding the start leaves of that
    level and the children split from the level above), so a rule written for one
    level at a time is correct on a mixed-level start set and the result does
    not depend on the order of the input.  The input is checked for duplicates
    and overlap (``validate_leaves(balanced=False)``), not for 2:1 balance.
    Forced cells that overlap none of the leaves raise a ``UserWarning``.
    """
    return _refine(levels, cell_ids, zuniq, split, max_level, force, balance, 4)


def _refine(levels, cell_ids, zuniq, split, max_level, force, balance, stacklevel):
    _check_level("max_level", max_level)
    as_zuniq = zuniq is not None
    validate_leaves(levels, cell_ids, zuniq=zuniq, balanced=False)  # ranges, duplicates, overlap
    if as_zuniq:
        levels, ids = _from_zuniq(zuniq)
    else:
        levels, ids = np.asarray(levels).astype(np.int64), np.asarray(cell_ids).astype(np.int64)
    forced = _Force(force, max_level) if force is not None else None
    if forced is not None:
        _warn_outside(forced, levels, ids, "leaves", stacklevel)
    done_levels, done_ids = [], []
    carry = np.empty(0, dtype=np.int64)  # children of the leaves split at the level above
    for level in range(int(levels.min()), 30):
        cur = np.concatenate([ids[levels == level], carry])
        carry = np.empty(0, dtype=np.int64)
        if cur.size == 0:
            if level >= max_level and not np.any(levels > level):
                break
            continue
        want = np.zeros(cur.size, dtype=bool)
        if level < max_level:
            # one call per level for the whole refinement, as in optimal_leaves
            answer = np.asarray(split(np.full(cur.size, level, dtype=np.int64), cur), dtype=bool)
            if answer.shape != cur.shape:
                raise ValueError(
                    f"'split' must return one boolean per cell: got shape {answer.shape} "
                    f"for {cur.size} cells of level {level}."
                )
            want = answer.copy()
            if forced is not None:
                want |= forced.mask(level, cur)
        done_levels.append(np.full(int((~want).sum()), level, dtype=np.int64))
        done_ids.append(cur[~want])
        carry = (4 * cur[want][:, None] + _CHILDREN).ravel()
    return _finish(np.concatenate(done_levels), np.concatenate(done_ids), as_zuniq, balance)


def force_cells(
    levels: np.ndarray | None = None,
    cell_ids: np.ndarray | None = None,
    *,
    zuniq: np.ndarray | None = None,
    cells: np.ndarray,
    cell_level: int,
    level: int,
    balance: bool = True,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Make every leaf that overlaps the given cells at least ``level`` fine.

    A leaf coarser than ``level`` that contains, or lies inside, one of
    ``cells`` is split (down the branches that overlap them only; the other
    children stay as coarse as they were) until it reaches ``level``.  Leaves
    already at ``level`` or finer are not touched.

    Parameters
    ----------
    levels, cell_ids, zuniq
        The leaves, as in :func:`refine_leaves`.
    cells
        NESTED ids of the cells to keep fine, all of level ``cell_level`` (for
        example the cells known to be water).
    cell_level
        Level of ``cells``.
    level
        Minimum level of the leaves that overlap ``cells`` (``<= 29``).
    balance
        Return a 2:1 balanced set (default).

    Returns
    -------
    levels, cell_ids
        As :func:`refine_leaves`.
    """
    return _refine(
        levels,
        cell_ids,
        zuniq,
        lambda lv, ci: np.zeros(ci.size, dtype=bool),
        level,
        (cells, cell_level, level),
        balance,
        4,
    )
