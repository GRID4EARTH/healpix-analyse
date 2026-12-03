"""Tests of the leaf-set builders: optimal_leaves, refine_leaves, force_cells.

The optimal tree is checked against a brute-force enumeration of every tree on
a tiny region (levels ``min .. min + 2``: 17 trees per root cell).  Costs are
synthetic fields on real cells around lon 10, lat 45: a smooth slope plus a
sharp step, sampled on the level-``max`` descendants through ``healpix_geo``
(WGS84).  The builders themselves use no geometry.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from healpix_geo import nested

from healpix_analyse import (
    balance_leaves,
    force_cells,
    optimal_leaves,
    refine_leaves,
    validate_leaves,
)

MIN = 8
ELL = "WGS84"


def _to_zuniq(levels, ids):
    return np.asarray(nested.to_zuniq(ids.astype(np.uint64), levels.astype(np.uint8)))


def _roots(n=2, level=MIN):
    """``n`` (< 9) adjacent real cells around lon 10, lat 45, sorted."""
    lon, lat = np.array([10.0]), np.array([45.0])
    centre = np.asarray(nested.lonlat_to_healpix(lon, lat, level, ellipsoid=ELL), dtype=np.uint64)
    around = np.asarray(nested.neighbours(centre, level))[0]
    return np.sort(np.concatenate([centre, around[around >= 0]]))[:n].astype(np.int64)


def _field(lon, lat):
    """Smooth slope in longitude plus a sharp step across a meridian."""
    return 40.0 * (lon - 10.0) + 25.0 * (lon > 10.0 + 0.05)


def _depth_cost(max_level):
    """Squared error about the mean of the field sampled on the level-max descendants."""

    def cost(levels, ids):
        level = int(levels[0])
        k = max_level - level
        sub = (4**k) * ids[:, None] + np.arange(4**k)[None, :]
        lon, lat = nested.healpix_to_lonlat(sub.ravel().astype(np.uint64), max_level, ellipsoid=ELL)
        d = _field(np.asarray(lon), np.asarray(lat)).reshape(sub.shape)
        return ((d - d.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)

    return cost


def _dict_cost(seed, max_level, roots):
    """Random cost per cell, fixed by (level, id) (continuous values: no ties)."""
    rng = np.random.default_rng(seed)
    table = {}

    def cost(levels, ids):
        out = np.empty(ids.size)
        for i, (lv, c) in enumerate(zip(levels.tolist(), ids.tolist())):
            if (lv, c) not in table:
                table[(lv, c)] = rng.uniform(0, 1) * 8.0 * 0.2 ** (lv - MIN)
            out[i] = table[(lv, c)]
        return out

    return cost, table


def _brute(cost, root, level, max_level, penalty):
    """(price, leaves) of the best tree below a cell, by enumeration."""
    own = float(cost(np.array([level]), np.array([root]))[0]) + penalty
    if level == max_level:
        return own, [(level, root)]
    parts = [_brute(cost, 4 * root + j, level + 1, max_level, penalty) for j in range(4)]
    price = sum(p for p, _ in parts)
    if price < own:
        return price, [x for _, leaves in parts for x in leaves]
    return own, [(level, root)]


def _enumerate_all(cost, root, level, max_level, penalty):
    """Every tree below a cell as (price, leaves): independent of _brute."""
    own = float(cost(np.array([level]), np.array([root]))[0]) + penalty
    out = [(own, [(level, root)])]
    if level < max_level:
        subs = [_enumerate_all(cost, 4 * root + j, level + 1, max_level, penalty) for j in range(4)]
        for combo in itertools.product(*subs):
            out.append((sum(p for p, _ in combo), [x for _, lv in combo for x in lv]))
    return out


def _pairs(levels, ids):
    return sorted(zip(levels.tolist(), ids.tolist()))


# --------------------------------------------------------------------------- optimal_leaves
@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("penalty", [0.0, 0.05, 0.3, 1.0, 2.5, 50.0])
def test_optimal_matches_brute_force(seed, penalty):
    roots = _roots(2)
    cost, _ = _dict_cost(seed, MIN + 2, roots)
    lv, ids = optimal_leaves(
        cost, region=roots, min_level=MIN, max_level=MIN + 2, penalty=penalty, balance=False
    )
    # the exhaustive minimum over all 17 trees of each root (independent enumeration)
    best = 0.0
    for r in roots:
        best += min(p for p, _ in _enumerate_all(cost, int(r), MIN, MIN + 2, penalty))
    got = float(sum(cost(np.array([a]), np.array([b]))[0] + penalty for a, b in zip(lv, ids)))
    assert got == pytest.approx(best, rel=1e-12, abs=1e-12)
    expected = sorted(x for r in roots for x in _brute(cost, int(r), MIN, MIN + 2, penalty)[1])
    assert _pairs(lv, ids) == expected
    assert np.all(np.diff(_to_zuniq(lv, ids).astype(np.float64)) > 0)  # sorted by zuniq


def test_brute_force_cases_are_not_trivial():
    """The random costs give trees with several shapes (else the comparison proves little)."""
    roots = _roots(2)
    shapes = set()
    for seed in range(8):
        cost, _ = _dict_cost(seed, MIN + 2, roots)
        for penalty in (0.0, 0.05, 0.3, 1.0, 2.5):
            lv, _ = optimal_leaves(
                cost, region=roots, min_level=MIN, max_level=MIN + 2, penalty=penalty, balance=False
            )
            shapes.add(tuple(np.bincount(lv - MIN, minlength=3)))
    assert len(shapes) >= 8
    assert any(s[0] and s[1] and s[2] for s in shapes)  # all three levels present together


def test_pruning_is_exact_and_saves_evaluations():
    roots = _roots(2)
    calls = []

    def counted(cost):
        def f(levels, ids):
            calls.append(ids.size)
            return cost(levels, ids)

        return f

    cost = _depth_cost(MIN + 4)
    penalty = 30.0
    pruned = optimal_leaves(
        counted(cost),
        region=roots,
        min_level=MIN,
        max_level=MIN + 4,
        penalty=penalty,
        balance=False,
    )
    n_pruned = sum(calls)
    # reference: brute-force DP on the full tree with no pruning at all
    full = sorted(x for r in roots for x in _brute(cost, int(r), MIN, MIN + 4, penalty)[1])
    assert _pairs(*pruned) == full
    assert n_pruned < roots.size * sum(4**k for k in range(5))


def test_leaf_count_monotone_in_penalty():
    roots = _roots(2)
    cost = _depth_cost(MIN + 4)
    counts = []
    for penalty in [0.0, 1e-3, 0.1, 1.0, 10.0, 100.0, 1e3, 1e5, 1e9]:
        lv, _ = optimal_leaves(
            cost, region=roots, min_level=MIN, max_level=MIN + 4, penalty=penalty, balance=False
        )
        counts.append(lv.size)
    assert counts == sorted(counts, reverse=True)
    assert counts[0] > counts[-1]
    assert counts[-1] == roots.size  # huge penalty: the region cells themselves
    assert counts[0] <= roots.size * 4**4


def test_step_is_refined_slope_is_not():
    roots = _roots(2)
    lv, ids = optimal_leaves(
        _depth_cost(MIN + 4), region=roots, min_level=MIN, max_level=MIN + 4, penalty=5.0
    )
    centres = [
        np.asarray(
            nested.healpix_to_lonlat(ids[lv == k].astype(np.uint64), int(k), ellipsoid=ELL)[0]
        )
        for k in np.unique(lv)
    ]
    # the finest leaves are the ones that straddle the step at lon = 10.05
    fine = np.concatenate([c for c, k in zip(centres, np.unique(lv)) if k == lv.max()])
    assert np.all(np.abs(fine - 10.05) < 0.3)
    assert np.unique(lv).size >= 3


def test_balanced_by_default_and_zuniq_form():
    roots = _roots(2)
    cost = _depth_cost(MIN + 4)
    lv, ids = optimal_leaves(cost, region=roots, min_level=MIN, max_level=MIN + 4, penalty=5.0)
    validate_leaves(lv, ids)
    raw = optimal_leaves(
        cost, region=roots, min_level=MIN, max_level=MIN + 4, penalty=5.0, balance=False
    )
    assert _pairs(lv, ids) == _pairs(*balance_leaves(*raw))
    code = optimal_leaves(
        cost,
        region_zuniq=_to_zuniq(np.full(roots.size, MIN), roots),
        min_level=MIN,
        max_level=MIN + 4,
        penalty=5.0,
    )
    assert code.dtype == np.uint64
    assert np.array_equal(code, _to_zuniq(lv, ids))
    assert np.all(np.diff(code.astype(np.float64)) > 0)


def test_zuniq_form_without_balance():
    roots = _roots(2)
    cost = _depth_cost(MIN + 3)
    kw = dict(min_level=MIN, max_level=MIN + 3, penalty=5.0, balance=False)
    code = optimal_leaves(cost, region_zuniq=_to_zuniq(np.full(roots.size, MIN), roots), **kw)
    lv, ids = optimal_leaves(cost, region=roots, **kw)
    assert code.dtype == np.uint64 and np.array_equal(code, _to_zuniq(lv, ids))


def test_can_split_stops_the_descent():
    roots = _roots(2)
    seen = []

    def can_split(levels, ids):
        seen.append(int(levels[0]))
        return levels < MIN + 1

    lv, ids = optimal_leaves(
        _depth_cost(MIN + 4),
        region=roots,
        min_level=MIN,
        max_level=MIN + 4,
        penalty=0.0,
        can_split=can_split,
        balance=False,
    )
    assert lv.max() == MIN + 1
    assert max(seen) == MIN + 1


def test_forced_cells_in_optimal():
    roots = _roots(2)
    # a huge penalty would give the region cells; force one point's neighbourhood finer
    target = int(roots[0]) * 4**3 + 5  # a level-11 cell inside roots[0]
    lv, ids = optimal_leaves(
        lambda l, i: np.zeros(i.size),
        region=roots,
        min_level=MIN,
        max_level=MIN + 4,
        penalty=1.0,
        force=(np.array([target]), MIN + 3, MIN + 3),
        balance=False,
    )
    hit = (lv >= MIN) & ((ids >> (2 * (lv - MIN - 3))).clip(0) == target) & (lv >= MIN + 3)
    assert hit.sum() == 1 and lv[hit][0] == MIN + 3
    # the second root and the other branches stay coarse
    assert np.any(lv == MIN)
    # forced cell with a high cost elsewhere is still exact: area covered is the region
    assert np.sum(4.0 ** (-(lv - MIN).astype(float))) == pytest.approx(roots.size)


def _parent_child_cost(parent_cost, child_cost, calls=None):
    def cost(levels, ids):
        if calls is not None:
            calls.append((int(levels[0]), ids.size))
        return np.full(ids.size, parent_cost if levels[0] == MIN else child_cost)

    return cost


def test_tie_keeps_the_coarse_cell():
    # leaf price 3.5 + 1 = 4.5; split price 4 * (0.125 + 1) = 4.5: tie -> leaf
    roots = _roots(2)
    kw = dict(region=roots, min_level=MIN, max_level=MIN + 1, penalty=1.0, balance=False)
    lv, _ = optimal_leaves(_parent_child_cost(3.5, 0.125), **kw)
    assert np.all(lv == MIN)
    # just above the tie the split wins
    lv, _ = optimal_leaves(_parent_child_cost(3.5001, 0.125), **kw)
    assert np.all(lv == MIN + 1) and lv.size == 4 * roots.size


def test_pruning_threshold_is_three_penalties():
    roots = _roots(2)
    kw = dict(region=roots, min_level=MIN, max_level=MIN + 1, penalty=1.0, balance=False)
    calls = []
    optimal_leaves(_parent_child_cost(3.0, 0.0, calls), **kw)
    assert calls == [(MIN, roots.size)]  # cost <= 3 * penalty: children never evaluated
    calls.clear()
    optimal_leaves(_parent_child_cost(3.5, 0.0, calls), **kw)
    assert calls == [(MIN, roots.size), (MIN + 1, 4 * roots.size)]


def test_forced_cells_win_over_can_split():
    roots = _roots(2)
    target = int(roots[0]) * 16 + 5
    lv, ids = optimal_leaves(
        lambda lev, i: np.zeros(i.size),
        region=roots,
        min_level=MIN,
        max_level=MIN + 2,
        penalty=1.0,
        can_split=lambda lev, i: np.zeros(i.size, dtype=bool),
        force=(np.array([target]), MIN + 2, MIN + 2),
        balance=False,
    )
    assert np.any((lv == MIN + 2) & (ids == target))


def test_optimal_validation_errors():
    roots = _roots(2)
    ok = dict(region=roots, min_level=MIN, max_level=MIN + 2, penalty=1.0)
    zero = lambda l, i: np.zeros(i.size)  # noqa: E731
    with pytest.raises(ValueError, match="not negative"):
        optimal_leaves(lambda l, i: -np.ones(i.size), **ok)
    with pytest.raises(ValueError, match="finite"):
        optimal_leaves(lambda l, i: np.full(i.size, np.nan), **ok)
    with pytest.raises(ValueError, match="one value per cell"):
        optimal_leaves(lambda l, i: np.zeros(1), **ok)
    with pytest.raises(ValueError, match="penalty"):
        optimal_leaves(zero, **{**ok, "penalty": -1.0})
    with pytest.raises(ValueError, match="penalty"):
        optimal_leaves(zero, **{**ok, "penalty": np.inf})
    with pytest.raises(ValueError, match="below 'min_level'"):
        optimal_leaves(zero, **{**ok, "max_level": MIN - 1})
    with pytest.raises(ValueError, match="between 0 and 29"):
        optimal_leaves(zero, **{**ok, "max_level": 30})
    with pytest.raises(ValueError, match="either as 'region'"):
        optimal_leaves(zero, **{**ok, "region": None})
    with pytest.raises(ValueError, match="either as 'region'"):
        optimal_leaves(zero, region_zuniq=_to_zuniq(np.full(2, MIN), roots), **ok)
    with pytest.raises(ValueError, match="level min_level"):
        optimal_leaves(
            zero,
            **{**ok, "region": None},
            region_zuniq=_to_zuniq(np.full(2, MIN + 1), roots),
        )
    with pytest.raises(ValueError, match="duplicate"):
        optimal_leaves(zero, **{**ok, "region": np.array([roots[0], roots[0]])})
    with pytest.raises(ValueError, match="one-dimensional integer"):
        optimal_leaves(zero, **{**ok, "region": roots.reshape(1, -1)})
    with pytest.raises(ValueError, match="one-dimensional integer"):
        optimal_leaves(zero, **{**ok, "region": roots.astype(float)})
    with pytest.raises(ValueError, match="out of range"):
        optimal_leaves(zero, **{**ok, "region": np.array([12 * 4**MIN])})
    with pytest.raises(ValueError, match="one boolean per cell"):
        optimal_leaves(
            lambda l, i: np.full(i.size, 99.0), can_split=lambda l, i: np.ones(1, bool), **ok
        )
    with pytest.raises(ValueError, match="above 'max_level'"):
        optimal_leaves(zero, force=(roots, MIN, MIN + 3), **ok)
    with pytest.raises(TypeError, match="force"):
        optimal_leaves(zero, force=roots, **ok)
    with pytest.raises(ValueError, match="chunk_size"):
        optimal_leaves(zero, chunk_size=0, **ok)


def test_chunking_does_not_change_the_result():
    roots = _roots(2)
    cost = _depth_cost(MIN + 3)
    a = optimal_leaves(cost, region=roots, min_level=MIN, max_level=MIN + 3, penalty=5.0)
    b = optimal_leaves(
        cost, region=roots, min_level=MIN, max_level=MIN + 3, penalty=5.0, chunk_size=3
    )
    assert _pairs(*a) == _pairs(*b)


# --------------------------------------------------------------------------- refine_leaves
def _line_points(n=4000):
    t = np.linspace(0.0, 1.0, n)
    return 9.9 + 0.3 * t, 44.9 + 0.2 * t  # an oblique line, degrees


def _line_rule(ellipsoid, lon, lat):
    def rule(levels, ids):
        level = int(levels[0])
        hit = np.unique(nested.lonlat_to_healpix(lon, lat, level, ellipsoid=ellipsoid))
        return np.isin(ids, hit)

    return rule


def test_rule_near_a_line():
    lon, lat = _line_points()
    start = np.unique(nested.lonlat_to_healpix(lon, lat, MIN, ellipsoid=ELL)).astype(np.int64)
    lv, ids = refine_leaves(
        np.full(start.size, MIN), start, split=_line_rule(ELL, lon, lat), max_level=MIN + 4
    )
    validate_leaves(lv, ids)
    # every point of the line is in a leaf of the finest level (balance only refines)
    from healpix_analyse import leaves_containing

    at = leaves_containing(lon, lat, lv, ids, ellipsoid=ELL)
    assert np.all(at >= 0)
    assert np.all(lv[at] == MIN + 4)
    # and the set is graded: some coarse leaf stays at the start level or close
    assert lv.min() <= MIN + 1
    # exact area conservation
    assert np.sum(4.0 ** (-(lv - MIN).astype(float))) == pytest.approx(start.size)
    # rule alone (no balance) keeps exactly the cells that contain a point at max level
    lv0, ids0 = refine_leaves(
        np.full(start.size, MIN),
        start,
        split=_line_rule(ELL, lon, lat),
        max_level=MIN + 4,
        balance=False,
    )
    fine = ids0[lv0 == MIN + 4]
    hit = np.unique(nested.lonlat_to_healpix(lon, lat, MIN + 4, ellipsoid=ELL)).astype(np.int64)
    # the cells that hold a point are leaves of the finest level, and each finest leaf is
    # a child of a level-(max-1) cell that holds a point (its siblings come with it)
    assert set(hit.tolist()) <= set(fine.tolist())
    assert set((fine >> 2).tolist()) == set((hit >> 2).tolist())


def test_rule_uses_the_ellipsoid_of_the_caller():
    """Geometry lives in the rule: WGS84 and sphere give different leaves."""
    lon, lat = _line_points()
    start = np.unique(nested.lonlat_to_healpix(lon, lat, MIN, ellipsoid=ELL)).astype(np.int64)
    start = np.unique(
        np.concatenate(
            [
                start,
                np.unique(nested.lonlat_to_healpix(lon, lat, MIN, ellipsoid="sphere")).astype(
                    np.int64
                ),
            ]
        )
    )
    out = {}
    for name in ("WGS84", "sphere"):
        out[name] = refine_leaves(
            np.full(start.size, MIN),
            start,
            split=_line_rule(name, lon, lat),
            max_level=MIN + 5,
            balance=False,
        )
    assert _pairs(*out["WGS84"]) != _pairs(*out["sphere"])


def test_refine_levels_and_noop():
    start = _roots(2)
    lv, ids = refine_leaves(
        np.full(start.size, MIN),
        start,
        split=lambda l, i: np.zeros(i.size, bool),
        max_level=MIN + 3,
    )
    assert np.array_equal(ids, np.sort(start)) and np.all(lv == MIN)
    # split everything: stops at max_level
    lv, ids = refine_leaves(
        np.full(start.size, MIN), start, split=lambda l, i: np.ones(i.size, bool), max_level=MIN + 2
    )
    assert np.all(lv == MIN + 2) and lv.size == start.size * 16
    # leaves above max_level are left alone
    lv, ids = refine_leaves(
        np.array([MIN + 3]),
        np.array([int(start[0]) * 64]),
        split=lambda l, i: np.ones(i.size, bool),
        max_level=MIN + 1,
    )
    assert lv.tolist() == [MIN + 3]


def test_refine_zuniq_form_and_order():
    start = _roots(3)[::-1]
    code_in = _to_zuniq(np.full(start.size, MIN), start)
    rule = lambda l, i: np.isin(i >> (2 * (l - MIN)), start[:1])  # noqa: E731
    code = refine_leaves(zuniq=code_in, split=rule, max_level=MIN + 2)
    assert code.dtype == np.uint64 and np.all(np.diff(code.astype(np.float64)) > 0)
    lv, ids = refine_leaves(np.full(start.size, MIN), start, split=rule, max_level=MIN + 2)
    assert np.array_equal(code, _to_zuniq(lv, ids))
    validate_leaves(zuniq=code)


def test_rule_evaluated_once_per_leaf():
    start = _roots(2)
    seen = set()

    def rule(levels, ids):
        for k in zip(levels.tolist(), ids.tolist()):
            assert k not in seen
            seen.add(k)
        return levels < MIN + 2

    refine_leaves(np.full(start.size, MIN), start, split=rule, max_level=MIN + 4)


def test_refine_validation_errors():
    start = _roots(2)
    lv = np.full(start.size, MIN)
    rule = lambda l, i: np.zeros(i.size, bool)  # noqa: E731
    with pytest.raises(ValueError, match="one boolean per cell"):
        refine_leaves(lv, start, split=lambda l, i: np.zeros(1, bool), max_level=MIN + 1)
    with pytest.raises(ValueError, match="between 0 and 29"):
        refine_leaves(lv, start, split=rule, max_level=40)
    with pytest.raises(ValueError, match="duplicate"):
        refine_leaves(np.full(2, MIN), start[[0, 0]], split=rule, max_level=MIN + 1)
    with pytest.raises(ValueError, match="inside"):
        refine_leaves(
            np.array([MIN, MIN + 1]),
            np.array([start[0], 4 * start[0]]),
            split=rule,
            max_level=MIN + 2,
        )
    with pytest.raises(ValueError, match="neither"):
        refine_leaves(split=rule, max_level=MIN + 1)
    with pytest.raises(TypeError, match="integer"):
        refine_leaves(lv, start, split=rule, max_level=2.5)


# --------------------------------------------------------------------------- force_cells
def test_force_cells_minimal_refinement():
    start = _roots(2)
    target = int(start[0]) * 16 + 7  # level MIN + 2
    lv, ids = force_cells(
        np.full(start.size, MIN),
        start,
        cells=np.array([target]),
        cell_level=MIN + 2,
        level=MIN + 2,
        balance=False,
    )
    # a single branch is split: 3 siblings per level on the way down, plus the other root
    assert lv.size == 3 + 4 + 1 and lv.max() == MIN + 2 and lv.min() == MIN
    got = ids[(lv == MIN + 2) & (ids == target)]
    assert got.size == 1
    # coarser forced cell: all descendants overlapped are at the forced level
    lv, ids = force_cells(
        np.full(start.size, MIN),
        start,
        cells=np.array([int(start[0]) * 4 + 1]),
        cell_level=MIN + 1,
        level=MIN + 3,
        balance=False,
    )
    inside = (lv >= MIN + 1) & ((ids >> (2 * (lv - MIN - 1))) == int(start[0]) * 4 + 1)
    assert np.all(lv[inside] == MIN + 3) and inside.sum() == 16
    # forced cell finer than the forced level: only the ancestors are split down to `level`
    lv, ids = force_cells(
        np.full(start.size, MIN),
        start,
        cells=np.array([int(start[0]) * 64 + 3]),
        cell_level=MIN + 3,
        level=MIN + 1,
        balance=False,
    )
    assert lv.max() == MIN + 1 and lv.size == 4 + 1


def test_force_cells_balanced_and_zuniq():
    start = _roots(2)
    target = int(start[0]) * 4**3 + 9
    lv, ids = force_cells(
        np.full(start.size, MIN), start, cells=np.array([target]), cell_level=MIN + 3, level=MIN + 3
    )
    validate_leaves(lv, ids)
    assert lv.max() == MIN + 3
    code = force_cells(
        zuniq=_to_zuniq(np.full(start.size, MIN), start),
        cells=np.array([target]),
        cell_level=MIN + 3,
        level=MIN + 3,
    )
    assert np.array_equal(code, _to_zuniq(lv, ids))


def test_force_in_refine_with_rule():
    start = _roots(2)
    target = int(start[1]) * 4**2 + 3
    lv, ids = refine_leaves(
        np.full(start.size, MIN),
        start,
        split=lambda l, i: np.isin(i, start[:1]) & (l == MIN),
        max_level=MIN + 3,
        force=(np.array([target]), MIN + 2, MIN + 2),
        balance=False,
    )
    assert np.any((lv == MIN + 2) & (ids == target))
    assert np.sum(lv == MIN + 1) >= 4  # the rule split start[0]


def test_force_validation_errors():
    start = _roots(2)
    lv = np.full(start.size, MIN)
    cells = np.array([int(start[0]) * 4])
    with pytest.raises(ValueError, match="out of range"):
        force_cells(
            lv, start, cells=np.array([12 * 4 ** (MIN + 1)]), cell_level=MIN + 1, level=MIN + 1
        )
    with pytest.raises(ValueError, match="between 0 and 29"):
        force_cells(lv, start, cells=cells, cell_level=MIN + 1, level=31)
    with pytest.raises(ValueError, match="duplicate|inside"):
        force_cells(
            np.array([MIN, MIN]), start[[0, 0]], cells=cells, cell_level=MIN + 1, level=MIN + 1
        )


# --------------------------------------------------------------------------- review fixes
def _mixed_start():
    """Mixed-level, unbalanced start set: the DP optimum of the depth field."""
    roots = _roots(2)
    return optimal_leaves(
        _depth_cost(MIN + 4), region=roots, min_level=MIN, max_level=MIN + 4, penalty=5.0,
        balance=False,
    )  # fmt: skip


def test_refine_calls_the_rule_one_level_at_a_time():
    lv0, ids0 = _mixed_start()
    assert np.unique(lv0).size >= 3
    lon, lat = _line_points()
    seen = []
    inner = _line_rule(ELL, lon, lat)

    def rule(levels, ids):
        assert np.all(levels == levels[0])
        seen.append(int(levels[0]))
        return inner(levels, ids)

    lv, ids = refine_leaves(lv0, ids0, split=rule, max_level=MIN + 6, balance=False)
    assert len(set(seen)) >= 3
    # a level-by-level rule must give every leaf its own answer: compare with a per-cell reference
    # (the rule applied to each leaf and its descendants alone, one cell at a time)
    ref = []
    stack = list(zip(lv0.tolist(), ids0.tolist()))
    while stack:
        level, cid = stack.pop()
        if level < MIN + 6 and inner(np.array([level]), np.array([cid]))[0]:
            stack.extend((level + 1, 4 * cid + j) for j in range(4))
        else:
            ref.append((level, cid))
    assert _pairs(lv, ids) == sorted(ref)


def test_refine_does_not_depend_on_the_input_order():
    lv0, ids0 = _mixed_start()
    lon, lat = _line_points()
    rule = _line_rule(ELL, lon, lat)
    a = refine_leaves(lv0, ids0, split=rule, max_level=MIN + 6)
    order = np.random.default_rng(3).permutation(lv0.size)
    b = refine_leaves(lv0[order], ids0[order], split=rule, max_level=MIN + 6)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    validate_leaves(*a)


def test_no_balance_search_when_balance_is_off(monkeypatch):
    """Inputs are checked for duplicates and overlap only (the neighbour search is slow)."""
    import healpix_analyse.leaf_set as leaf_set

    def boom(*args, **kwargs):
        raise AssertionError("the 2:1 neighbour search must not run")

    monkeypatch.setattr(leaf_set, "_leaf_contacts_validated", boom)
    roots = _roots(2)
    zero = lambda lev, i: np.zeros(i.size)  # noqa: E731
    optimal_leaves(
        lambda lev, i: np.ones(i.size),
        region=roots,
        min_level=MIN,
        max_level=MIN + 2,
        penalty=0.0,
        force=(np.array([int(roots[0]) * 16]), MIN + 2, MIN + 2),
        balance=False,
    )
    lv, ids = _mixed_start()
    refine_leaves(lv, ids, split=lambda lev, i: np.zeros(i.size, bool), max_level=MIN + 5,
                  balance=False)  # fmt: skip
    force_cells(lv, ids, cells=np.array([int(roots[0]) * 16]), cell_level=MIN + 2, level=MIN + 3,
                balance=False)  # fmt: skip
    del zero


def test_forced_cells_may_repeat_but_region_may_not():
    roots = _roots(2)
    target = int(roots[0]) * 16 + 5
    lv, ids = force_cells(
        np.full(roots.size, MIN),
        roots,
        cells=np.array([target, target]),
        cell_level=MIN + 2,
        level=MIN + 2,
        balance=False,
    )
    assert np.any((lv == MIN + 2) & (ids == target))


def test_forced_cells_outside_the_region_warn():
    roots = _roots(2)
    far = np.array([int(roots[0]) * 16 + 5, 12 * 4 ** (MIN + 2) - 1])  # the second is far away
    with pytest.warns(UserWarning, match="1 of the 2 forced 'cells'"):
        force_cells(np.full(roots.size, MIN), roots, cells=far, cell_level=MIN + 2, level=MIN + 2)
    with pytest.warns(UserWarning, match="1 of the 2 forced 'cells'"):
        optimal_leaves(
            lambda lev, i: np.zeros(i.size),
            region=roots,
            min_level=MIN,
            max_level=MIN + 2,
            penalty=1.0,
            force=(far, MIN + 2, MIN + 2),
        )
    # no warning when every forced cell is inside the leaves
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        force_cells(
            np.full(roots.size, MIN), roots, cells=far[:1], cell_level=MIN + 2, level=MIN + 2
        )


def test_forced_cells_warning_with_leaves_finer_than_the_cells():
    import warnings

    root = int(_roots(1)[0])
    kids = 4**1 * root + np.arange(4)
    grand = (4 * kids[:, None] + np.arange(4)).ravel()  # level MIN + 2 leaves
    lv = np.full(grand.size, MIN + 2)
    inside = np.array([root * 4])  # level MIN + 1 cell holding some leaves
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        force_cells(lv, grand, cells=inside, cell_level=MIN + 1, level=MIN + 2, balance=False)
    with pytest.warns(UserWarning, match="1 of the 1 forced 'cells'"):
        force_cells(
            lv, grand, cells=np.array([12 * 4 ** (MIN + 1) - 1]), cell_level=MIN + 1,
            level=MIN + 2, balance=False,
        )  # fmt: skip


# --------------------------------------------------------------------------- second review
def test_zuniq_region_skips_the_balance_search(monkeypatch):
    import healpix_analyse.leaf_set as leaf_set

    def boom(*args, **kwargs):
        raise AssertionError("the 2:1 neighbour search must not run")

    monkeypatch.setattr(leaf_set, "_leaf_contacts_validated", boom)
    roots = _roots(2)
    code = optimal_leaves(
        lambda lev, i: np.ones(i.size),
        region_zuniq=_to_zuniq(np.full(roots.size, MIN), roots),
        min_level=MIN,
        max_level=MIN + 1,
        penalty=0.0,
        balance=False,
    )
    assert code.dtype == np.uint64


def test_can_split_never_sees_a_forced_cell():
    roots = _roots(2)
    target = int(roots[0]) * 16 + 5
    asked = []

    def can_split(levels, ids):
        asked.extend(zip(levels.tolist(), ids.tolist()))
        return np.ones(ids.size, dtype=bool)

    optimal_leaves(
        lambda lev, i: np.full(i.size, 100.0),
        region=roots,
        min_level=MIN,
        max_level=MIN + 2,
        penalty=1.0,
        can_split=can_split,
        force=(np.array([target]), MIN + 2, MIN + 2),
        balance=False,
    )
    assert asked
    forced_ancestors = {(MIN, int(roots[0])), (MIN + 1, target >> 2)}
    assert not forced_ancestors & set(asked)


def test_refine_makes_one_rule_call_per_level():
    lv0, ids0 = optimal_leaves(
        _depth_cost(MIN + 5), region=_roots(2), min_level=MIN, max_level=MIN + 5,
        penalty=50.0, balance=False,
    )  # fmt: skip
    n_levels = np.unique(lv0).size
    assert n_levels >= 4
    calls = []

    def rule(levels, ids):
        calls.append(int(levels[0]))
        return ids % 3 == 0

    refine_leaves(lv0, ids0, split=rule, max_level=MIN + 7, balance=False)
    assert len(calls) == len(set(calls))  # no level asked twice
    assert calls == sorted(calls)
    assert len(calls) >= n_levels
    assert len(calls) == MIN + 7 - int(lv0.min())  # every level below max_level, once


@pytest.mark.parametrize("empty", [np.array([], dtype=np.int64), []])
def test_empty_forced_cells_are_a_no_op(empty):
    roots = _roots(2)
    lv0 = np.full(roots.size, MIN)
    with warnings_as_errors():
        lv, ids = force_cells(lv0, roots, cells=empty, cell_level=MIN + 2, level=MIN + 2)
        assert np.array_equal(ids, np.sort(roots)) and np.all(lv == MIN)
        lv, ids = optimal_leaves(
            lambda lev, i: np.zeros(i.size),
            region=roots,
            min_level=MIN,
            max_level=MIN + 1,
            penalty=1.0,
            force=(empty, MIN + 2, MIN + 1),
        )
        assert lv.size == roots.size


def warnings_as_errors():
    import warnings

    ctx = warnings.catch_warnings()

    class _Ctx:
        def __enter__(self):
            ctx.__enter__()
            warnings.simplefilter("error")

        def __exit__(self, *exc):
            return ctx.__exit__(*exc)

    return _Ctx()


def test_cost_rounding_noise_is_tolerated_but_negative_values_raise():
    roots = _roots(2)
    kw = dict(region=roots, min_level=MIN, max_level=MIN, penalty=1.0)

    def noisy(levels, ids):
        out = np.ones(ids.size)
        out[0] = -3e-11  # rounding of a variance formula
        return out

    lv, _ = optimal_leaves(noisy, **kw)
    assert lv.size == roots.size
    with pytest.raises(ValueError, match="not negative"):
        optimal_leaves(lambda lev, i: np.r_[1.0, -1e-6 * np.ones(i.size - 1)], **kw)
    with pytest.raises(ValueError, match="not negative"):
        optimal_leaves(lambda lev, i: np.full(i.size, -1e-12), **kw)


def test_extensive_cost_splits_and_intensive_does_not():
    roots = _roots(2)
    kw = dict(region=roots, min_level=MIN, max_level=MIN + 3, penalty=1.0, balance=False)
    fine = _depth_cost(MIN + 3)

    def variance(levels, ids):  # per sub-cell: intensive
        return fine(levels, ids) / 4.0 ** (MIN + 3 - int(levels[0]))

    lv, _ = optimal_leaves(fine, **{**kw, "penalty": 5.0})
    assert lv.max() > MIN and lv.size > roots.size
    lv, _ = optimal_leaves(variance, **{**kw, "penalty": 5.0})
    assert np.all(lv == MIN)  # the documented failure: nothing splits


def test_outside_warnings_point_at_the_callers_line_and_name_the_input():
    roots = _roots(2)
    far = np.array([12 * 4 ** (MIN + 2) - 1])
    lv0 = np.full(roots.size, MIN)
    with pytest.warns(UserWarning, match="outside the leaves") as rec:
        force_cells(lv0, roots, cells=far, cell_level=MIN + 2, level=MIN + 2)
        refine_leaves(
            lv0, roots, split=lambda lev, i: np.zeros(i.size, bool), max_level=MIN + 2,
            force=(far, MIN + 2, MIN + 2),
        )  # fmt: skip
    assert len(rec) == 2 and all(w.filename == __file__ for w in rec)
    with pytest.warns(UserWarning, match="outside the region") as rec:
        optimal_leaves(
            lambda lev, i: np.zeros(i.size), region=roots, min_level=MIN, max_level=MIN + 2,
            penalty=1.0, force=(far, MIN + 2, MIN + 2),
        )  # fmt: skip
    assert rec[0].filename == __file__
    assert "'cells'" in str(rec[0].message)
