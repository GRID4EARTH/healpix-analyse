"""Tests of the leaf-set tools: validation, balance, lookup, spacing, area, zuniq.

Scenes are the patches of ``_scenes`` (real cells around lon 10, lat 45, levels
8 and 9) and a patch with a 2:1 violation (a level-10 block inside level-8
leaves).  The references are independent of the library: balance and lookup are
checked against the level-10 descendants of the leaves, the spacing against
``healpix_geo`` distances at a single level, the area against the area of the
ellipsoid.
"""

from __future__ import annotations

import numpy as np
import pytest
from _scenes import LEVEL, _dense, _mixed, _patch, _reference_pairs, _uniform
from healpix_geo import nested

from healpix_analyse import (
    balance_leaves,
    leaf_adjacency,
    leaf_area,
    leaf_spacing,
    leaves_containing,
    multiorder_filter_operator,
    multiorder_obstacle_distances,
    validate_leaves,
)
from healpix_analyse._ellipsoid import authalic_radius
from healpix_analyse.components import healpix_cell_area


def _zuniq(levels, ids):
    return np.asarray(nested.to_zuniq(ids.astype(np.uint64), levels.astype(np.uint8)))


def _violation():
    """Level-8 patch; its central cell is split to level 9 and one child to 10."""
    ids = _patch(2)
    centre = ids[0]
    levels = np.full(ids.size, LEVEL)
    keep = ids != centre
    children = 4 * centre + np.arange(4)
    grand = 4 * children[0] + np.arange(4)
    out_ids = np.concatenate((ids[keep], children[1:], grand))
    out_levels = np.concatenate((levels[keep], np.full(3, LEVEL + 1), np.full(4, LEVEL + 2)))
    return out_levels, out_ids


def _ref_balance(levels, ids, edge_only=False):
    """Split the coarser leaf of every touching pair two levels apart, until none."""
    leaves = set(zip(levels.tolist(), ids.tolist()))
    while True:
        lv = np.array([a for a, _ in sorted(leaves)])
        cid = np.array([b for _, b in sorted(leaves)])
        coarse = set()
        for (a, b), is_edge in _reference_pairs(lv, cid).items():
            if edge_only and not is_edge:
                continue
            if abs(lv[a] - lv[b]) >= 2:
                c = a if lv[a] < lv[b] else b
                coarse.add((int(lv[c]), int(cid[c])))
        if not coarse:
            return lv, cid
        for level, cell in coarse:
            leaves.discard((level, cell))
            leaves.update((level + 1, 4 * cell + k) for k in range(4))


# ---------------------------------------------------------------- zuniq input


def test_zuniq_and_nested_give_the_same_operator_in_the_callers_order():
    levels, ids = _mixed(4)
    order = np.random.default_rng(0).permutation(ids.size)
    levels, ids = levels[order], ids[order]
    a = multiorder_filter_operator(levels, ids, sigma_m=20_000.0)
    b = multiorder_filter_operator(zuniq=_zuniq(levels, ids), sigma_m=20_000.0)
    for x, y in zip(a[:3], b[:3]):
        np.testing.assert_array_equal(x, y)
    assert a.n_columns == b.n_columns == ids.size
    d_a = multiorder_obstacle_distances(levels, ids, max_distance_m=40_000.0)
    d_b = multiorder_obstacle_distances(zuniq=_zuniq(levels, ids), max_distance_m=40_000.0)
    np.testing.assert_array_equal(d_a.levels, d_b.levels)
    np.testing.assert_array_equal(d_a.cell_ids, d_b.cell_ids)
    np.testing.assert_array_equal(d_a.distance, d_b.distance)
    np.testing.assert_array_equal(d_b.cell_ids, ids)  # the caller's order is kept


def test_leaf_adjacency_zuniq_matches_nested():
    levels, ids = _mixed(3)
    a = leaf_adjacency(levels, ids)
    b = leaf_adjacency(zuniq=_zuniq(levels, ids))
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_leaf_adjacency_against_descendant_reference():
    levels, ids = _mixed(3)
    first, second, edge = leaf_adjacency(levels, ids)
    got = {(int(a), int(b)): bool(e) for a, b, e in zip(first, second, edge)}
    assert got == _reference_pairs(levels, ids)
    assert np.all(first < second)


def test_one_leaf_has_no_adjacency():
    first, second, edge = leaf_adjacency(np.array([3]), np.array([5]))
    assert first.size == second.size == edge.size == 0


def test_exactly_one_form_is_accepted():
    levels, ids = _uniform(1)
    z = _zuniq(levels, ids)
    with pytest.raises(ValueError, match="not both"):
        multiorder_filter_operator(levels, ids, zuniq=z, sigma_m=1000.0)
    with pytest.raises(ValueError, match="got neither"):
        multiorder_filter_operator(sigma_m=1000.0)
    with pytest.raises(ValueError, match="'cell_ids' is missing"):
        multiorder_obstacle_distances(levels, max_distance_m=1000.0)
    with pytest.raises(ValueError, match="'levels' is missing"):
        leaf_adjacency(cell_ids=ids)
    with pytest.raises(ValueError, match="not both"):
        leaf_area(levels, zuniq=z)
    with pytest.raises(ValueError, match="got neither"):
        leaf_area()
    with pytest.raises(ValueError, match="not both"):
        leaf_adjacency(levels, zuniq=z)


def test_zuniq_must_be_one_dimensional_unsigned_and_unique():
    levels, ids = _uniform(1)
    z = _zuniq(levels, ids)
    with pytest.raises(ValueError, match="unsigned"):
        validate_leaves(zuniq=z.astype(np.int64))
    with pytest.raises(ValueError, match="one-dimensional"):
        validate_leaves(zuniq=z.reshape(1, -1))
    dup = np.concatenate((z, z[:1]))
    with pytest.raises(ValueError, match=rf"duplicates.*positions 0 and {z.size}"):
        validate_leaves(zuniq=dup)
    with pytest.raises(ValueError, match="empty"):
        validate_leaves(zuniq=np.empty(0, dtype=np.uint64))
    with pytest.raises(ValueError, match="not a valid cell"):
        validate_leaves(zuniq=np.array([0], dtype=np.uint64))


def test_zuniq_must_be_canonical():
    levels, ids = _uniform(1)
    z = _zuniq(levels, ids)
    odd = np.array([0x6800000000000000], dtype=np.uint64)  # sentinel bit at an odd position
    with pytest.raises(ValueError, match="not canonical: 7493989779944505344 at position 0"):
        validate_leaves(zuniq=odd)
    with pytest.raises(ValueError, match="not canonical"):
        balance_leaves(zuniq=np.concatenate((z, odd)))
    validate_leaves(zuniq=z)  # canonical codes are accepted


def test_duplicate_zuniq_is_reported_in_input_order():
    levels, ids = _uniform(2)
    z = _zuniq(levels, ids)
    # the repeat of the larger code comes first in the input
    big, small = int(np.argmax(z)), int(np.argmin(z))
    dup = np.concatenate((z, z[[big, small]]))
    with pytest.raises(ValueError, match=rf"value {int(z[big])} at positions {big} and {z.size}"):
        validate_leaves(zuniq=dup)


# ---------------------------------------------------------------- validation


def test_validate_accepts_balanced_sets_in_both_forms():
    for levels, ids in (_uniform(3), _mixed(4), (np.array([0]), np.array([4]))):
        assert validate_leaves(levels, ids) is None
        assert validate_leaves(zuniq=_zuniq(levels, ids)) is None


def test_validate_names_a_duplicate():
    levels, ids = _uniform(2)
    levels = np.concatenate((levels, levels[3:4]))
    ids = np.concatenate((ids, ids[3:4]))
    with pytest.raises(
        ValueError, match=rf"duplicate cells.*id {ids[3]} appears at positions 3 and"
    ):
        validate_leaves(levels, ids)


def test_validate_reports_the_first_duplicate_in_input_order():
    levels, ids = _uniform(2)
    # two repeated leaves: the one with the larger key repeats first in the input
    big = int(np.argmax(ids))
    small = int(np.argmin(ids))
    levels = np.concatenate((levels, levels[[big, small]]))
    ids = np.concatenate((ids, ids[[big, small]]))
    n = ids.size - 2
    with pytest.raises(ValueError, match=rf"id {ids[big]} appears at positions {big} and {n}\."):
        validate_leaves(levels, ids)


def test_validate_reports_the_first_overlap_in_input_order():
    levels, ids = _uniform(2)
    n = ids.size
    # leaf n lies inside leaf 5, leaf n + 1 inside leaf 1: the first in input order is n
    levels = np.concatenate((levels, [LEVEL + 1, LEVEL + 1]))
    ids = np.concatenate((ids, [4 * ids[5] + 2, 4 * ids[1] + 3]))
    with pytest.raises(ValueError, match=rf"\(position {n}\).*\(position 5\)"):
        validate_leaves(levels, ids)


def test_validate_names_an_overlap():
    levels, ids = _uniform(2)
    inner = 4 * ids[2] + 1
    levels = np.concatenate((levels, [LEVEL + 1]))
    ids = np.concatenate((ids, [inner]))
    n = ids.size - 1
    with pytest.raises(
        ValueError,
        match=rf"overlaps: the leaf of level {LEVEL + 1} with id {inner} \(position {n}\) "
        rf"lies inside the leaf of level {LEVEL} with id {ids[2]} \(position 2\)",
    ):
        validate_leaves(levels, ids)
    # a grandchild is inside its grandparent too
    deep = 16 * ids[0] + 5
    with pytest.raises(ValueError, match="overlaps"):
        validate_leaves(np.append(levels[:n], LEVEL + 2), np.append(ids[:n], deep))


def test_validate_names_a_2_1_violation():
    levels, ids = _violation()
    with pytest.raises(
        ValueError,
        match=r"not 2:1 balanced.*level 10 with id \d+ \(position \d+\).*"
        r"2 levels coarser \(level 8, id \d+, position \d+\)",
    ):
        validate_leaves(levels, ids)
    with pytest.raises(ValueError, match="not 2:1 balanced"):
        leaf_adjacency(levels, ids)
    with pytest.raises(ValueError, match="not 2:1 balanced"):
        multiorder_filter_operator(levels, ids, sigma_m=10_000.0)
    with pytest.raises(ValueError, match="not 2:1 balanced"):
        validate_leaves(zuniq=_zuniq(levels, ids))


def test_validate_reports_the_first_2_1_violation_in_input_order():
    levels, ids = _violation()
    for order in (np.arange(ids.size), np.arange(ids.size)[::-1]):
        lv, cid = levels[order], ids[order]
        # the finer leaf of every touching pair two levels apart, by the reference
        finer = [
            a if lv[a] > lv[b] else b
            for (a, b) in _reference_pairs(lv, cid)
            if abs(lv[a] - lv[b]) >= 2
        ]
        first = min(finer)
        assert len(set(finer)) > 1  # several leaves violate: the choice matters
        with pytest.raises(ValueError, match=rf"id {cid[first]} \(position {first}\)"):
            validate_leaves(lv, cid)


@pytest.mark.parametrize(
    "bad",
    [
        (np.array([3, 3]), np.array([1.0, 2.0])),
        (np.array([-1]), np.array([0])),
        (np.array([30]), np.array([0])),
        (np.array([2]), np.array([12 * 16])),
        (np.array([2]), np.array([-1])),
        (np.array([], dtype=int), np.array([], dtype=int)),
        (np.array([2, 2]), np.array([1])),
    ],
)
def test_validate_rejects_malformed_arrays(bad):
    with pytest.raises(ValueError):
        validate_leaves(*bad)


# ---------------------------------------------------------------- poles, base corners


def _corners(ids, level):
    lon, lat = nested.vertices(np.asarray(ids, dtype=np.uint64), level, ellipsoid="WGS84")
    return np.asarray(lon), np.asarray(lat)


def _shares_vertex(level_a, a, level_b, b):
    """Independent contact test: the two cells have a vertex in common (by lon/lat)."""
    la, ta = _corners([a], level_a)
    lb, tb = _corners([b], level_b)
    for x, y in zip(la[0], ta[0]):
        for u, v in zip(lb[0], tb[0]):
            near_lon = abs((x - u + 180.0) % 360.0 - 180.0) < 1e-6 or abs(abs(y) - 90.0) < 1e-6
            if near_lon and abs(y - v) < 1e-6:
                return True
    return False


def test_polar_leaf_touching_another_base_face_at_the_pole():
    # base cells 0 and 2 meet at the north pole only
    polar = next(
        c
        for c in range(16)
        if np.isclose(_corners([c], 2)[1][0].max(), _corners([0], 0)[1][0].max())
    )
    assert _shares_vertex(2, polar, 0, 2)  # not from the library's neighbour tables
    with pytest.raises(ValueError, match="not 2:1 balanced"):
        validate_leaves(np.array([2, 0]), np.array([polar, 2]))
    # one level apart: balanced
    parent = polar >> 2
    assert _shares_vertex(1, parent, 0, 2)
    validate_leaves(np.array([1, 0]), np.array([parent, 2]))
    # balance_leaves splits the face next to the pole until valid
    levels, ids = balance_leaves(np.array([2, 0]), np.array([polar, 2]))
    validate_leaves(levels, ids)
    assert levels.max() == 2 and levels.size > 2


def test_leaf_touching_a_degree_three_base_corner():
    # a base-grid vertex shared by three base cells (not the poles)
    base_lon, base_lat = _corners(np.arange(12), 0)
    found = {}
    for cell in range(12):
        for x, y in zip(base_lon[cell], base_lat[cell]):
            if abs(abs(y) - 90.0) > 1e-6:
                found.setdefault((round(x % 360.0, 4), round(y, 4)), set()).add(cell)
    corner = next((k, v) for k, v in found.items() if len(v) == 3)
    (vx, vy), owners = corner
    first, *others = sorted(owners)

    # the level-2 descendant of ``first`` that has this vertex
    def has_vertex(c):
        lon, lat = _corners([c], 2)
        return bool(np.any((np.abs(lon[0] % 360.0 - vx) < 1e-3) & (np.abs(lat[0] - vy) < 1e-3)))

    leaf = next(c for c in range(16 * first, 16 * first + 16) if has_vertex(c))
    for other in others:
        assert _shares_vertex(2, leaf, 0, other)
    levels = np.array([2, 0, 0])
    ids = np.array([leaf, *others])
    with pytest.raises(ValueError, match="not 2:1 balanced"):
        validate_leaves(levels, ids)
    validate_leaves(np.array([1, 0, 0]), np.array([leaf >> 2, *others]))


# ---------------------------------------------------------------- balance


def test_balance_fixes_the_violation_minimally():
    levels, ids = _violation()
    new_levels, new_ids = balance_leaves(levels, ids)
    validate_leaves(new_levels, new_ids)
    ref_levels, ref_ids = _ref_balance(levels, ids)
    got = sorted(zip(new_levels.tolist(), new_ids.tolist()))
    assert got == sorted(zip(ref_levels.tolist(), ref_ids.tolist()))
    # the area is covered exactly once and nothing is merged
    assert np.isclose(
        (4.0 ** -new_levels.astype(float)).sum(), (4.0 ** -levels.astype(float)).sum()
    )
    assert set(zip(levels.tolist(), ids.tolist())) - set(got)  # something was split
    assert new_levels.max() == levels.max()
    assert new_levels.min() >= levels.min()


def test_balance_never_merges_and_covers_the_same_area():
    levels, ids = _violation()
    new_levels, new_ids = balance_leaves(levels, ids)
    inside = {}
    for level, cell in zip(new_levels.tolist(), new_ids.tolist()):
        for up in range(0, level + 1):
            inside.setdefault((level - up, cell >> (2 * up)), 0.0)
            inside[(level - up, cell >> (2 * up))] += 4.0**-level
    for level, cell in zip(levels.tolist(), ids.tolist()):
        assert np.isclose(inside[(level, cell)], 4.0**-level)  # each input leaf kept or split
    # every output leaf lies inside one input leaf or is an input leaf
    inputs = set(zip(levels.tolist(), ids.tolist()))
    for level, cell in zip(new_levels.tolist(), new_ids.tolist()):
        assert any((level - up, cell >> (2 * up)) in inputs for up in range(level + 1))


def test_balance_is_idempotent_and_leaves_balanced_sets_alone():
    levels, ids = _mixed(4)
    order = np.random.default_rng(1).permutation(ids.size)
    once = balance_leaves(levels[order], ids[order])
    assert sorted(zip(*(a.tolist() for a in once))) == sorted(zip(levels.tolist(), ids.tolist()))
    twice = balance_leaves(*once)
    np.testing.assert_array_equal(once[0], twice[0])
    np.testing.assert_array_equal(once[1], twice[1])
    levels, ids = _violation()
    a = balance_leaves(levels, ids)
    b = balance_leaves(*a)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_balance_output_is_sorted_by_zuniq_and_zuniq_in_gives_zuniq_out():
    levels, ids = _violation()
    new_levels, new_ids = balance_leaves(levels, ids)
    code = _zuniq(new_levels, new_ids)
    assert np.all(np.diff(code.astype(np.float64)) > 0)
    assert new_levels.dtype == new_ids.dtype == np.int64
    out = balance_leaves(zuniq=_zuniq(levels, ids))
    np.testing.assert_array_equal(out, code)
    assert out.dtype == np.uint64


def test_balance_edge_connectivity_matches_the_edge_reference():
    levels, ids = _violation()
    got = balance_leaves(levels, ids, connectivity="edge")
    ref = _ref_balance(levels, ids, edge_only=True)
    assert sorted(zip(*(a.tolist() for a in got))) == sorted(zip(*(a.tolist() for a in ref)))
    full = balance_leaves(levels, ids)
    assert full[0].size >= got[0].size


def test_balance_propagates_over_several_passes():
    # a level-11 block inside level-8 leaves needs a ripple of splits, one
    # level per ring: the result steps down 11, 10, 9, 8
    ids = _patch(2)
    centre = ids[0]
    c9 = 4 * centre + np.arange(4)
    c10 = 4 * c9[0] + np.arange(4)
    c11 = 4 * c10[0] + np.arange(4)
    levels = np.concatenate(
        (np.full(ids.size - 1, 8), np.full(3, 9), np.full(3, 10), np.full(4, 11))
    )
    out_ids = np.concatenate((ids[1:], c9[1:], c10[1:], c11))
    with pytest.raises(ValueError, match="not 2:1 balanced"):
        validate_leaves(levels, out_ids)
    new_levels, new_ids = balance_leaves(levels, out_ids)
    validate_leaves(new_levels, new_ids)
    assert new_levels.max() == 11
    assert set(np.unique(new_levels).tolist()) == {8, 9, 10, 11}
    got = sorted(zip(new_levels.tolist(), new_ids.tolist()))
    ref = _ref_balance(levels, out_ids)
    assert got == sorted(zip(ref[0].tolist(), ref[1].tolist()))


def test_balance_at_the_coarsest_levels():
    # level-2 leaves next to level-0 leaves: base cell 0 is split down to level 2
    c1 = np.arange(4)
    c2 = 4 * c1[0] + np.arange(4)
    levels = np.concatenate((np.zeros(11, int), np.full(3, 1), np.full(4, 2)))
    ids = np.concatenate((np.arange(1, 12), c1[1:], c2))
    with pytest.raises(ValueError, match="not 2:1 balanced"):
        validate_leaves(levels, ids)
    new_levels, new_ids = balance_leaves(levels, ids)
    validate_leaves(new_levels, new_ids)
    assert np.isclose((4.0 ** -new_levels.astype(float)).sum(), 12.0)
    ref = _ref_balance(levels, ids)
    assert sorted(zip(new_levels.tolist(), new_ids.tolist())) == sorted(
        zip(ref[0].tolist(), ref[1].tolist())
    )


def test_balance_rejects_overlap_and_bad_connectivity():
    levels, ids = _uniform(1)
    with pytest.raises(ValueError, match="overlaps"):
        balance_leaves(np.append(levels, LEVEL + 1), np.append(ids, 4 * ids[0]))
    with pytest.raises(ValueError, match="must be one of"):
        balance_leaves(levels, ids, connectivity="all")


# ---------------------------------------------------------------- lookup


def test_leaves_containing_against_brute_force():
    levels, ids = _mixed(5)
    rng = np.random.default_rng(2)
    lon = rng.uniform(8.5, 11.5, 400)
    lat = rng.uniform(43.8, 46.2, 400)
    got = leaves_containing(lon, lat, levels, ids)
    want = np.full(lon.size, -1)
    for level in np.unique(levels):
        cell = np.asarray(nested.lonlat_to_healpix(lon, lat, int(level), ellipsoid="WGS84"))
        for k in np.flatnonzero(levels == level):
            want[cell == ids[k]] = k
    np.testing.assert_array_equal(got, want)
    assert (got >= 0).any() and (got < 0).any()  # points inside and outside
    assert set(levels[got[got >= 0]].tolist()) == {LEVEL, LEVEL + 1}


def test_leaves_containing_on_centres_scalars_zuniq_and_nan():
    levels, ids = _mixed(3)
    lon = np.empty(ids.size)
    lat = np.empty(ids.size)
    for level in np.unique(levels):
        m = levels == level
        x, y = nested.healpix_to_lonlat(ids[m], int(level), ellipsoid="WGS84")
        lon[m], lat[m] = np.asarray(x), np.asarray(y)
    np.testing.assert_array_equal(leaves_containing(lon, lat, levels, ids), np.arange(ids.size))
    z = _zuniq(levels, ids)
    np.testing.assert_array_equal(leaves_containing(lon, lat, zuniq=z), np.arange(ids.size))
    assert leaves_containing(lon[5], lat[5], levels, ids) == 5
    assert leaves_containing(lon[5], lat[5], levels, ids).shape == ()
    out = leaves_containing(
        np.array([[lon[1], np.nan], [0.0, lon[2]]]),
        np.array([[lat[1], 0.0], [0.0, lat[2]]]),
        levels,
        ids,
    )
    np.testing.assert_array_equal(out, [[1, -1], [-1, 2]])
    with pytest.raises(ValueError, match="same shape"):
        leaves_containing(lon, lat[:-1], levels, ids)


def test_leaves_containing_masks_latitudes_beyond_the_poles():
    levels, ids = _uniform(2)
    out = leaves_containing(
        np.array([10.0, 10.0, 10.0, 10.0, 400.0]),
        np.array([95.0, -100.0, 90.0000001, 45.0, 45.0]),
        levels,
        ids,
    )
    np.testing.assert_array_equal(out[:3], -1)  # no panic from healpix-geo


def test_leaves_containing_depends_on_the_ellipsoid():
    # near a cell boundary the geodetic and spherical grids put the point in
    # different cells: find such a point by scanning a thin strip
    levels, ids = _uniform(6)
    lat = np.linspace(44.0, 46.0, 4000)
    lon = np.full(lat.size, 10.0)
    wgs = leaves_containing(lon, lat, levels, ids, ellipsoid="WGS84")
    sph = leaves_containing(lon, lat, levels, ids, ellipsoid="sphere")
    assert np.any(wgs != sph)


# ---------------------------------------------------------------- spacing


def test_leaf_spacing_on_a_uniform_set_is_the_nearest_neighbour_distance():
    levels, ids = _uniform(4)
    got = leaf_spacing(levels, ids)
    assert got.shape == ids.shape and np.all(got > 0) and np.all(np.isfinite(got))
    around = np.asarray(nested.neighbours(ids.astype(np.uint64), LEVEL, connectivity="all"))
    inside = np.isin(around, ids) | (around < 0)
    for ellipsoid in ("WGS84", "sphere"):
        got = leaf_spacing(levels, ids, ellipsoid=ellipsoid)
        dist = np.asarray(
            nested.geodesic_distances(
                np.repeat(ids.astype(np.uint64), 8),
                np.where(around < 0, -1, around).astype(np.int64).ravel(),
                depth=LEVEL,
                ellipsoid=ellipsoid,
            )
        ).reshape(around.shape)
        dist = np.where(inside, dist, np.nan)  # leaves beyond the patch do not exist
        want = np.nanmin(dist, axis=1)
        np.testing.assert_allclose(got, want, rtol=1e-9)
        # and it is of the order of the cell size sqrt(area)
        size = np.sqrt(healpix_cell_area(LEVEL, ellipsoid=ellipsoid))
        assert np.all((got > 0.7 * size) & (got < 1.3 * size))


def test_leaf_spacing_mixed_set_zuniq_and_isolated_leaf():
    levels, ids = _mixed(4)
    got = leaf_spacing(levels, ids)
    np.testing.assert_array_equal(got, leaf_spacing(zuniq=_zuniq(levels, ids)))
    # a fine leaf next to a coarse one is closer to its neighbours than a coarse one
    assert got[levels == LEVEL + 1].min() < got[levels == LEVEL].min()
    assert np.all(got > 0)
    alone = leaf_spacing(np.array([5]), np.array([100]))
    assert np.isinf(alone).all()
    # the pair of leaves: that distance, the same on both
    pair = leaf_spacing(np.array([6, 6]), np.array([0, 1]))
    assert pair[0] == pair[1] and 0 < pair[0] < 1e6


def test_leaf_spacing_differs_between_sphere_and_wgs84():
    levels, ids = _uniform(3)
    wgs = leaf_spacing(levels, ids, ellipsoid="WGS84")
    sph = leaf_spacing(levels, ids, ellipsoid="sphere")
    assert not np.allclose(wgs, sph, rtol=1e-6)
    assert np.allclose(wgs, sph, rtol=1e-2)  # ... but by a fraction of a percent
    with pytest.raises(ValueError, match="unknown ellipsoid"):
        leaf_spacing(levels, ids, ellipsoid="no-such-body")
    with pytest.raises(TypeError, match="string"):
        leaf_spacing(levels, ids, ellipsoid={"semimajor_axis": 6378137.0})


# ---------------------------------------------------------------- area


@pytest.mark.parametrize("ellipsoid", ["WGS84", "sphere"])
def test_leaf_area_of_a_full_set_is_the_area_of_the_ellipsoid(ellipsoid):
    whole = healpix_cell_area(0, ellipsoid=ellipsoid) * 12
    for level in (0, 1):
        levels = np.full(12 * 4**level, level)
        assert np.isclose(leaf_area(levels, ellipsoid=ellipsoid).sum(), whole, rtol=1e-12)
    # mixed: base cell 0 split to level 1, the others whole
    levels = np.concatenate((np.full(4, 1), np.full(11, 0)))
    ids = np.concatenate((np.arange(4), np.arange(1, 12)))
    area = leaf_area(levels, ellipsoid=ellipsoid)
    assert np.isclose(area.sum(), whole, rtol=1e-12)
    np.testing.assert_allclose(leaf_area(zuniq=_zuniq(levels, ids), ellipsoid=ellipsoid), area)
    assert area[0] * 4 == pytest.approx(area[-1])


def test_leaf_area_wgs84_total_and_sphere_difference():
    levels = np.zeros(12, dtype=int)
    wgs = leaf_area(levels).sum()
    sph = leaf_area(levels, ellipsoid="sphere").sum()
    from pyproj import Geod

    geod = Geod(ellps="WGS84")
    e = np.sqrt(1.0 - (geod.b / geod.a) ** 2)
    surface = 2 * np.pi * geod.a**2 + np.pi * geod.b**2 / e * np.log((1 + e) / (1 - e))
    assert wgs == pytest.approx(surface, rel=1e-9)
    assert sph == pytest.approx(4 * np.pi * authalic_radius("sphere") ** 2, rel=1e-9)
    assert authalic_radius("sphere") == pytest.approx(Geod(ellps="sphere").a)
    assert wgs > sph  # the authalic radius of WGS84 is larger
    assert leaf_area(np.array([3, 5]))[0] == pytest.approx(16 * leaf_area(np.array([5]))[0])


def test_leaf_area_rejects_bad_levels():
    with pytest.raises(ValueError, match="integer"):
        leaf_area(np.array([1.0]))
    with pytest.raises(ValueError, match="between 0 and 29"):
        leaf_area(np.array([30]))
    with pytest.raises(ValueError, match="between 0 and 29"):
        leaf_area(np.array([-1]))
    assert leaf_area(np.array([], dtype=int)).size == 0


def test_operators_stay_unchanged_on_a_mixed_set():
    levels, ids = _mixed(3)
    op = multiorder_filter_operator(levels, ids, sigma_m=15_000.0)
    m = _dense(op)
    assert np.allclose(m.sum(axis=0), 1.0)  # mass conserved ("source" normalisation)


def test_validate_leaves_balanced_false_skips_only_the_balance_check():
    levels, ids = _violation()
    with pytest.raises(ValueError, match="2:1|balance"):
        validate_leaves(levels, ids)
    assert validate_leaves(levels, ids, balanced=False) is None
    assert validate_leaves(zuniq=_zuniq(levels, ids), balanced=False) is None
    # duplicates and overlap are still rejected
    with pytest.raises(ValueError, match="duplicate"):
        validate_leaves(np.r_[levels, levels[:1]], np.r_[ids, ids[:1]], balanced=False)
    with pytest.raises(ValueError, match="inside"):
        validate_leaves(np.r_[levels, levels[:1] + 1], np.r_[ids, 4 * ids[:1]], balanced=False)


def test_geodesics_use_healpix_geo_s_ellipsoid():
    """``geodesic_m`` and ``geod_of`` take the parameters of healpix_geo, not
    PROJ's table: on its sphere (radius 6 370 997 m) a geodesic is the great
    circle of that radius."""
    from healpix_analyse._ellipsoid import geod_of, geodesic_m

    rng = np.random.default_rng(1)
    lon1, lat1 = rng.uniform(-180, 180, 50), rng.uniform(-80, 80, 50)
    lon2, lat2 = rng.uniform(-180, 180, 50), rng.uniform(-80, 80, 50)
    p1, p2, l1, l2 = map(np.radians, (lat1, lat2, lon1, lon2))
    hav = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin((l2 - l1) / 2) ** 2
    great = 2 * 6370997.0 * np.arcsin(np.sqrt(hav))
    np.testing.assert_allclose(geodesic_m(lon1, lat1, lon2, lat2, "Sphere"), great, rtol=1e-9)
    assert geod_of("wgs84").a == 6378137.0
    with pytest.raises(ValueError, match="unknown ellipsoid"):
        geod_of("no-such-ellipsoid")
    with pytest.raises(TypeError, match="string"):
        geodesic_m(lon1, lat1, lon2, lat2, None)


@pytest.mark.parametrize("ellipsoid", ["WGS84", "sphere"])
def test_leaf_spacing_is_the_shortest_hop_of_the_filter(ellipsoid):
    """leaf_spacing and the multi-order distances measure on the same
    ellipsoid: the shortest non-zero hop of the distances is the spacing."""
    levels, ids = _mixed(4)
    spacing = leaf_spacing(levels, ids, ellipsoid=ellipsoid)
    distances = multiorder_obstacle_distances(
        levels, ids, max_distance_m=1.01 * spacing.max(), ellipsoid=ellipsoid
    )
    hop = np.full(ids.size, np.inf)
    off = distances.target != distances.source
    np.minimum.at(hop, distances.target[off], distances.distance[off])
    np.testing.assert_allclose(hop, spacing, rtol=1e-12)


@pytest.mark.parametrize("bad, error", [(None, TypeError), ("no-such-ellipsoid", ValueError)])
def test_leaf_set_functions_check_the_ellipsoid_alike(bad, error):
    levels, ids = _uniform(1)
    lon, lat = np.array([10.0]), np.array([45.0])
    with pytest.raises(error):
        leaf_spacing(levels, ids, ellipsoid=bad)
    with pytest.raises(error):
        leaf_area(levels, ellipsoid=bad)
    with pytest.raises(error):
        leaves_containing(lon, lat, levels, ids, ellipsoid=bad)
