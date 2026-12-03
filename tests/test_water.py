"""Tests of the water tools: fractions, contacts, components, interpolation.

The scenes are leaves of level 5 (cells of about 2 degrees) around lon 5-30,
lat 5-25, with water polygons drawn in longitude and latitude.  References are
independent of the library: the fraction is checked against the area of the
polygon on the ellipsoid (pyproj) and against a fine fraction from sampling
other points; the contacts against the leaves met by walking along the river
with ``leaves_containing``; the interpolation against the cumulative length of
a chain of leaves.
"""

from __future__ import annotations

import numpy as np
import pytest
from healpix_geo import nested
from pyproj import Geod

from healpix_analyse import (
    interpolate_along_water,
    leaf_adjacency,
    leaf_area,
    leaves_containing,
    multiorder_water_distances,
    water_component,
    water_contacts_from_polygons,
    water_fraction_from_mask,
    water_fraction_from_polygons,
)

shapely = pytest.importorskip("shapely")
pytest.importorskip("scipy")

LEVEL = 5


def _region(level=LEVEL, lon=(5, 30), lat=(5, 25)):
    ids = np.arange(12 * 4**level, dtype=np.int64)
    x, y = nested.healpix_to_lonlat(ids.astype(np.uint64), level, ellipsoid="WGS84")
    keep = (x > lon[0]) & (x < lon[1]) & (y > lat[0]) & (y < lat[1])
    ids = ids[keep]
    return np.full(ids.size, level), ids


def _centres(levels, ids):
    lon = np.empty(ids.size)
    lat = np.empty(ids.size)
    for level in np.unique(levels):
        m = levels == level
        lon[m], lat[m] = nested.healpix_to_lonlat(
            ids[m].astype(np.uint64), int(level), ellipsoid="WGS84"
        )
    return lon, lat


def _pairs(first, second):
    return set(zip(first.tolist(), second.tolist()))


# ---------------------------------------------------------------------------
# water fraction
# ---------------------------------------------------------------------------


def test_fraction_conserves_polygon_area_on_the_ellipsoid():
    levels, ids = _region()
    box = shapely.box(8.3, 7.1, 26.9, 21.7)
    fraction = water_fraction_from_polygons(levels, ids, box, refine=6)
    # densified boundary so that parallels are not replaced by geodesics
    lon = np.linspace(8.3, 26.9, 400)
    lat = np.linspace(7.1, 21.7, 400)
    ring_lon = np.concatenate([lon, np.full(400, 26.9), lon[::-1], np.full(400, 8.3)])
    ring_lat = np.concatenate([np.full(400, 7.1), lat, np.full(400, 21.7), lat[::-1]])
    area, _ = Geod(ellps="WGS84").polygon_area_perimeter(ring_lon, ring_lat)
    total = (fraction * leaf_area(levels)).sum()
    assert total == pytest.approx(abs(area), rel=0.01)


def test_fraction_inside_outside_and_range():
    levels, ids = _region()
    fraction = water_fraction_from_polygons(levels, ids, shapely.box(0, 0, 40, 15))
    lon, lat = _centres(levels, ids)
    assert np.all((fraction >= 0) & (fraction <= 1))
    assert np.all(fraction[lat < 12.5] == 1.0)
    assert np.all(fraction[lat > 17.5] == 0.0)
    assert np.any((fraction > 0) & (fraction < 1))


def test_fraction_converges_to_finer_sampling():
    levels, ids = _region()
    tri = shapely.Polygon([(6, 6), (28, 9), (15, 24)])
    coarse = water_fraction_from_polygons(levels, ids, tri, refine=3)
    fine = water_fraction_from_polygons(levels, ids, tri, refine=7)
    assert np.abs(coarse - fine).max() < 0.15
    assert np.abs(coarse - fine).mean() < 0.02
    # the finer one differs from the coarse one: the test has teeth
    assert np.abs(coarse - fine).max() > 0.0


def test_fraction_merges_overlapping_polygons_and_accepts_lists():
    levels, ids = _region()
    a, b = shapely.box(5, 5, 20, 20), shapely.box(10, 5, 30, 25)
    f_list = water_fraction_from_polygons(levels, ids, [a, b])
    f_union = water_fraction_from_polygons(levels, ids, a.union(b))
    np.testing.assert_array_equal(f_list, f_union)
    assert f_list.max() == 1.0


def test_fraction_from_polygons_is_the_mask_fraction_of_the_same_subcells():
    levels, ids = _region()
    tri = shapely.Polygon([(6, 6), (28, 9), (15, 24)])
    refine = 2
    fine_level = LEVEL + refine
    fine_ids = np.arange(12 * 4**fine_level, dtype=np.int64)
    x, y = nested.healpix_to_lonlat(fine_ids.astype(np.uint64), fine_level, ellipsoid="WGS84")
    wet = shapely.contains_xy(tri, x, y)
    from_mask = water_fraction_from_mask(levels, ids, fine_ids, fine_level, wet)
    from_polygon = water_fraction_from_polygons(levels, ids, tri, refine=refine)
    np.testing.assert_allclose(from_mask, from_polygon, atol=1e-12)
    assert 0 < from_mask.sum() < from_mask.size


def test_fraction_from_mask_counts_listed_water_only_and_mixed_levels():
    levels = np.array([1, 2, 2, 2, 2])
    ids = np.array([0, 4, 5, 6, 7])  # level-1 cell 0 and the level-2 children of cell 1
    fine_level = 3
    fine_ids = np.array([0, 1, 2, 16, 17, 18, 19, 20, 21, 22, 23, 24])
    wet = np.array([1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0], dtype=bool)
    got = water_fraction_from_mask(levels, ids, fine_ids, fine_level, wet)
    # cell 0 at level 1 holds 16 level-3 cells: ids 0..15 (two listed wet: 0, 1);
    # level-2 cell 4 holds level-3 ids 16..19: wet are 16, 19; cell 5: 20..23 all wet;
    # cell 6: 24..27 not wet (24 listed dry, others unlisted); cell 7 unlisted.
    np.testing.assert_allclose(got, [2 / 16, 2 / 4, 1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="fine_level"):
        water_fraction_from_mask(np.array([4]), np.array([0]), fine_ids, 3, wet)


def test_fraction_validation():
    levels, ids = _region()
    box = shapely.box(5, 5, 20, 20)
    with pytest.raises(ValueError, match="refine"):
        water_fraction_from_polygons(levels, ids, box, refine=-1)
    with pytest.raises(ValueError, match="29"):
        water_fraction_from_polygons(levels, ids, box, refine=25)
    with pytest.raises(TypeError, match="polygons"):
        water_fraction_from_polygons(levels, ids, [1, 2])


# ---------------------------------------------------------------------------
# contacts
# ---------------------------------------------------------------------------

RIVER_LAT = 14.905  # centre line of a river 0.01 degrees wide, far narrower than a leaf
RIVER = shapely.box(0, RIVER_LAT - 0.005, 40, RIVER_LAT + 0.005)


def _owners_along_river(levels, ids):
    """Pairs of leaves met one after the other when walking along the river."""
    lon = np.arange(5.0, 30.0, 0.002)
    owner = leaves_containing(lon, np.full(lon.size, RIVER_LAT), levels, ids)
    prev, nxt = owner[:-1], owner[1:]
    crossing = (prev != nxt) & (prev >= 0) & (nxt >= 0)
    return {(min(a, b), max(a, b)) for a, b in zip(prev[crossing].tolist(), nxt[crossing].tolist())}


def _mixed_region():
    """Level-5 leaves, those of the river's band east of lon 18 split to level 6."""
    levels, ids = _region()
    lon, lat = _centres(levels, ids)
    split = (lon > 18) & (np.abs(lat - RIVER_LAT) < 3)
    kids = (ids[split, None] * 4 + np.arange(4)).ravel()
    return (
        np.concatenate([levels[~split], np.full(kids.size, LEVEL + 1)]),
        np.concatenate([ids[~split], kids]),
    )


@pytest.mark.parametrize("mixed", [False, True])
def test_river_narrower_than_a_leaf_joins_the_leaves_it_crosses(mixed):
    levels, ids = _mixed_region() if mixed else _region()
    expected = _owners_along_river(levels, ids)
    first, second = water_contacts_from_polygons(levels, ids, RIVER)
    got = _pairs(first, second)
    assert len(expected) > 15
    assert got == expected
    assert np.all(first < second)
    assert np.array_equal(np.lexsort((second, first)), np.arange(first.size))
    # every pair is an edge contact of the leaf set
    adj = leaf_adjacency(levels, ids)
    edge_pairs = _pairs(adj[0][adj[2]], adj[1][adj[2]])
    assert got <= edge_pairs
    if mixed:
        assert any(levels[a] != levels[b] for a, b in got)


@pytest.mark.parametrize("mixed", [False, True])
def test_water_everywhere_joins_every_edge_pair_and_no_corner_pair(mixed):
    levels, ids = _mixed_region() if mixed else _region()
    first, second = water_contacts_from_polygons(levels, ids, shapely.box(0, 0, 40, 40))
    adj = leaf_adjacency(levels, ids)
    assert _pairs(first, second) == _pairs(adj[0][adj[2]], adj[1][adj[2]])
    assert len(adj[0]) > len(first)  # corner contacts exist and are left out
    if mixed:
        assert len({(levels[a], levels[b]) for a, b in zip(first, second)}) > 2


def test_river_contacts_feed_the_distances_and_isolate_the_rest():
    levels, ids = _region()
    first, second = water_contacts_from_polygons(levels, ids, RIVER)
    # keep the leaves the river passes through (their fraction is not needed)
    wet_leaf = np.zeros(levels.size, dtype=bool)
    wet_leaf[first] = wet_leaf[second] = True
    keep = np.flatnonzero(wet_leaf)
    sub_levels, sub_ids = levels[keep], ids[keep]
    f2, s2 = water_contacts_from_polygons(sub_levels, sub_ids, RIVER)
    assert len(f2) == len(first)
    result = multiorder_water_distances(
        sub_levels,
        sub_ids,
        max_distance_m=2e6,
        wet_fraction=np.ones(keep.size),
        water_contacts=(f2, s2),
    )
    # a chain: every leaf has at most two neighbours
    degree = np.bincount(np.concatenate([f2, s2]), minlength=keep.size)
    assert degree.max() == 2
    assert result.n_leaves == keep.size


def test_coast_with_a_closing_line_joins_sea_and_bay_not_dry_neighbours():
    levels, ids = _region()
    lon, lat = _centres(levels, ids)
    sea = shapely.box(0, 0, 40, 12)
    bay = shapely.box(10, 12, 16, 20)  # closed to the sea by the line lat = 12
    polygons = [sea, bay]
    first, second = water_contacts_from_polygons(levels, ids, polygons)
    got = _pairs(first, second)
    adj = leaf_adjacency(levels, ids)
    edge_pairs = _pairs(adj[0][adj[2]], adj[1][adj[2]])
    # sea-sea: both centres well inside the sea -> joined when edge-adjacent
    for a, b in edge_pairs:
        if lat[a] < 9 and lat[b] < 9:
            assert (a, b) in got
        if lat[a] > 22 and lat[b] > 22:
            assert (a, b) not in got
        # land-land pairs outside the bay's columns
        if lat[a] > 15 and lat[b] > 15 and (lon[a] > 20 or lon[b] < 6):
            assert (a, b) not in got
    # the bay is reached through the closing line: a bay leaf is joined to a sea leaf
    fraction = water_fraction_from_polygons(levels, ids, polygons)
    mask = water_component(levels, ids, fraction, (first, second), containing=(20.0, 6.0))
    bay_leaf = int(leaves_containing(np.float64(13.0), np.float64(17.0), levels, ids))
    assert mask[bay_leaf]


def test_separated_bay_is_not_joined_to_the_sea():
    levels, ids = _region()
    sea = shapely.box(0, 0, 40, 9)
    pond = shapely.box(10, 16, 16, 20)  # a leaf-wide strip of land lies between
    polygons = [sea, pond]
    first, second = water_contacts_from_polygons(levels, ids, polygons)
    fraction = water_fraction_from_polygons(levels, ids, polygons)
    in_sea = water_component(levels, ids, fraction, (first, second), containing=(20.0, 6.0))
    pond_leaf = int(leaves_containing(np.float64(13.0), np.float64(18.0), levels, ids))
    assert fraction[pond_leaf] > 0
    assert not in_sea[pond_leaf]
    both = water_component(levels, ids, fraction, (first, second), containing=(13.0, 18.0))
    assert both[pond_leaf] and not both[in_sea].any()


def _vertex_scene():
    """Four leaves around an interior vertex, with a water triangle in each of two
    opposite leaves, pointing at the vertex: the bodies touch there and nowhere else."""
    levels, ids = _region()
    vid = np.asarray(nested.vertex_indices(ids.astype(np.uint64), LEVEL)).astype(np.int64)
    vlon, vlat = nested.vertices(ids.astype(np.uint64), LEVEL, ellipsoid="WGS84")
    vlon, vlat = np.asarray(vlon), np.asarray(vlat)
    uniq, inverse, count = np.unique(vid, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(vid.shape)
    clon, clat = _centres(levels, ids)
    target = 12.0
    best = None
    for k in np.flatnonzero(count == 4):
        rows, cols = np.nonzero(inverse == k)
        if abs(vlat[rows[0], cols[0]] - target) < 3 and 8 < vlon[rows[0], cols[0]] < 25:
            best = (k, rows, cols)
            break
    assert best is not None
    _, rows, cols = best
    v = np.array([vlon[rows[0], cols[0]], vlat[rows[0], cols[0]]])
    adj = leaf_adjacency(levels, ids)
    edge_pairs = _pairs(adj[0][adj[2]], adj[1][adj[2]])
    leaves = rows.tolist()
    diagonal = [
        (a, b)
        for a in leaves
        for b in leaves
        if a < b and (a, b) not in edge_pairs and (min(a, b), max(a, b)) in _pairs(adj[0], adj[1])
    ]
    assert len(diagonal) == 2
    triangles = []
    for a in diagonal[0]:
        c = np.array([clon[a], clat[a]])
        d = c - v
        perp = np.array([-d[1], d[0]])
        triangles.append(
            shapely.Polygon(
                [tuple(v), tuple(v + 0.75 * d + 0.18 * perp), tuple(v + 0.75 * d - 0.18 * perp)]
            )
        )
    return levels, ids, leaves, diagonal[0], triangles


def test_two_water_bodies_touching_at_a_land_vertex_are_not_joined():
    levels, ids, leaves, diagonal, triangles = _vertex_scene()
    wet = water_fraction_from_polygons(levels, ids, triangles, refine=5)
    others = [x for x in leaves if x not in diagonal]
    assert wet[list(diagonal)].min() > 0  # each leaf holds one body
    assert wet[others].max() == 0  # the other two leaves are dry
    first, second = water_contacts_from_polygons(levels, ids, triangles)
    assert len(first) == 0
    # without the shortening of the edge, the vertex itself would join them
    f0, s0 = water_contacts_from_polygons(levels, ids, triangles, end_margin=0.0)
    assert len(f0) > 0
    # and the filter on the water fraction removes pairs with a dry leaf
    f1, s1 = water_contacts_from_polygons(levels, ids, triangles, end_margin=0.0, wet_fraction=wet)
    assert len(f1) == 0
    # the diagonal pair (corner contact only) is never joined
    assert (min(diagonal), max(diagonal)) not in _pairs(f0, s0)


def test_wet_fraction_drops_pairs_with_a_dry_leaf():
    levels, ids = _region()
    first, second = water_contacts_from_polygons(levels, ids, RIVER)
    wet = np.ones(levels.size)
    dry = int(first[3])
    wet[dry] = 0.0
    f, s = water_contacts_from_polygons(levels, ids, RIVER, wet_fraction=wet)
    kept = _pairs(f, s)
    assert kept == {p for p in _pairs(first, second) if dry not in p}
    assert len(kept) < len(first)


def test_contacts_validation_and_zuniq():
    levels, ids = _region()
    with pytest.raises(ValueError, match="edge_points"):
        water_contacts_from_polygons(levels, ids, RIVER, edge_points=0)
    with pytest.raises(ValueError, match="end_margin"):
        water_contacts_from_polygons(levels, ids, RIVER, end_margin=0.6)
    with pytest.raises(ValueError, match="wet_fraction"):
        water_contacts_from_polygons(levels, ids, RIVER, wet_fraction=np.ones(3))
    zuniq = np.asarray(nested.to_zuniq(ids.astype(np.uint64), levels.astype(np.uint8)))
    a = water_contacts_from_polygons(levels, ids, RIVER)
    b = water_contacts_from_polygons(zuniq=zuniq, polygons=RIVER)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    # no water, no pair
    none = water_contacts_from_polygons(levels, ids, shapely.box(60, 60, 61, 61))
    assert none[0].size == 0 and none[1].size == 0


def test_shapely_missing_message(monkeypatch):
    import builtins

    real = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name == "shapely":
            raise ImportError("no shapely")
        return real(name, *args, **kwargs)

    levels, ids = _region()
    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(ImportError, match=r"healpix-analyse\[water\]"):
        water_fraction_from_polygons(levels, ids, RIVER)


# ---------------------------------------------------------------------------
# component
# ---------------------------------------------------------------------------


def _toy_graph():
    """Seven leaves of level 5: chain 0-1-2, chain 3-4, leaf 5 alone, leaf 6 dry."""
    levels, ids = _region()
    levels, ids = levels[:7], ids[:7]
    wet = np.array([1, 0.5, 0.2, 1, 1, 1, 0.0])
    # 2-6 and 6-5 go through a dry leaf: they must not join leaf 5 to the chain 0-1-2
    contacts = (np.array([0, 1, 3, 2, 5]), np.array([1, 2, 4, 6, 6]))
    return levels, ids, wet, contacts


def test_component_largest_by_wet_area_and_by_point():
    levels, ids, wet, contacts = _toy_graph()
    mask = water_component(levels, ids, wet, contacts)
    # chain 0-1-2 has 1.7 leaf areas of water, chain 3-4 has 2.0 -> chain 3-4
    assert mask.tolist() == [False, False, False, True, True, False, False]
    lon, lat = _centres(levels, ids)
    first = water_component(levels, ids, wet, contacts, containing=(lon[2], lat[2]))
    assert first.tolist() == [True, True, True, False, False, False, False]
    alone = water_component(levels, ids, wet, contacts, containing=(lon[5], lat[5]))
    assert alone.tolist() == [False] * 5 + [True, False]
    with pytest.raises(ValueError, match="dry"):
        water_component(levels, ids, wet, contacts, containing=(lon[6], lat[6]))
    with pytest.raises(ValueError, match="no leaf"):
        water_component(levels, ids, wet, contacts, containing=(-120.0, -40.0))


def test_component_largest_counts_area_not_leaves():
    levels, ids = _region()
    # leaf 0 alone with a level-4 leaf: area decides, not the number of leaves
    parent_of_first = ids[0] >> 2
    keep = np.array([i for i in range(levels.size) if ids[i] >> 2 != parent_of_first])[:3]
    lv = np.concatenate([[4], levels[keep]])
    cid = np.concatenate([[parent_of_first], ids[keep]])
    wet = np.ones(4)
    contacts = (np.array([1]), np.array([2]))  # two level-5 leaves joined; the level-4 leaf alone
    mask = water_component(lv, cid, wet, contacts)
    # one level-4 leaf = 4 level-5 leaves of area > two level-5 leaves
    assert mask.tolist() == [True, False, False, False]


def test_component_validation():
    levels, ids, wet, contacts = _toy_graph()
    with pytest.raises(ValueError, match="wet_fraction"):
        water_component(levels, ids, wet[:3], contacts)
    with pytest.raises(ValueError, match="positions"):
        water_component(levels, ids, wet, (np.array([0]), np.array([99])))
    with pytest.raises(ValueError, match="holds water"):
        water_component(levels, ids, np.zeros(7), contacts)


# ---------------------------------------------------------------------------
# interpolation along water
# ---------------------------------------------------------------------------


def _chain():
    """The leaves of the river, ordered along it, and their cumulative length (m)."""
    levels, ids = _region()
    first, second = water_contacts_from_polygons(levels, ids, RIVER)
    on = np.unique(np.concatenate([first, second]))
    remap = -np.ones(levels.size, dtype=np.int64)
    remap[on] = np.arange(on.size)
    levels, ids = levels[on], ids[on]
    first, second = remap[first], remap[second]
    lon, lat = _centres(levels, ids)
    order = np.argsort(lon)
    geod = Geod(ellps="WGS84")
    steps = geod.inv(lon[order][:-1], lat[order][:-1], lon[order][1:], lat[order][1:])[2]
    position = np.empty(levels.size)
    position[order] = np.concatenate([[0.0], np.cumsum(steps)])
    # the chain is a path: consecutive leaves are exactly the contacts
    pairs = {(min(order[i], order[i + 1]), max(order[i], order[i + 1])) for i in range(on.size - 1)}
    assert pairs == _pairs(first, second)
    distances = multiorder_water_distances(
        levels,
        ids,
        max_distance_m=1e7,
        wet_fraction=np.ones(levels.size),
        water_contacts=(first, second),
    )
    return distances, position, order


def test_interpolation_is_linear_in_water_distance_and_constant_beyond():
    distances, position, order = _chain()
    n = distances.n_leaves
    a, b, c = int(order[3]), int(order[10]), int(order[15])
    values = np.array([10.0, 40.0, 5.0])
    out = interpolate_along_water(distances, np.array([a, b, c]), values)
    expected = np.interp(position, position[[a, b, c]], values)  # np.interp holds the ends
    np.testing.assert_allclose(out, expected, rtol=1e-9)
    assert out[order[0]] == 10.0 and out[order[-1]] == 5.0
    assert out.shape == (n,)
    # strictly between the known leaves it is neither end value
    inner = order[5:9]
    assert np.all((out[inner] > 10.0) & (out[inner] < 40.0))
    # a known leaf keeps its value
    assert out[a] == 10.0 and out[b] == 40.0 and out[c] == 5.0


def test_interpolation_with_one_known_leaf_and_nan_out_of_reach():
    distances, position, order = _chain()
    out = interpolate_along_water(distances, np.array([int(order[4])]), np.array([7.0]))
    np.testing.assert_array_equal(out, 7.0)
    # a short reach leaves the far leaves without a known leaf nearby
    short = multiorder_water_distances(
        distances.levels,
        distances.cell_ids,
        max_distance_m=3e5,
        wet_fraction=np.ones(distances.n_leaves),
        water_contacts=_chain_contacts(distances),
    )
    out = interpolate_along_water(short, np.array([int(order[4])]), np.array([7.0]))
    assert np.isnan(out[order[-1]]) and out[order[4]] == 7.0
    assert 0 < np.isfinite(out).sum() < out.size


def _chain_contacts(distances):
    first, second = water_contacts_from_polygons(distances.levels, distances.cell_ids, RIVER)
    return first, second


def test_complex_values_interpolate_amplitude_and_unwrapped_phase():
    distances, position, order = _chain()
    a, b = int(order[2]), int(order[12])
    values = np.array([1.0 * np.exp(1j * np.radians(170)), 3.0 * np.exp(-1j * np.radians(170))])
    out = interpolate_along_water(distances, np.array([a, b]), values)
    w = (position - position[a]) / (position[b] - position[a])
    inner = order[3:12]
    amplitude = 1.0 + 2.0 * w[inner]
    # the shorter arc from 170 to 190 degrees (-170) passes through 180
    phase = np.radians(170 + 20 * w[inner])
    np.testing.assert_allclose(np.abs(out[inner]), amplitude, rtol=1e-9)
    np.testing.assert_allclose(np.exp(1j * np.angle(out[inner])), np.exp(1j * phase), atol=1e-9)
    # the middle leaf is near phase 180 degrees, not 0 (what a plain complex mean would give
    # in amplitude and direction)
    middle = int(order[3 + np.argmin(np.abs(w[inner] - 0.5))])
    assert abs(np.angle(out[middle] * np.exp(-1j * np.pi))) < np.radians(10)
    # beyond the known leaves: nearest value, complex
    assert out[order[0]] == values[0] and out[order[-1]] == values[1]
    assert np.iscomplexobj(out)


def test_interpolation_validation():
    distances, position, order = _chain()
    with pytest.raises(ValueError, match="unique"):
        interpolate_along_water(distances, np.array([1, 1]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="shape"):
        interpolate_along_water(distances, np.array([1, 2]), np.array([1.0]))
    with pytest.raises(ValueError, match="lie in"):
        interpolate_along_water(distances, np.array([10_000]), np.array([1.0]))
    with pytest.raises(ValueError, match="non-empty"):
        interpolate_along_water(distances, np.array([], dtype=int), np.array([]))
