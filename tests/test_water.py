"""Tests of the water tools: fractions, contacts, components, interpolation.

The scenes are leaves of level 5 (cells of about 2 degrees) around lon 5-30,
lat 5-25, with water polygons drawn in longitude and latitude.  References are
independent of the library: the fraction is checked against the area of the
polygon on the ellipsoid (pyproj) and against a finer sampling; the contacts
against the leaves met by walking along the river with ``leaves_containing``;
the interpolation against the cumulative length of a chain of leaves and against
the equations of the harmonic field (Kirchhoff's law at every free leaf).
"""

from __future__ import annotations

import numpy as np
import pytest
from healpix_geo import nested
from pyproj import Geod
from scipy.sparse import csr_matrix

from healpix_analyse import (
    interpolate_along_water,
    leaf_adjacency,
    leaf_area,
    leaves_containing,
    multiorder_filter_operator,
    multiorder_water_distances,
    renumber_water_contacts,
    water_component,
    water_contacts_from_polygons,
    water_fraction_from_mask,
    water_fraction_from_polygons,
)

shapely = pytest.importorskip("shapely")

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
    return (lon + 180.0) % 360.0 - 180.0, lat


def _pairs(first, second):
    return set(zip(first.tolist(), second.tolist()))


def _edge_pairs(levels, ids):
    adj = leaf_adjacency(levels, ids)
    return _pairs(adj[0][adj[2]], adj[1][adj[2]])


# ---------------------------------------------------------------------------
# water fraction
# ---------------------------------------------------------------------------


def test_fraction_conserves_polygon_area_on_the_ellipsoid():
    levels, ids = _region()
    box = shapely.box(8.3, 7.1, 26.9, 21.7)
    fraction = water_fraction_from_polygons(levels, ids, polygons=box, refine=6)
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
    fraction = water_fraction_from_polygons(levels, ids, polygons=shapely.box(0, 0, 40, 15))
    lon, lat = _centres(levels, ids)
    assert np.all((fraction >= 0) & (fraction <= 1))
    assert np.all(fraction[lat < 12.5] == 1.0)
    assert np.all(fraction[lat > 17.5] == 0.0)
    assert np.any((fraction > 0) & (fraction < 1))


def test_fraction_converges_to_finer_sampling():
    levels, ids = _region()
    tri = shapely.Polygon([(6, 6), (28, 9), (15, 24)])
    coarse = water_fraction_from_polygons(levels, ids, polygons=tri, refine=3)
    fine = water_fraction_from_polygons(levels, ids, polygons=tri, refine=7)
    assert np.abs(coarse - fine).max() < 0.15
    assert np.abs(coarse - fine).mean() < 0.02
    assert np.abs(coarse - fine).max() > 0.0  # the finer one differs: the test has teeth


def test_fraction_merges_overlapping_polygons_and_accepts_lists():
    levels, ids = _region()
    a, b = shapely.box(5, 5, 20, 20), shapely.box(10, 5, 30, 25)
    f_list = water_fraction_from_polygons(levels, ids, polygons=[a, b])
    f_union = water_fraction_from_polygons(levels, ids, polygons=a.union(b))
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
    from_polygon = water_fraction_from_polygons(levels, ids, polygons=tri, refine=refine)
    sampled = from_polygon > 0.5 / 4**refine  # leaves above the floor are the sampled ones
    np.testing.assert_allclose(from_mask[sampled], from_polygon[sampled], atol=1e-12)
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


def test_fraction_from_mask_refuses_conflicts_and_out_of_range_ids():
    levels, ids = np.array([1]), np.array([0])
    with pytest.raises(ValueError, match="both as water and as dry"):
        water_fraction_from_mask(levels, ids, np.array([3, 3]), 2, np.array([True, False]))
    with pytest.raises(ValueError, match="out of range"):
        water_fraction_from_mask(levels, ids, np.array([12 * 16]), 2, np.array([True]))
    with pytest.raises(ValueError, match="out of range"):
        water_fraction_from_mask(levels, ids, np.array([-1]), 2, np.array([True]))
    with pytest.raises(ValueError, match="required"):
        water_fraction_from_mask(levels, ids)
    # a repeated id with the same value is fine
    got = water_fraction_from_mask(levels, ids, np.array([3, 3]), 2, np.array([True, True]))
    np.testing.assert_allclose(got, [1 / 4])


def test_fraction_validation_and_api():
    levels, ids = _region()
    box = shapely.box(5, 5, 20, 20)
    with pytest.raises(ValueError, match="refine"):
        water_fraction_from_polygons(levels, ids, polygons=box, refine=-1)
    with pytest.raises(ValueError, match="29"):
        water_fraction_from_polygons(levels, ids, polygons=box, refine=25)
    with pytest.raises(TypeError, match="polygons"):
        water_fraction_from_polygons(levels, ids, polygons=[1, 2])
    with pytest.raises(ValueError, match="polygons.*required"):
        water_fraction_from_polygons(levels, ids)
    with pytest.raises(ValueError, match="polygons.*required"):
        water_contacts_from_polygons(levels, ids)
    # any spelling of the ellipsoid
    np.testing.assert_array_equal(
        water_fraction_from_polygons(levels, ids, polygons=box, ellipsoid="wgs84"),
        water_fraction_from_polygons(levels, ids, polygons=box, ellipsoid="WGS84"),
    )
    zuniq = np.asarray(nested.to_zuniq(ids.astype(np.uint64), levels.astype(np.uint8)))
    np.testing.assert_array_equal(
        water_fraction_from_polygons(zuniq=zuniq, polygons=box),
        water_fraction_from_polygons(levels, ids, polygons=box),
    )
    with pytest.raises(ValueError, match="not both"):
        water_fraction_from_polygons(levels, ids, zuniq=zuniq, polygons=box)


def test_fractions_do_not_need_a_balanced_set_but_refuse_overlaps():
    levels, ids = _region()
    grand = ids[0] * 16 + np.arange(16)  # the level-5 leaf 0 split two levels down: unbalanced
    unbalanced_levels = np.concatenate([levels[1:], np.full(16, LEVEL + 2)])
    unbalanced_ids = np.concatenate([ids[1:], grand])
    box = shapely.box(0, 0, 40, 15)
    water_fraction_from_polygons(unbalanced_levels, unbalanced_ids, polygons=box)
    water_fraction_from_mask(unbalanced_levels, unbalanced_ids, grand, LEVEL + 2, grand >= 0)
    with pytest.raises(ValueError, match="2:1"):
        water_contacts_from_polygons(unbalanced_levels, unbalanced_ids, polygons=box)
    twice = np.concatenate([ids, ids[:1]])
    with pytest.raises(ValueError, match="duplicate"):
        water_fraction_from_polygons(np.full(twice.size, LEVEL), twice, polygons=box)
    inside = np.concatenate([levels, [LEVEL + 1]]), np.concatenate([ids, [ids[0] * 4]])
    with pytest.raises(ValueError, match="overlap"):
        water_fraction_from_polygons(*inside, polygons=box)


# ---------------------------------------------------------------------------
# narrow rivers: fractions, contacts and the operator
# ---------------------------------------------------------------------------

RIVER_LAT = 14.905  # centre line of a river far narrower than a leaf


def _river(width_deg):
    return shapely.box(0, RIVER_LAT - width_deg / 2, 40, RIVER_LAT + width_deg / 2)


RIVER = _river(0.01)


def _owners_along_river(levels, ids):
    """Leaves met, in order, when walking along the river's centre line."""
    lon = np.arange(5.0, 30.0, 0.002)
    return leaves_containing(lon, np.full(lon.size, RIVER_LAT), levels, ids)


def _owner_pairs(levels, ids):
    owner = _owners_along_river(levels, ids)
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
    expected = _owner_pairs(levels, ids)
    first, second = water_contacts_from_polygons(levels, ids, polygons=RIVER)
    got = _pairs(first, second)
    assert len(expected) > 15
    assert got == expected
    assert np.all(first < second)
    assert np.array_equal(np.lexsort((second, first)), np.arange(first.size))
    assert got <= _edge_pairs(levels, ids)
    if mixed:
        assert any(levels[a] != levels[b] for a, b in got)


@pytest.mark.parametrize("mixed", [False, True])
def test_water_everywhere_joins_every_edge_pair_and_no_corner_pair(mixed):
    levels, ids = _mixed_region() if mixed else _region()
    first, second = water_contacts_from_polygons(levels, ids, polygons=shapely.box(0, 0, 40, 40))
    adj = leaf_adjacency(levels, ids)
    assert _pairs(first, second) == _edge_pairs(levels, ids)
    assert len(adj[0]) > len(first)  # corner contacts exist and are left out
    if mixed:
        assert len({(levels[a], levels[b]) for a, b in zip(first, second)}) > 2


@pytest.mark.parametrize("width", [0.0003, 0.002, 0.01])  # 33 m, 220 m, 1.1 km
def test_narrow_river_end_to_end_fraction_contacts_distances_operator(width):
    levels, ids = _region(level=6)
    river = _river(width)
    owner = _owners_along_river(levels, ids)
    crossed = np.unique(owner[owner >= 0])
    fraction = water_fraction_from_polygons(levels, ids, polygons=river)
    # every leaf the river crosses is wet, however narrow the river is
    assert fraction[crossed].min() > 0
    wet = fraction > 0
    assert set(np.flatnonzero(wet)) >= set(crossed.tolist())
    assert wet.sum() <= crossed.size + 3
    contacts = water_contacts_from_polygons(levels, ids, polygons=river)
    got = _pairs(*contacts)
    expected = _owner_pairs(levels, ids)
    assert expected <= got
    if width < 0.005:
        assert got == expected
    # the pipeline of the documentation: keep the wet leaves, renumber, distances, operator
    (first, second), new = renumber_water_contacts(contacts, wet)
    sub_levels, sub_ids, sub_fraction = levels[wet], ids[wet], fraction[wet]
    assert first.size >= crossed.size - 1  # the leaves are joined along the river
    distances = multiorder_water_distances(
        sub_levels,
        sub_ids,
        max_distance_m=4e6,
        wet_fraction=sub_fraction,
        water_contacts=(first, second),
    )
    start = int(new[crossed[0]])
    reached, metres = distances.distances_from(start)
    assert reached.size == sub_levels.size  # the whole river is reached from one end
    assert np.all(np.isfinite(metres))
    operator = multiorder_filter_operator(
        sub_levels,
        sub_ids,
        sigma_m=2e5,
        wet_fraction=sub_fraction,
        water_contacts=(first, second),
    )
    matrix = csr_matrix(
        (operator.weights, operator.column_indices, operator.row_offsets),
        shape=(sub_levels.size,) * 2,
    )
    # mass moves between every pair of contacted leaves, in both directions
    assert np.all(matrix[first, second] > 0) and np.all(matrix[second, first] > 0)
    mass = np.zeros(sub_levels.size)
    mass[start] = 1.0
    spread = matrix @ mass
    assert spread.sum() == pytest.approx(1.0, rel=1e-9)  # conserved
    assert np.count_nonzero(spread) > 3


def test_coast_with_a_closing_line_joins_sea_and_bay_not_dry_neighbours():
    levels, ids = _region()
    lon, lat = _centres(levels, ids)
    sea = shapely.box(0, 0, 40, 12)
    bay = shapely.box(10, 12, 16, 20)  # closed to the sea by the line lat = 12
    polygons = [sea, bay]
    first, second = water_contacts_from_polygons(levels, ids, polygons=polygons)
    got = _pairs(first, second)
    edge_pairs = _edge_pairs(levels, ids)
    for a, b in edge_pairs:
        if lat[a] < 9 and lat[b] < 9:  # sea-sea
            assert (a, b) in got
        if lat[a] > 22 and lat[b] > 22:
            assert (a, b) not in got
        if lat[a] > 15 and lat[b] > 15 and (lon[a] > 20 or lon[b] < 6):  # land-land
            assert (a, b) not in got
    fraction = water_fraction_from_polygons(levels, ids, polygons=polygons)
    mask = water_component(
        levels,
        ids,
        wet_fraction=fraction,
        water_contacts=(first, second),
        containing=(20.0, 6.0),
    )
    bay_leaf = int(leaves_containing(np.float64(13.0), np.float64(17.0), levels, ids))
    assert mask[bay_leaf]  # the bay is reached through the closing line


def test_separated_pond_is_not_joined_to_the_sea():
    levels, ids = _region()
    sea = shapely.box(0, 0, 40, 9)
    pond = shapely.box(10, 16, 16, 20)  # a leaf-wide strip of land lies between
    polygons = [sea, pond]
    contacts = water_contacts_from_polygons(levels, ids, polygons=polygons)
    fraction = water_fraction_from_polygons(levels, ids, polygons=polygons)
    kw = {"wet_fraction": fraction, "water_contacts": contacts}
    in_sea = water_component(levels, ids, containing=(20.0, 6.0), **kw)
    pond_leaf = int(leaves_containing(np.float64(13.0), np.float64(18.0), levels, ids))
    assert fraction[pond_leaf] > 0
    assert not in_sea[pond_leaf]
    both = water_component(levels, ids, containing=(13.0, 18.0), **kw)
    assert both[pond_leaf] and not both[in_sea].any()


def _vertex_scene():
    """Four leaves around an interior vertex, and the vertex.

    Returns ``levels, ids, leaves, diagonal, vertex`` where ``diagonal`` is the pair
    of opposite leaves (corner contact only).
    """
    levels, ids = _region()
    vid = np.asarray(nested.vertex_indices(ids.astype(np.uint64), LEVEL)).astype(np.int64)
    vlon, vlat = nested.vertices(ids.astype(np.uint64), LEVEL, ellipsoid="WGS84")
    vlon, vlat = np.asarray(vlon), np.asarray(vlat)
    _, inverse, count = np.unique(vid, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(vid.shape)
    for k in np.flatnonzero(count == 4):
        rows, cols = np.nonzero(inverse == k)
        if abs(vlat[rows[0], cols[0]] - 12.0) < 3 and 8 < vlon[rows[0], cols[0]] < 25:
            break
    else:
        raise AssertionError("no vertex found")
    v = np.array([vlon[rows[0], cols[0]], vlat[rows[0], cols[0]]])
    adj = leaf_adjacency(levels, ids)
    edge_pairs = _edge_pairs(levels, ids)
    leaves = rows.tolist()
    diagonal = [
        (a, b)
        for a in leaves
        for b in leaves
        if a < b and (a, b) not in edge_pairs and (a, b) in _pairs(adj[0], adj[1])
    ]
    assert len(diagonal) == 2
    return levels, ids, leaves, diagonal[0], v


def test_two_water_bodies_touching_at_a_land_vertex_are_not_joined():
    levels, ids, leaves, diagonal, v = _vertex_scene()
    clon, clat = _centres(levels, ids)
    triangles = []
    for a in diagonal:  # a triangle in each opposite leaf, pointing at the vertex
        d = np.array([clon[a], clat[a]]) - v
        perp = np.array([-d[1], d[0]])
        corners = [tuple(v), tuple(v + 0.75 * d + 0.18 * perp), tuple(v + 0.75 * d - 0.18 * perp)]
        triangles.append(shapely.Polygon(corners))
    wet = water_fraction_from_polygons(levels, ids, polygons=triangles, refine=5)
    others = [x for x in leaves if x not in diagonal]
    assert wet[list(diagonal)].min() > 0  # each leaf holds one body
    assert wet[others].max() == 0  # the other two leaves are dry
    first, second = water_contacts_from_polygons(levels, ids, polygons=triangles)
    assert len(first) == 0
    # without the shortening of the edge ends, the vertex itself would meet the edges,
    # but water does not enter the leaf on the other side: still no pair
    f0, s0 = water_contacts_from_polygons(levels, ids, polygons=triangles, end_margin=0.0)
    assert len(f0) == 0
    # a body that does enter the neighbouring leaf, touching the edge only at the vertex's end:
    # two triangles in the two leaves on one side of an edge, meeting at its end
    a, b = [p for p in _edge_pairs(levels, ids) if p[0] in leaves and p[1] in leaves][0]
    tri = []
    for x in (a, b):
        d = np.array([clon[x], clat[x]]) - v
        perp = np.array([-d[1], d[0]])
        tri.append(
            shapely.Polygon(
                [tuple(v), tuple(v + 0.75 * d + 0.18 * perp), tuple(v + 0.75 * d - 0.18 * perp)]
            )
        )
    assert water_contacts_from_polygons(levels, ids, polygons=tri)[0].size == 0
    assert water_contacts_from_polygons(levels, ids, polygons=tri, end_margin=0.0)[0].size >= 1


def test_a_river_through_a_vertex_joins_the_leaves_around_it():
    levels, ids, leaves, diagonal, v = _vertex_scene()
    river = shapely.box(v[0] - 6, v[1] - 5e-4, v[0] + 6, v[1] + 5e-4)  # strictly covers v
    first, second = water_contacts_from_polygons(levels, ids, polygons=river)
    around = {p for p in _edge_pairs(levels, ids) if p[0] in leaves and p[1] in leaves}
    assert len(around) == 4
    assert around <= _pairs(first, second)
    # a river that stops short of the vertex does not join the edge that ends there
    short = shapely.box(v[0] - 6, v[1] - 5e-4, v[0] - 1e-3, v[1] + 5e-4)
    f2, s2 = water_contacts_from_polygons(levels, ids, polygons=short)
    assert not (around <= _pairs(f2, s2))


def test_water_inside_one_leaf_joins_it_to_nobody():
    levels, ids = _region()
    corners = np.asarray(nested.vertices(ids[:1].astype(np.uint64), LEVEL, ellipsoid="WGS84"))
    pond = shapely.Polygon(corners.reshape(2, 4).T).buffer(-0.2)
    assert not pond.is_empty
    assert water_fraction_from_polygons(levels, ids, polygons=pond)[0] > 0
    first, second = water_contacts_from_polygons(levels, ids, polygons=pond)
    assert first.size == 0
    # a polygon lying along an edge, in one leaf only, joins no pair either
    lon, lat = _centres(levels, ids)
    side = shapely.Polygon(corners.reshape(2, 4).T).buffer(-0.001)
    assert water_contacts_from_polygons(levels, ids, polygons=side)[0].size == 0


def test_contacts_validation_and_zuniq():
    levels, ids = _region()
    with pytest.raises(ValueError, match="edge_points"):
        water_contacts_from_polygons(levels, ids, polygons=RIVER, edge_points=0)
    with pytest.raises(ValueError, match="end_margin"):
        water_contacts_from_polygons(levels, ids, polygons=RIVER, end_margin=-0.1)
    with pytest.raises(ValueError, match="end_margin"):  # 0.2 * 8 segments overshoots the edge
        water_contacts_from_polygons(levels, ids, polygons=RIVER, end_margin=0.2)
    water_contacts_from_polygons(levels, ids, polygons=RIVER, end_margin=0.1)
    zuniq = np.asarray(nested.to_zuniq(ids.astype(np.uint64), levels.astype(np.uint8)))
    a = water_contacts_from_polygons(levels, ids, polygons=RIVER)
    b = water_contacts_from_polygons(zuniq=zuniq, polygons=RIVER)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    none = water_contacts_from_polygons(levels, ids, polygons=shapely.box(60, 60, 61, 61))
    assert none[0].size == 0 and none[1].size == 0


def test_renumber_water_contacts():
    contacts = (np.array([0, 1, 2, 4]), np.array([1, 2, 4, 5]))
    keep = np.array([False, True, True, False, True, True])
    (first, second), new = renumber_water_contacts(contacts, keep)
    assert new.tolist() == [-1, 0, 1, -1, 2, 3]
    assert first.tolist() == [0, 1, 2] and second.tolist() == [1, 2, 3]
    with pytest.raises(ValueError, match="boolean"):
        renumber_water_contacts(contacts, np.array([0, 1]))
    with pytest.raises(ValueError, match="positions"):
        renumber_water_contacts((np.array([0]), np.array([9])), keep)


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
        water_fraction_from_polygons(levels, ids, polygons=RIVER)


# ---------------------------------------------------------------------------
# antimeridian
# ---------------------------------------------------------------------------


def _antimeridian_leaves(level=6):
    ids = np.arange(12 * 4**level, dtype=np.int64)
    x, y = nested.healpix_to_lonlat(ids.astype(np.uint64), level, ellipsoid="WGS84")
    x = (x + 180.0) % 360.0 - 180.0
    keep = ((x > 165) | (x < -165) | np.isclose(x, 180.0)) & (y > 5) & (y < 25)
    ids = ids[keep]
    return np.full(ids.size, level), ids


def test_no_false_contacts_across_the_antimeridian_for_water_far_away():
    levels, ids = _antimeridian_leaves()
    lon, _ = _centres(levels, ids)
    assert (lon > 0).any() and (lon < 0).any()
    far = shapely.box(140, 5, 145, 25)
    first, second = water_contacts_from_polygons(levels, ids, polygons=far)
    assert first.size == 0
    assert water_fraction_from_polygons(levels, ids, polygons=far).max() == 0.0


def test_water_on_both_sides_of_the_antimeridian_joins_and_fills_straddling_leaves():
    levels, ids = _antimeridian_leaves()
    lon, lat = _centres(levels, ids)
    east = shapely.box(165, 8, 180, 22)
    west = shapely.box(-180, 8, -165, 22)  # the same band, split at the antimeridian
    fraction = water_fraction_from_polygons(levels, ids, polygons=[east, west])
    inner = (lat > 11) & (lat < 19) & (np.abs(lon) > 169)
    assert np.all(fraction[inner] == 1.0)
    first, second = water_contacts_from_polygons(levels, ids, polygons=[east, west])
    pairs = _edge_pairs(levels, ids)
    wet_pairs = {p for p in pairs if inner[p[0]] and inner[p[1]]}
    assert wet_pairs <= _pairs(first, second)
    across = [(a, b) for a, b in zip(first, second) if (lon[a] > 0) != (lon[b] > 0)]
    assert across  # leaves on the two sides of the antimeridian are joined
    # the river version: a river along lat 14.9 through the antimeridian
    river = [shapely.box(165, 14.895, 180, 14.905), shapely.box(-180, 14.895, -165, 14.905)]
    f2, s2 = water_contacts_from_polygons(levels, ids, polygons=river)
    assert any((lon[a] > 0) != (lon[b] > 0) for a, b in zip(f2, s2))


def test_leaves_straddling_the_antimeridian_are_drawn_on_their_own_side():
    levels, ids = _antimeridian_leaves()
    lon, lat = _centres(levels, ids)
    near = shapely.box(168, 5, 172, 25)  # a leaf drawn the long way round would cross it
    straddle = np.abs(lon) > 177.5
    assert straddle.any()
    assert np.all(water_fraction_from_polygons(levels, ids, polygons=near)[straddle] == 0.0)
    first, second = water_contacts_from_polygons(levels, ids, polygons=near)
    assert first.size > 0
    assert np.all(
        (lon[first] > 160) & (lon[first] < 176) & (lon[second] > 160) & (lon[second] < 176)
    )


def test_leaves_around_the_zero_meridian_are_not_drawn_across_the_globe():
    level = 6
    ids = np.arange(12 * 4**level, dtype=np.int64)
    x, y = nested.healpix_to_lonlat(ids.astype(np.uint64), level, ellipsoid="WGS84")
    x = (x + 180.0) % 360.0 - 180.0
    ids = ids[(np.abs(x) < 12) & (y > 5) & (y < 25)]
    levels = np.full(ids.size, level)
    lon, lat = _centres(levels, ids)
    assert (lon > 0).any() and (lon < 0).any()
    assert (
        water_contacts_from_polygons(levels, ids, polygons=shapely.box(60, 5, 70, 25))[0].size == 0
    )
    far = shapely.box(60, 5, 70, 25)
    assert water_fraction_from_polygons(levels, ids, polygons=far).max() == 0.0
    # a pond inside every leaf and a far river: a leaf side drawn the long way round
    # (360 degrees of longitude) would cross the river and join the ponds
    corners = np.asarray(nested.vertices(ids.astype(np.uint64), level, ellipsoid="WGS84"))
    ponds = []
    for k in range(ids.size):
        ring = corners[:, k, :].T
        ring = np.column_stack([lon[k] + ((ring[:, 0] - lon[k] + 180) % 360 - 180), ring[:, 1]])
        ponds.append(shapely.Polygon(ring).buffer(-0.2))
    assert water_contacts_from_polygons(levels, ids, polygons=[*ponds, far])[0].size == 0
    inner = (lat > 11) & (lat < 19) & (np.abs(lon) < 8)
    band = shapely.box(-10, 8, 10, 22)
    first, second = water_contacts_from_polygons(levels, ids, polygons=band)
    wet_pairs = {p for p in _edge_pairs(levels, ids) if inner[p[0]] and inner[p[1]]}
    assert wet_pairs <= _pairs(first, second)
    assert np.all(water_fraction_from_polygons(levels, ids, polygons=band)[inner] == 1.0)


def test_polygons_outside_the_longitude_range_are_refused():
    levels, ids = _region()
    with pytest.raises(ValueError, match="-180, 180"):
        water_fraction_from_polygons(levels, ids, polygons=shapely.box(170, 5, 190, 25))
    with pytest.raises(ValueError, match="-180, 180"):
        water_contacts_from_polygons(levels, ids, polygons=shapely.box(-200, 5, -170, 25))
    with pytest.raises(ValueError, match="latitude"):
        water_fraction_from_polygons(levels, ids, polygons=shapely.box(0, 5, 10, 95))


# ---------------------------------------------------------------------------
# component
# ---------------------------------------------------------------------------


def _toy_graph():
    """Seven leaves of level 5: chain 0-1-2, chain 3-4, leaf 5 alone, leaf 6 dry and apart."""
    levels, ids = _region()
    levels, ids = levels[:7], ids[:7]
    wet = np.array([1, 0.5, 0.2, 1, 1, 1, 0.0])
    contacts = (np.array([0, 1, 3]), np.array([1, 2, 4]))
    return levels, ids, wet, contacts


def test_component_largest_by_wet_area_and_by_point():
    levels, ids, wet, contacts = _toy_graph()
    kw = {"wet_fraction": wet, "water_contacts": contacts}
    mask = water_component(levels, ids, **kw)
    # chain 0-1-2 has 1.7 leaf areas of water, chain 3-4 has 2.0 -> chain 3-4
    assert mask.tolist() == [False, False, False, True, True, False, False]
    lon, lat = _centres(levels, ids)
    first = water_component(levels, ids, containing=(lon[2], lat[2]), **kw)
    assert first.tolist() == [True, True, True, False, False, False, False]
    alone = water_component(levels, ids, containing=(lon[5], lat[5]), **kw)
    assert alone.tolist() == [False] * 5 + [True, False]
    with pytest.raises(ValueError, match="not water"):
        water_component(levels, ids, containing=(lon[6], lat[6]), **kw)
    with pytest.raises(ValueError, match="no leaf"):
        water_component(levels, ids, containing=(-120.0, -40.0), **kw)


def test_component_counts_leaves_with_contacts_as_water():
    levels, ids, wet, _ = _toy_graph()
    lon, lat = _centres(levels, ids)
    # leaf 6 has fraction 0 but a contact joins it to 5 and to the chain 3-4: it is a node
    contacts = (np.array([0, 1, 3, 4, 5]), np.array([1, 2, 4, 5, 6]))
    mask = water_component(
        levels, ids, wet_fraction=wet, water_contacts=contacts, containing=(lon[3], lat[3])
    )
    assert mask.tolist() == [False, False, False, True, True, True, True]
    # without wet_fraction only the leaves of contacts are water
    only = water_component(levels, ids, water_contacts=contacts, containing=(lon[0], lat[0]))
    assert only.tolist() == [True, True, True, False, False, False, False]
    # a leaf that is in no contact is not water when wet_fraction is not given
    lone = (contacts[0][:1], contacts[1][:1])
    with pytest.raises(ValueError, match="not water"):
        water_component(levels, ids, water_contacts=lone, containing=(lon[5], lat[5]))


def test_component_largest_counts_area_not_leaves():
    levels, ids = _region()
    parent_of_first = ids[0] >> 2
    keep = np.array([i for i in range(levels.size) if ids[i] >> 2 != parent_of_first])[:3]
    lv = np.concatenate([[4], levels[keep]])
    cid = np.concatenate([[parent_of_first], ids[keep]])
    wet = np.ones(4)
    contacts = (np.array([1]), np.array([2]))  # two level-5 leaves joined; the level-4 leaf alone
    mask = water_component(lv, cid, wet_fraction=wet, water_contacts=contacts)
    # one level-4 leaf = 4 level-5 leaves of area > two level-5 leaves
    assert mask.tolist() == [True, False, False, False]


def test_component_validation_and_zuniq():
    levels, ids, wet, contacts = _toy_graph()
    with pytest.raises(ValueError, match="wet_fraction"):
        water_component(levels, ids, wet_fraction=wet[:3], water_contacts=contacts)
    with pytest.raises(ValueError, match="positions"):
        water_component(
            levels, ids, wet_fraction=wet, water_contacts=(np.array([0]), np.array([99]))
        )
    with pytest.raises(ValueError, match="neither"):
        water_component(wet_fraction=wet, water_contacts=contacts)
    zuniq = np.asarray(nested.to_zuniq(ids.astype(np.uint64), levels.astype(np.uint8)))
    np.testing.assert_array_equal(
        water_component(zuniq=zuniq, wet_fraction=wet, water_contacts=contacts),
        water_component(levels, ids, wet_fraction=wet, water_contacts=contacts),
    )


# ---------------------------------------------------------------------------
# interpolation along water
# ---------------------------------------------------------------------------


def _chain(width=0.01):
    """The leaves of the river, as a leaf set of their own: contacts and the path length.

    Returns ``levels, ids, contacts, order, position`` with ``order`` the leaves from west
    to east and ``position`` the cumulative geodesic length (m) along them.
    """
    levels, ids = _region()
    river = _river(width)
    contacts = water_contacts_from_polygons(levels, ids, polygons=river)
    on = np.zeros(levels.size, dtype=bool)
    on[contacts[0]] = on[contacts[1]] = True
    contacts, _ = renumber_water_contacts(contacts, on)
    levels, ids = levels[on], ids[on]
    lon, lat = _centres(levels, ids)
    order = np.argsort(lon)
    steps = Geod(ellps="WGS84").inv(
        lon[order][:-1], lat[order][:-1], lon[order][1:], lat[order][1:]
    )[2]
    position = np.empty(levels.size)
    position[order] = np.concatenate([[0.0], np.cumsum(steps)])
    path = {(min(order[i], order[i + 1]), max(order[i], order[i + 1])) for i in range(on.sum() - 1)}
    assert path == _pairs(*contacts)  # a path: the contacts are the consecutive leaves
    return levels, ids, contacts, order, position


def _kirchhoff_residual(levels, ids, contacts, field, fixed):
    """Largest imbalance of ``sum (x_i - x_j) / length_ij`` over the free leaves."""
    lon, lat = _centres(levels, ids)
    a, b = contacts
    length = Geod(ellps="WGS84").inv(lon[a], lat[a], lon[b], lat[b])[2]
    flow = np.zeros(levels.size, dtype=field.dtype)
    np.add.at(flow, a, (field[a] - field[b]) / length)
    np.add.at(flow, b, (field[b] - field[a]) / length)
    free = ~np.isin(np.arange(levels.size), fixed) & np.isfinite(field)
    return np.abs(flow[free]).max() * length.mean()


def test_chain_interpolation_is_linear_in_length_and_constant_beyond():
    levels, ids, contacts, order, position = _chain()
    a, b, c = int(order[3]), int(order[10]), int(order[15])
    values = np.array([10.0, 40.0, 5.0])
    out = interpolate_along_water(
        levels,
        ids,
        water_contacts=contacts,
        known_leaves=np.array([a, b, c]),
        known_values=values,
    )
    expected = np.interp(position, position[[a, b, c]], values)  # np.interp holds the ends
    np.testing.assert_allclose(out, expected, rtol=1e-9)
    np.testing.assert_allclose(out[[order[0], order[-1]]], [10.0, 5.0], rtol=1e-12)
    inner = order[5:9]
    assert np.all((out[inner] > 10.0) & (out[inner] < 40.0))
    assert out[[a, b, c]].tolist() == [10.0, 40.0, 5.0]  # known leaves keep their value exactly


def test_interpolation_one_gauge_unconnected_and_blocked_leaves():
    levels, ids, contacts, order, position = _chain()
    n = levels.size
    out = interpolate_along_water(
        levels,
        ids,
        water_contacts=contacts,
        known_leaves=np.array([int(order[4])]),
        known_values=np.array([7.0]),
    )
    np.testing.assert_allclose(out, 7.0, rtol=1e-12)
    # cut the chain in two by a blocked leaf: the part without a gauge is nan, the
    # blocked leaf is nan
    cut = int(order[8])
    blocked = np.zeros(n, dtype=bool)
    blocked[cut] = True
    out = interpolate_along_water(
        levels,
        ids,
        water_contacts=contacts,
        known_leaves=np.array([int(order[4])]),
        known_values=np.array([7.0]),
        blocked=blocked,
    )
    np.testing.assert_allclose(out[order[:8]], 7.0, rtol=1e-12)
    assert np.all(np.isnan(out[order[8:]]))
    # contacts to a leaf with no link to a gauge: a second river with no gauge
    levels2, ids2 = _region()
    first, second = water_contacts_from_polygons(
        levels2, ids2, polygons=[_river(0.01), shapely.box(8, 22, 28, 22.01)]
    )
    keep = np.zeros(levels2.size, dtype=bool)
    keep[first] = keep[second] = True
    (f2, s2), new = renumber_water_contacts((first, second), keep)
    lv, ci = levels2[keep], ids2[keep]
    lon, lat = _centres(lv, ci)
    gauge = int(np.argmin(np.abs(lat - RIVER_LAT) + (lon - 15) ** 2 * 1e-3))
    out = interpolate_along_water(
        lv,
        ci,
        water_contacts=(f2, s2),
        known_leaves=np.array([gauge]),
        known_values=np.array([3.0]),
    )
    np.testing.assert_allclose(out[np.abs(lat - RIVER_LAT) < 1.5], 3.0, rtol=1e-12)
    assert np.all(np.isnan(out[lat > 20]))
    assert np.isfinite(out).sum() < lv.size


def test_y_junction_is_continuous_and_satisfies_kirchhoff():
    levels, ids = _region()
    trunk = shapely.LineString([(5, 14.9), (15, 14.9)]).buffer(0.005)
    up = shapely.LineString([(15, 14.9), (28, 24)]).buffer(0.005)
    down = shapely.LineString([(15, 14.9), (28, 6)]).buffer(0.005)
    polygons = [trunk, up, down]
    contacts = water_contacts_from_polygons(levels, ids, polygons=polygons)
    wet = water_fraction_from_polygons(levels, ids, polygons=polygons) > 0
    contacts, new = renumber_water_contacts(contacts, wet)
    lv, ci = levels[wet], ids[wet]
    lon, lat = _centres(lv, ci)
    tips = [int(np.argmin(lon)), int(np.argmax(lat)), int(np.argmin(lat))]
    values = np.array([0.0, 100.0, 50.0])
    out = interpolate_along_water(
        lv, ci, water_contacts=contacts, known_leaves=np.array(tips), known_values=values
    )
    assert np.all(np.isfinite(out))
    assert out.min() >= 0.0 and out.max() <= 100.0  # maximum principle
    assert _kirchhoff_residual(lv, ci, contacts, out, tips) < 1e-8
    a, b = contacts
    assert np.abs(out[a] - out[b]).max() < 20.0  # no jump at the junction or elsewhere
    # monotone from the trunk tip to the upper tip along the leaves of that branch
    branch = np.flatnonzero(lat >= RIVER_LAT - 0.5)
    branch = branch[np.argsort(lon[branch])]
    assert np.all(np.diff(out[branch]) >= -1e-9)


def test_wide_river_matches_a_linear_field_and_has_no_jumps():
    levels, ids = _region(lon=(8, 27), lat=(8, 22))
    box = shapely.box(0, 0, 40, 40)
    contacts = water_contacts_from_polygons(levels, ids, polygons=box)
    lon, lat = _centres(levels, ids)
    rim = (lon < 11) | (lon > 24) | (lat < 11) | (lat > 19)
    gauges = np.flatnonzero(rim)
    field = 1.0 * lon + 2.0 * lat
    out = interpolate_along_water(
        levels,
        ids,
        water_contacts=contacts,
        known_leaves=gauges,
        known_values=field[gauges],
    )
    assert np.all(np.isfinite(out))
    assert np.abs(out - field).max() < 0.06 * np.ptp(field)
    assert _kirchhoff_residual(levels, ids, contacts, out, gauges) < 1e-8
    # gauges at two opposite ends, a field varying along the river (0 .. 100): no jump
    west = np.flatnonzero(lon < 11)
    east = np.flatnonzero(lon > 24)
    known = np.concatenate([west, east])
    vals = np.concatenate([np.zeros(west.size), np.full(east.size, 100.0)])
    out = interpolate_along_water(
        levels, ids, water_contacts=contacts, known_leaves=known, known_values=vals
    )
    a, b = contacts
    assert np.abs(out[a] - out[b]).max() < 25.0
    assert out.min() >= 0 and out.max() <= 100


def test_island_loop_is_smooth_and_balanced():
    levels, ids = _region()
    island = shapely.box(15, 12.5, 21, 17.5)
    water = shapely.box(5, 9, 30, 21).difference(island)
    contacts = water_contacts_from_polygons(levels, ids, polygons=water)
    wet = water_fraction_from_polygons(levels, ids, polygons=water)
    lon, lat = _centres(levels, ids)
    west = np.flatnonzero((lon < 8) & (wet > 0))
    east = np.flatnonzero((lon > 27) & (wet > 0))
    known = np.concatenate([west, east])
    vals = np.concatenate([np.zeros(west.size), np.full(east.size, 100.0)])
    out = interpolate_along_water(
        levels, ids, water_contacts=contacts, known_leaves=known, known_values=vals
    )
    on = np.zeros(levels.size, dtype=bool)
    on[contacts[0]] = on[contacts[1]] = True
    assert np.all(np.isfinite(out[on]))
    assert _kirchhoff_residual(levels, ids, contacts, np.where(on, out, 0.0), known) < 1e-8
    a, b = contacts
    assert np.abs(out[a] - out[b]).max() < 30.0
    # leaves inside the island are not water: no contact, no value
    inside = (lon > 16.5) & (lon < 19.5) & (lat > 14) & (lat < 16)
    assert inside.any() and np.all(np.isnan(out[inside & ~on]))
    # both arms of the loop carry the field: north and south leaves at the same longitude
    for x in (17.0, 18.0, 19.0):
        near = on & (np.abs(lon - x) < 1.2)
        north, south = near & (lat > 15), near & (lat < 15)
        if north.any() and south.any():
            assert abs(out[north].mean() - out[south].mean()) < 25.0


def test_complex_values_phase_wraps_through_180_and_amplitude_is_linear():
    levels, ids, contacts, order, position = _chain()
    a, b = int(order[2]), int(order[12])
    values = np.array([1.0 * np.exp(1j * np.radians(170)), 3.0 * np.exp(-1j * np.radians(170))])
    out = interpolate_along_water(
        levels, ids, water_contacts=contacts, known_leaves=np.array([a, b]), known_values=values
    )
    w = (position - position[a]) / (position[b] - position[a])
    inner = order[3:12]
    np.testing.assert_allclose(np.abs(out[inner]), 1.0 + 2.0 * w[inner], rtol=1e-9)
    phase = np.radians(170 + 20 * w[inner])
    np.testing.assert_allclose(np.exp(1j * np.angle(out[inner])), np.exp(1j * phase), atol=1e-9)
    middle = int(order[3 + np.argmin(np.abs(w[inner] - 0.5))])
    assert abs(np.angle(out[middle] * np.exp(-1j * np.pi))) < np.radians(10)
    np.testing.assert_allclose(out[[order[0], order[-1]]], values, rtol=1e-12)  # nearest value
    assert np.iscomplexobj(out)


def test_complex_phase_is_unwrapped_along_the_chain_across_three_gauges():
    levels, ids, contacts, order, position = _chain()
    k = [int(order[1]), int(order[8]), int(order[15])]
    degrees = np.array([170.0, -170.0, -150.0])  # 170, 190, 210 once unwrapped
    values = np.exp(1j * np.radians(degrees))
    out = interpolate_along_water(
        levels, ids, water_contacts=contacts, known_leaves=np.array(k), known_values=values
    )
    expected = np.interp(position, position[k], [170.0, 190.0, 210.0])
    inner = order[1:16]
    # unit amplitude: the phase is the linear field in length, modulo a turn
    np.testing.assert_allclose(
        np.exp(1j * np.angle(out[inner])), np.exp(1j * np.radians(expected[inner])), atol=1e-9
    )
    np.testing.assert_allclose(np.abs(out[inner]), 1.0, rtol=1e-12)


def test_complex_zero_amplitude_gauge_has_no_phase():
    levels, ids, contacts, order, position = _chain()
    a, b = int(order[2]), int(order[12])
    values = np.array([0.0 + 0j, 2.0 * np.exp(1j * np.radians(40))])
    out = interpolate_along_water(
        levels, ids, water_contacts=contacts, known_leaves=np.array([a, b]), known_values=values
    )
    w = (position - position[a]) / (position[b] - position[a])
    inner = order[3:12]
    np.testing.assert_allclose(np.abs(out[inner]), 2.0 * w[inner], rtol=1e-9)
    np.testing.assert_allclose(np.angle(out[inner]), np.radians(40), atol=1e-9)
    # no phase anywhere: zero amplitude, no nan
    both_zero = interpolate_along_water(
        levels,
        ids,
        water_contacts=contacts,
        known_leaves=np.array([a, b]),
        known_values=np.zeros(2, dtype=complex),
    )
    np.testing.assert_array_equal(both_zero, 0.0)


def test_interpolation_validation_and_zuniq():
    levels, ids, contacts, order, position = _chain()
    kw = {"water_contacts": contacts}
    with pytest.raises(ValueError, match="unique"):
        interpolate_along_water(
            levels, ids, known_leaves=np.array([1, 1]), known_values=np.array([1.0, 2.0]), **kw
        )
    with pytest.raises(ValueError, match="shape"):
        interpolate_along_water(
            levels, ids, known_leaves=np.array([1, 2]), known_values=np.array([1.0]), **kw
        )
    with pytest.raises(ValueError, match="lie in"):
        interpolate_along_water(
            levels, ids, known_leaves=np.array([10_000]), known_values=np.array([1.0]), **kw
        )
    with pytest.raises(ValueError, match="non-empty"):
        interpolate_along_water(
            levels, ids, known_leaves=np.array([], dtype=int), known_values=np.array([]), **kw
        )
    blocked = np.zeros(levels.size, dtype=bool)
    blocked[1] = True
    with pytest.raises(ValueError, match="blocked"):
        interpolate_along_water(
            levels,
            ids,
            known_leaves=np.array([1]),
            known_values=np.array([1.0]),
            blocked=blocked,
            **kw,
        )
    zuniq = np.asarray(nested.to_zuniq(ids.astype(np.uint64), levels.astype(np.uint8)))
    known = {"known_leaves": np.array([0, 5]), "known_values": np.array([1.0, 2.0])}
    np.testing.assert_array_equal(
        interpolate_along_water(zuniq=zuniq, **known, **kw),
        interpolate_along_water(levels, ids, **known, **kw),
    )
    out = interpolate_along_water(levels, ids, ellipsoid="wgs84", **known, **kw)
    assert np.isfinite(out).all()
