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
    interpolate_around_obstacles,
    leaf_adjacency,
    leaf_area,
    leaves_containing,
    multiorder_filter_operator,
    multiorder_obstacle_distances,
    open_fraction_from_cells,
    open_fraction_from_polygons,
    passages_from_polygons,
    reachable_leaves,
    renumber_passages,
)
from healpix_analyse.obstacles import _contact_widths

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
    fraction = open_fraction_from_polygons(levels, ids, open_polygons=box, refine=6)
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
    fraction = open_fraction_from_polygons(levels, ids, open_polygons=shapely.box(0, 0, 40, 15))
    lon, lat = _centres(levels, ids)
    assert np.all((fraction >= 0) & (fraction <= 1))
    assert np.all(fraction[lat < 12.5] == 1.0)
    assert np.all(fraction[lat > 17.5] == 0.0)
    assert np.any((fraction > 0) & (fraction < 1))


def test_fraction_converges_to_finer_sampling():
    levels, ids = _region()
    tri = shapely.Polygon([(6, 6), (28, 9), (15, 24)])
    coarse = open_fraction_from_polygons(levels, ids, open_polygons=tri, refine=3)
    fine = open_fraction_from_polygons(levels, ids, open_polygons=tri, refine=7)
    assert np.abs(coarse - fine).max() < 0.15
    assert np.abs(coarse - fine).mean() < 0.02
    assert np.abs(coarse - fine).max() > 0.0  # the finer one differs: the test has teeth


def test_fraction_merges_overlapping_polygons_and_accepts_lists():
    levels, ids = _region()
    a, b = shapely.box(5, 5, 20, 20), shapely.box(10, 5, 30, 25)
    f_list = open_fraction_from_polygons(levels, ids, open_polygons=[a, b])
    f_union = open_fraction_from_polygons(levels, ids, open_polygons=a.union(b))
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
    from_mask = open_fraction_from_cells(levels, ids, fine_ids, fine_level, wet)
    from_polygon = open_fraction_from_polygons(levels, ids, open_polygons=tri, refine=refine)
    sampled = from_polygon > 0.5 / 4**refine  # leaves above the floor are the sampled ones
    np.testing.assert_allclose(from_mask[sampled], from_polygon[sampled], atol=1e-12)
    assert 0 < from_mask.sum() < from_mask.size


def test_fraction_from_mask_counts_listed_water_only_and_mixed_levels():
    levels = np.array([1, 2, 2, 2, 2])
    ids = np.array([0, 4, 5, 6, 7])  # level-1 cell 0 and the level-2 children of cell 1
    fine_level = 3
    fine_ids = np.array([0, 1, 2, 16, 17, 18, 19, 20, 21, 22, 23, 24])
    wet = np.array([1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0], dtype=bool)
    got = open_fraction_from_cells(levels, ids, fine_ids, fine_level, wet)
    # cell 0 at level 1 holds 16 level-3 cells: ids 0..15 (two listed wet: 0, 1);
    # level-2 cell 4 holds level-3 ids 16..19: wet are 16, 19; cell 5: 20..23 all wet;
    # cell 6: 24..27 not wet (24 listed dry, others unlisted); cell 7 unlisted.
    np.testing.assert_allclose(got, [2 / 16, 2 / 4, 1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="fine_level"):
        open_fraction_from_cells(np.array([4]), np.array([0]), fine_ids, 3, wet)


def test_fraction_from_mask_refuses_conflicts_and_out_of_range_ids():
    levels, ids = np.array([1]), np.array([0])
    with pytest.raises(ValueError, match="both as open and as an obstacle"):
        open_fraction_from_cells(levels, ids, np.array([3, 3]), 2, np.array([True, False]))
    with pytest.raises(ValueError, match="out of range"):
        open_fraction_from_cells(levels, ids, np.array([12 * 16]), 2, np.array([True]))
    with pytest.raises(ValueError, match="out of range"):
        open_fraction_from_cells(levels, ids, np.array([-1]), 2, np.array([True]))
    with pytest.raises(ValueError, match="required"):
        open_fraction_from_cells(levels, ids)
    # a repeated id with the same value is fine
    got = open_fraction_from_cells(levels, ids, np.array([3, 3]), 2, np.array([True, True]))
    np.testing.assert_allclose(got, [1 / 4])


def test_fraction_validation_and_api():
    levels, ids = _region()
    box = shapely.box(5, 5, 20, 20)
    with pytest.raises(ValueError, match="refine"):
        open_fraction_from_polygons(levels, ids, open_polygons=box, refine=-1)
    with pytest.raises(ValueError, match="29"):
        open_fraction_from_polygons(levels, ids, open_polygons=box, refine=25)
    with pytest.raises(TypeError, match="polygons"):
        open_fraction_from_polygons(levels, ids, open_polygons=[1, 2])
    with pytest.raises(ValueError, match="exactly one of 'open_polygons'"):
        open_fraction_from_polygons(levels, ids)
    with pytest.raises(ValueError, match="exactly one of 'open_polygons'"):
        passages_from_polygons(levels, ids)
    # any spelling of the ellipsoid
    np.testing.assert_array_equal(
        open_fraction_from_polygons(levels, ids, open_polygons=box, ellipsoid="wgs84"),
        open_fraction_from_polygons(levels, ids, open_polygons=box, ellipsoid="WGS84"),
    )
    zuniq = np.asarray(nested.to_zuniq(ids.astype(np.uint64), levels.astype(np.uint8)))
    np.testing.assert_array_equal(
        open_fraction_from_polygons(zuniq=zuniq, open_polygons=box),
        open_fraction_from_polygons(levels, ids, open_polygons=box),
    )
    with pytest.raises(ValueError, match="not both"):
        open_fraction_from_polygons(levels, ids, zuniq=zuniq, open_polygons=box)


def test_fractions_do_not_need_a_balanced_set_but_refuse_overlaps():
    levels, ids = _region()
    grand = ids[0] * 16 + np.arange(16)  # the level-5 leaf 0 split two levels down: unbalanced
    unbalanced_levels = np.concatenate([levels[1:], np.full(16, LEVEL + 2)])
    unbalanced_ids = np.concatenate([ids[1:], grand])
    box = shapely.box(0, 0, 40, 15)
    open_fraction_from_polygons(unbalanced_levels, unbalanced_ids, open_polygons=box)
    open_fraction_from_cells(unbalanced_levels, unbalanced_ids, grand, LEVEL + 2, grand >= 0)
    with pytest.raises(ValueError, match="2:1"):
        passages_from_polygons(unbalanced_levels, unbalanced_ids, open_polygons=box)
    twice = np.concatenate([ids, ids[:1]])
    with pytest.raises(ValueError, match="duplicate"):
        open_fraction_from_polygons(np.full(twice.size, LEVEL), twice, open_polygons=box)
    inside = np.concatenate([levels, [LEVEL + 1]]), np.concatenate([ids, [ids[0] * 4]])
    with pytest.raises(ValueError, match="overlap"):
        open_fraction_from_polygons(*inside, open_polygons=box)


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
    first, second = passages_from_polygons(levels, ids, open_polygons=RIVER)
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
    first, second = passages_from_polygons(levels, ids, open_polygons=shapely.box(0, 0, 40, 40))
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
    fraction = open_fraction_from_polygons(levels, ids, open_polygons=river)
    # every leaf the river crosses is wet, however narrow the river is
    assert fraction[crossed].min() > 0
    wet = fraction > 0
    assert set(np.flatnonzero(wet)) >= set(crossed.tolist())
    assert wet.sum() <= crossed.size + 3
    contacts = passages_from_polygons(levels, ids, open_polygons=river)
    got = _pairs(*contacts)
    expected = _owner_pairs(levels, ids)
    assert expected <= got
    if width < 0.005:
        assert got == expected
    # the pipeline of the documentation: keep the wet leaves, renumber, distances, operator
    (first, second), new = renumber_passages(contacts, wet)
    sub_levels, sub_ids, sub_fraction = levels[wet], ids[wet], fraction[wet]
    assert first.size >= crossed.size - 1  # the leaves are joined along the river
    distances = multiorder_obstacle_distances(
        sub_levels,
        sub_ids,
        max_distance_m=4e6,
        open_fraction=sub_fraction,
        passages=(first, second),
    )
    start = int(new[crossed[0]])
    reached, metres = distances.distances_from(start)
    assert reached.size == sub_levels.size  # the whole river is reached from one end
    assert np.all(np.isfinite(metres))
    operator = multiorder_filter_operator(
        sub_levels,
        sub_ids,
        sigma_m=2e5,
        open_fraction=sub_fraction,
        passages=(first, second),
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
    first, second = passages_from_polygons(levels, ids, open_polygons=polygons)
    got = _pairs(first, second)
    edge_pairs = _edge_pairs(levels, ids)
    for a, b in edge_pairs:
        if lat[a] < 9 and lat[b] < 9:  # sea-sea
            assert (a, b) in got
        if lat[a] > 22 and lat[b] > 22:
            assert (a, b) not in got
        if lat[a] > 15 and lat[b] > 15 and (lon[a] > 20 or lon[b] < 6):  # land-land
            assert (a, b) not in got
    fraction = open_fraction_from_polygons(levels, ids, open_polygons=polygons)
    mask = reachable_leaves(
        levels,
        ids,
        open_fraction=fraction,
        passages=(first, second),
        containing=(20.0, 6.0),
    )
    bay_leaf = int(leaves_containing(np.float64(13.0), np.float64(17.0), levels, ids))
    assert mask[bay_leaf]  # the bay is reached through the closing line


def test_separated_pond_is_not_joined_to_the_sea():
    levels, ids = _region()
    sea = shapely.box(0, 0, 40, 9)
    pond = shapely.box(10, 16, 16, 20)  # a leaf-wide strip of land lies between
    polygons = [sea, pond]
    contacts = passages_from_polygons(levels, ids, open_polygons=polygons)
    fraction = open_fraction_from_polygons(levels, ids, open_polygons=polygons)
    kw = {"open_fraction": fraction, "passages": contacts}
    in_sea = reachable_leaves(levels, ids, containing=(20.0, 6.0), **kw)
    pond_leaf = int(leaves_containing(np.float64(13.0), np.float64(18.0), levels, ids))
    assert fraction[pond_leaf] > 0
    assert not in_sea[pond_leaf]
    both = reachable_leaves(levels, ids, containing=(13.0, 18.0), **kw)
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
    wet = open_fraction_from_polygons(levels, ids, open_polygons=triangles, refine=5)
    others = [x for x in leaves if x not in diagonal]
    assert wet[list(diagonal)].min() > 0  # each leaf holds one body
    assert wet[others].max() == 0  # the other two leaves are dry
    first, second = passages_from_polygons(levels, ids, open_polygons=triangles)
    assert len(first) == 0
    # without the shortening of the edge ends, the vertex itself would meet the edges,
    # but water does not enter the leaf on the other side: still no pair
    f0, s0 = passages_from_polygons(levels, ids, open_polygons=triangles, end_margin=0.0)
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
    assert passages_from_polygons(levels, ids, open_polygons=tri)[0].size == 0
    assert passages_from_polygons(levels, ids, open_polygons=tri, end_margin=0.0)[0].size >= 1


def test_a_river_through_a_vertex_joins_the_leaves_around_it():
    levels, ids, leaves, diagonal, v = _vertex_scene()
    river = shapely.box(v[0] - 6, v[1] - 5e-4, v[0] + 6, v[1] + 5e-4)  # strictly covers v
    first, second = passages_from_polygons(levels, ids, open_polygons=river)
    around = {p for p in _edge_pairs(levels, ids) if p[0] in leaves and p[1] in leaves}
    assert len(around) == 4
    assert around <= _pairs(first, second)
    # a river that stops short of the vertex does not join the edge that ends there
    short = shapely.box(v[0] - 6, v[1] - 5e-4, v[0] - 1e-3, v[1] + 5e-4)
    f2, s2 = passages_from_polygons(levels, ids, open_polygons=short)
    assert not (around <= _pairs(f2, s2))


def test_water_inside_one_leaf_joins_it_to_nobody():
    levels, ids = _region()
    corners = np.asarray(nested.vertices(ids[:1].astype(np.uint64), LEVEL, ellipsoid="WGS84"))
    pond = shapely.Polygon(corners.reshape(2, 4).T).buffer(-0.2)
    assert not pond.is_empty
    assert open_fraction_from_polygons(levels, ids, open_polygons=pond)[0] > 0
    first, second = passages_from_polygons(levels, ids, open_polygons=pond)
    assert first.size == 0
    # a polygon lying along an edge, in one leaf only, joins no pair either
    lon, lat = _centres(levels, ids)
    side = shapely.Polygon(corners.reshape(2, 4).T).buffer(-0.001)
    assert passages_from_polygons(levels, ids, open_polygons=side)[0].size == 0


def test_contacts_validation_and_zuniq():
    levels, ids = _region()
    with pytest.raises(ValueError, match="edge_points"):
        passages_from_polygons(levels, ids, open_polygons=RIVER, edge_points=0)
    with pytest.raises(ValueError, match="end_margin"):
        passages_from_polygons(levels, ids, open_polygons=RIVER, end_margin=-0.1)
    with pytest.raises(ValueError, match="end_margin"):  # 0.2 * 8 segments overshoots the edge
        passages_from_polygons(levels, ids, open_polygons=RIVER, end_margin=0.2)
    passages_from_polygons(levels, ids, open_polygons=RIVER, end_margin=0.1)
    zuniq = np.asarray(nested.to_zuniq(ids.astype(np.uint64), levels.astype(np.uint8)))
    a = passages_from_polygons(levels, ids, open_polygons=RIVER)
    b = passages_from_polygons(zuniq=zuniq, open_polygons=RIVER)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    none = passages_from_polygons(levels, ids, open_polygons=shapely.box(60, 60, 61, 61))
    assert none[0].size == 0 and none[1].size == 0


def test_renumber_water_contacts():
    contacts = (np.array([0, 1, 2, 4]), np.array([1, 2, 4, 5]))
    keep = np.array([False, True, True, False, True, True])
    (first, second), new = renumber_passages(contacts, keep)
    assert new.tolist() == [-1, 0, 1, -1, 2, 3]
    assert first.tolist() == [0, 1, 2] and second.tolist() == [1, 2, 3]
    with pytest.raises(ValueError, match="boolean"):
        renumber_passages(contacts, np.array([0, 1]))
    with pytest.raises(ValueError, match="positions"):
        renumber_passages((np.array([0]), np.array([9])), keep)


def test_shapely_missing_message(monkeypatch):
    import builtins

    real = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name == "shapely":
            raise ImportError("no shapely")
        return real(name, *args, **kwargs)

    levels, ids = _region()
    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(ImportError, match=r"healpix-analyse\[obstacles\]"):
        open_fraction_from_polygons(levels, ids, open_polygons=RIVER)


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
    first, second = passages_from_polygons(levels, ids, open_polygons=far)
    assert first.size == 0
    assert open_fraction_from_polygons(levels, ids, open_polygons=far).max() == 0.0


def test_water_on_both_sides_of_the_antimeridian_joins_and_fills_straddling_leaves():
    levels, ids = _antimeridian_leaves()
    lon, lat = _centres(levels, ids)
    east = shapely.box(165, 8, 180, 22)
    west = shapely.box(-180, 8, -165, 22)  # the same band, split at the antimeridian
    fraction = open_fraction_from_polygons(levels, ids, open_polygons=[east, west])
    inner = (lat > 11) & (lat < 19) & (np.abs(lon) > 169)
    assert np.all(fraction[inner] == 1.0)
    first, second = passages_from_polygons(levels, ids, open_polygons=[east, west])
    pairs = _edge_pairs(levels, ids)
    wet_pairs = {p for p in pairs if inner[p[0]] and inner[p[1]]}
    assert wet_pairs <= _pairs(first, second)
    across = [(a, b) for a, b in zip(first, second) if (lon[a] > 0) != (lon[b] > 0)]
    assert across  # leaves on the two sides of the antimeridian are joined
    # the river version: a river along lat 14.9 through the antimeridian
    river = [shapely.box(165, 14.895, 180, 14.905), shapely.box(-180, 14.895, -165, 14.905)]
    f2, s2 = passages_from_polygons(levels, ids, open_polygons=river)
    assert any((lon[a] > 0) != (lon[b] > 0) for a, b in zip(f2, s2))


def test_leaves_straddling_the_antimeridian_are_drawn_on_their_own_side():
    levels, ids = _antimeridian_leaves()
    lon, lat = _centres(levels, ids)
    near = shapely.box(168, 5, 172, 25)  # a leaf drawn the long way round would cross it
    straddle = np.abs(lon) > 177.5
    assert straddle.any()
    assert np.all(open_fraction_from_polygons(levels, ids, open_polygons=near)[straddle] == 0.0)
    first, second = passages_from_polygons(levels, ids, open_polygons=near)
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
        passages_from_polygons(levels, ids, open_polygons=shapely.box(60, 5, 70, 25))[0].size == 0
    )
    far = shapely.box(60, 5, 70, 25)
    assert open_fraction_from_polygons(levels, ids, open_polygons=far).max() == 0.0
    # a pond inside every leaf and a far river: a leaf side drawn the long way round
    # (360 degrees of longitude) would cross the river and join the ponds
    corners = np.asarray(nested.vertices(ids.astype(np.uint64), level, ellipsoid="WGS84"))
    ponds = []
    for k in range(ids.size):
        ring = corners[:, k, :].T
        ring = np.column_stack([lon[k] + ((ring[:, 0] - lon[k] + 180) % 360 - 180), ring[:, 1]])
        ponds.append(shapely.Polygon(ring).buffer(-0.2))
    assert passages_from_polygons(levels, ids, open_polygons=[*ponds, far])[0].size == 0
    inner = (lat > 11) & (lat < 19) & (np.abs(lon) < 8)
    band = shapely.box(-10, 8, 10, 22)
    first, second = passages_from_polygons(levels, ids, open_polygons=band)
    wet_pairs = {p for p in _edge_pairs(levels, ids) if inner[p[0]] and inner[p[1]]}
    assert wet_pairs <= _pairs(first, second)
    assert np.all(open_fraction_from_polygons(levels, ids, open_polygons=band)[inner] == 1.0)


def test_polygons_outside_the_longitude_range_are_refused():
    levels, ids = _region()
    with pytest.raises(ValueError, match="-180, 180"):
        open_fraction_from_polygons(levels, ids, open_polygons=shapely.box(170, 5, 190, 25))
    with pytest.raises(ValueError, match="-180, 180"):
        passages_from_polygons(levels, ids, open_polygons=shapely.box(-200, 5, -170, 25))
    with pytest.raises(ValueError, match="latitude"):
        open_fraction_from_polygons(levels, ids, open_polygons=shapely.box(0, 5, 10, 95))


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
    kw = {"open_fraction": wet, "passages": contacts}
    mask = reachable_leaves(levels, ids, **kw)
    # chain 0-1-2 has 1.7 leaf areas of water, chain 3-4 has 2.0 -> chain 3-4
    assert mask.tolist() == [False, False, False, True, True, False, False]
    lon, lat = _centres(levels, ids)
    first = reachable_leaves(levels, ids, containing=(lon[2], lat[2]), **kw)
    assert first.tolist() == [True, True, True, False, False, False, False]
    alone = reachable_leaves(levels, ids, containing=(lon[5], lat[5]), **kw)
    assert alone.tolist() == [False] * 5 + [True, False]
    with pytest.raises(ValueError, match="not open"):
        reachable_leaves(levels, ids, containing=(lon[6], lat[6]), **kw)
    with pytest.raises(ValueError, match="no leaf"):
        reachable_leaves(levels, ids, containing=(-120.0, -40.0), **kw)


def test_component_counts_leaves_with_contacts_as_water():
    levels, ids, wet, _ = _toy_graph()
    lon, lat = _centres(levels, ids)
    # leaf 6 has fraction 0 but a contact joins it to 5 and to the chain 3-4: it is a node
    contacts = (np.array([0, 1, 3, 4, 5]), np.array([1, 2, 4, 5, 6]))
    mask = reachable_leaves(
        levels, ids, open_fraction=wet, passages=contacts, containing=(lon[3], lat[3])
    )
    assert mask.tolist() == [False, False, False, True, True, True, True]
    # without open_fraction only the leaves of contacts are water
    only = reachable_leaves(levels, ids, passages=contacts, containing=(lon[0], lat[0]))
    assert only.tolist() == [True, True, True, False, False, False, False]
    # a leaf that is in no contact is not water when open_fraction is not given
    lone = (contacts[0][:1], contacts[1][:1])
    with pytest.raises(ValueError, match="not open"):
        reachable_leaves(levels, ids, passages=lone, containing=(lon[5], lat[5]))


def test_component_largest_counts_area_not_leaves():
    levels, ids = _region()
    parent_of_first = ids[0] >> 2
    keep = np.array([i for i in range(levels.size) if ids[i] >> 2 != parent_of_first])[:3]
    lv = np.concatenate([[4], levels[keep]])
    cid = np.concatenate([[parent_of_first], ids[keep]])
    wet = np.ones(4)
    contacts = (np.array([1]), np.array([2]))  # two level-5 leaves joined; the level-4 leaf alone
    mask = reachable_leaves(lv, cid, open_fraction=wet, passages=contacts)
    # one level-4 leaf = 4 level-5 leaves of area > two level-5 leaves
    assert mask.tolist() == [True, False, False, False]


def test_component_validation_and_zuniq():
    levels, ids, wet, contacts = _toy_graph()
    with pytest.raises(ValueError, match="open_fraction"):
        reachable_leaves(levels, ids, open_fraction=wet[:3], passages=contacts)
    with pytest.raises(ValueError, match="positions"):
        reachable_leaves(levels, ids, open_fraction=wet, passages=(np.array([0]), np.array([99])))
    with pytest.raises(ValueError, match="neither"):
        reachable_leaves(open_fraction=wet, passages=contacts)
    zuniq = np.asarray(nested.to_zuniq(ids.astype(np.uint64), levels.astype(np.uint8)))
    np.testing.assert_array_equal(
        reachable_leaves(zuniq=zuniq, open_fraction=wet, passages=contacts),
        reachable_leaves(levels, ids, open_fraction=wet, passages=contacts),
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
    contacts = passages_from_polygons(levels, ids, open_polygons=river)
    on = np.zeros(levels.size, dtype=bool)
    on[contacts[0]] = on[contacts[1]] = True
    contacts, _ = renumber_passages(contacts, on)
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


def _kirchhoff_residual(levels, ids, contacts, field, fixed, wet=None):
    """Largest imbalance of ``sum (x_i - x_j) * width / length`` over the free leaves."""
    lon, lat = _centres(levels, ids)
    a, b = contacts
    length = Geod(ellps="WGS84").inv(lon[a], lat[a], lon[b], lat[b])[2]
    width = _contact_widths(levels, ids, a, b, wet, "WGS84")
    conductance = width / length
    flow = np.zeros(levels.size, dtype=field.dtype)
    np.add.at(flow, a, (field[a] - field[b]) * conductance)
    np.add.at(flow, b, (field[b] - field[a]) * conductance)
    free = ~np.isin(np.arange(levels.size), fixed) & np.isfinite(field)
    return np.abs(flow[free]).max() / conductance.mean()


def test_chain_interpolation_is_linear_in_length_and_constant_beyond():
    levels, ids, contacts, order, position = _chain()
    a, b, c = int(order[3]), int(order[10]), int(order[15])
    values = np.array([10.0, 40.0, 5.0])
    out = interpolate_around_obstacles(
        levels,
        ids,
        passages=contacts,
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
    out = interpolate_around_obstacles(
        levels,
        ids,
        passages=contacts,
        known_leaves=np.array([int(order[4])]),
        known_values=np.array([7.0]),
    )
    np.testing.assert_allclose(out, 7.0, rtol=1e-12)
    # cut the chain in two by a blocked leaf: the part without a gauge is nan, the
    # blocked leaf is nan
    cut = int(order[8])
    blocked = np.zeros(n, dtype=bool)
    blocked[cut] = True
    out = interpolate_around_obstacles(
        levels,
        ids,
        passages=contacts,
        known_leaves=np.array([int(order[4])]),
        known_values=np.array([7.0]),
        blocked=blocked,
    )
    np.testing.assert_allclose(out[order[:8]], 7.0, rtol=1e-12)
    assert np.all(np.isnan(out[order[8:]]))
    # contacts to a leaf with no link to a gauge: a second river with no gauge
    levels2, ids2 = _region()
    first, second = passages_from_polygons(
        levels2, ids2, open_polygons=[_river(0.01), shapely.box(8, 22, 28, 22.01)]
    )
    keep = np.zeros(levels2.size, dtype=bool)
    keep[first] = keep[second] = True
    (f2, s2), new = renumber_passages((first, second), keep)
    lv, ci = levels2[keep], ids2[keep]
    lon, lat = _centres(lv, ci)
    gauge = int(np.argmin(np.abs(lat - RIVER_LAT) + (lon - 15) ** 2 * 1e-3))
    out = interpolate_around_obstacles(
        lv,
        ci,
        passages=(f2, s2),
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
    contacts = passages_from_polygons(levels, ids, open_polygons=polygons)
    wet = open_fraction_from_polygons(levels, ids, open_polygons=polygons) > 0
    contacts, new = renumber_passages(contacts, wet)
    lv, ci = levels[wet], ids[wet]
    lon, lat = _centres(lv, ci)
    tips = [int(np.argmin(lon)), int(np.argmax(lat)), int(np.argmin(lat))]
    values = np.array([0.0, 100.0, 50.0])
    out = interpolate_around_obstacles(
        lv, ci, passages=contacts, known_leaves=np.array(tips), known_values=values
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
    contacts = passages_from_polygons(levels, ids, open_polygons=box)
    lon, lat = _centres(levels, ids)
    rim = (lon < 11) | (lon > 24) | (lat < 11) | (lat > 19)
    gauges = np.flatnonzero(rim)
    field = 1.0 * lon + 2.0 * lat
    out = interpolate_around_obstacles(
        levels,
        ids,
        passages=contacts,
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
    out = interpolate_around_obstacles(
        levels, ids, passages=contacts, known_leaves=known, known_values=vals
    )
    a, b = contacts
    assert np.abs(out[a] - out[b]).max() < 25.0
    assert out.min() >= 0 and out.max() <= 100


def test_island_loop_is_smooth_and_balanced():
    levels, ids = _region()
    island = shapely.box(15, 12.5, 21, 17.5)
    water = shapely.box(5, 9, 30, 21).difference(island)
    contacts = passages_from_polygons(levels, ids, open_polygons=water)
    wet = open_fraction_from_polygons(levels, ids, open_polygons=water)
    lon, lat = _centres(levels, ids)
    west = np.flatnonzero((lon < 8) & (wet > 0))
    east = np.flatnonzero((lon > 27) & (wet > 0))
    known = np.concatenate([west, east])
    vals = np.concatenate([np.zeros(west.size), np.full(east.size, 100.0)])
    out = interpolate_around_obstacles(
        levels, ids, passages=contacts, known_leaves=known, known_values=vals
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
    out = interpolate_around_obstacles(
        levels, ids, passages=contacts, known_leaves=np.array([a, b]), known_values=values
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
    out = interpolate_around_obstacles(
        levels, ids, passages=contacts, known_leaves=np.array(k), known_values=values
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
    out = interpolate_around_obstacles(
        levels, ids, passages=contacts, known_leaves=np.array([a, b]), known_values=values
    )
    w = (position - position[a]) / (position[b] - position[a])
    inner = order[3:12]
    np.testing.assert_allclose(np.abs(out[inner]), 2.0 * w[inner], rtol=1e-9)
    np.testing.assert_allclose(np.angle(out[inner]), np.radians(40), atol=1e-9)
    # no phase anywhere: zero amplitude, no nan
    both_zero = interpolate_around_obstacles(
        levels,
        ids,
        passages=contacts,
        known_leaves=np.array([a, b]),
        known_values=np.zeros(2, dtype=complex),
    )
    np.testing.assert_array_equal(both_zero, 0.0)


def test_interpolation_validation_and_zuniq():
    levels, ids, contacts, order, position = _chain()
    kw = {"passages": contacts}
    with pytest.raises(ValueError, match="unique"):
        interpolate_around_obstacles(
            levels, ids, known_leaves=np.array([1, 1]), known_values=np.array([1.0, 2.0]), **kw
        )
    with pytest.raises(ValueError, match="shape"):
        interpolate_around_obstacles(
            levels, ids, known_leaves=np.array([1, 2]), known_values=np.array([1.0]), **kw
        )
    with pytest.raises(ValueError, match="lie in"):
        interpolate_around_obstacles(
            levels, ids, known_leaves=np.array([10_000]), known_values=np.array([1.0]), **kw
        )
    with pytest.raises(ValueError, match="non-empty"):
        interpolate_around_obstacles(
            levels, ids, known_leaves=np.array([], dtype=int), known_values=np.array([]), **kw
        )
    blocked = np.zeros(levels.size, dtype=bool)
    blocked[1] = True
    with pytest.raises(ValueError, match="blocked"):
        interpolate_around_obstacles(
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
        interpolate_around_obstacles(zuniq=zuniq, **known, **kw),
        interpolate_around_obstacles(levels, ids, **known, **kw),
    )
    out = interpolate_around_obstacles(levels, ids, ellipsoid="wgs84", **known, **kw)
    assert np.isfinite(out).all()


# ---------------------------------------------------------------------------
# interpolation: mesh independence, validation, realistic scale
# ---------------------------------------------------------------------------


def _fine_region(level, lon, lat, split_lon=None):
    """Leaves of ``level`` in a box (and of ``level + 1`` east of ``split_lon``), 2:1 balanced."""
    from healpix_analyse import balance_leaves

    base = 8
    ids0 = np.arange(12 * 4**base, dtype=np.int64)
    x, y = nested.healpix_to_lonlat(ids0.astype(np.uint64), base, ellipsoid="WGS84")
    near = (
        (np.asarray(x) > lon[0] - 0.3)
        & (np.asarray(x) < lon[1] + 0.3)
        & (np.asarray(y) > lat[0] - 0.3)
        & (np.asarray(y) < lat[1] + 0.3)
    )
    ids = (ids0[near, None] * 4 ** (level - base) + np.arange(4 ** (level - base))).ravel()
    x, y = nested.healpix_to_lonlat(ids.astype(np.uint64), level, ellipsoid="WGS84")
    x, y = np.asarray(x), np.asarray(y)
    inside = (x > lon[0]) & (x < lon[1]) & (y > lat[0]) & (y < lat[1])
    ids, x = ids[inside], x[inside]
    levels = np.full(ids.size, level)
    if split_lon is not None:
        east = x > split_lon
        kids = (ids[east, None] * 4 + np.arange(4)).ravel()
        levels = np.r_[levels[~east], np.full(kids.size, level + 1)]
        ids = np.r_[ids[~east], kids]
        levels, ids = balance_leaves(levels, ids)
    return np.asarray(levels, dtype=np.int64), np.asarray(ids, dtype=np.int64)


def _channel(split_lon):
    """A 4.4 km wide, 45 km long channel (level 13, level 14 east of ``split_lon``), gauges at its ends."""
    levels, ids = _fine_region(13, (3.6, 4.3), (51.33, 51.45), split_lon)
    water = shapely.box(3.62, 51.37, 4.28, 51.41)
    wet = open_fraction_from_polygons(levels, ids, open_polygons=water)
    contacts = passages_from_polygons(levels, ids, open_polygons=water)
    keep = wet > 0
    contacts, _ = renumber_passages(contacts, keep)
    levels, ids, wet = levels[keep], ids[keep], wet[keep]
    lon, lat = _centres(levels, ids)
    west = int(leaves_containing(np.float64(3.63), np.float64(51.39), levels, ids))
    east = int(leaves_containing(np.float64(4.27), np.float64(51.39), levels, ids))
    return levels, ids, wet, contacts, lon, west, east


def test_wide_channel_is_linear_across_a_level_change():
    # The conductance is shared edge / length, so the leaf size does not matter: the value at
    # the level change is ~50 (the old 1 / length gave 66, with a deviation of 18.6).
    levels, ids, wet, contacts, lon, west, east = _channel(split_lon=3.95)
    assert set(np.unique(levels)) == {13, 14}
    known = {"known_leaves": np.array([west, east]), "known_values": np.array([0.0, 100.0])}
    out = interpolate_around_obstacles(levels, ids, passages=contacts, **known)
    linear = 100 * (lon - lon[west]) / (lon[east] - lon[west])
    change = np.abs(lon - 3.95) < 0.01
    assert change.any()
    assert abs(out[change].mean() - linear[change].mean()) < 3.0
    assert np.abs(out - linear).max() < 8.0
    assert _kirchhoff_residual(levels, ids, contacts, out, known["known_leaves"]) < 1e-8
    # the wet width (a river narrower than the edge) does not spoil a wide channel
    with_wet = interpolate_around_obstacles(
        levels, ids, passages=contacts, open_fraction=wet, **known
    )
    assert np.abs(with_wet - linear).max() < 8.0
    # the same channel with one level: linear too
    lv, ci, _, ct, lon1, w1, e1 = _channel(split_lon=None)
    uniform = interpolate_around_obstacles(
        lv,
        ci,
        passages=ct,
        known_leaves=np.array([w1, e1]),
        known_values=np.array([0.0, 100.0]),
    )
    linear1 = 100 * (lon1 - lon1[w1]) / (lon1[e1] - lon1[w1])
    assert np.abs(uniform - linear1).max() < 8.0


def test_narrow_river_chain_is_linear_in_distance_across_a_level_change():
    levels, ids = _fine_region(13, (3.6, 4.3), (51.2, 51.3), 3.95)
    river = shapely.box(3.62, 51.2489, 4.28, 51.2491)  # about 22 m wide
    wet = open_fraction_from_polygons(levels, ids, open_polygons=river)
    contacts = passages_from_polygons(levels, ids, open_polygons=river)
    keep = wet > 0
    contacts, _ = renumber_passages(contacts, keep)
    levels, ids, wet = levels[keep], ids[keep], wet[keep]
    assert set(np.unique(levels)) == {13, 14}
    lon, lat = _centres(levels, ids)
    # distance along the river (the parallel of the polygon), from its west end
    ends = np.array([np.argmin(lon), np.argmax(lon)])
    here = np.full(lon.size, 51.249)
    position = Geod(ellps="WGS84").inv(np.full(lon.size, lon.min()), here, lon, here)[2]
    values = np.array([0.0, 100.0])
    out = interpolate_around_obstacles(
        levels,
        ids,
        passages=contacts,
        known_leaves=ends,
        known_values=values,
        open_fraction=wet,
    )
    expected = np.interp(position, position[ends], values)
    assert np.abs(out - expected).max() < 3.0
    # without the wet fractions the width is the shared edge: a jump at the level change
    plain = interpolate_around_obstacles(
        levels, ids, passages=contacts, known_leaves=ends, known_values=values
    )
    assert np.abs(plain - expected).max() > 2 * np.abs(out - expected).max()


def test_interpolation_refuses_non_finite_known_values_and_names_the_station():
    levels, ids, contacts, order, position = _chain()
    known = np.array([int(order[2]), int(order[6]), int(order[10])])
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match=rf"station 1 \(leaf {known[1]}\)"):
            interpolate_around_obstacles(
                levels,
                ids,
                passages=contacts,
                known_leaves=known,
                known_values=np.array([1.0, bad, 3.0]),
            )
    with pytest.raises(ValueError, match="station 2"):
        interpolate_around_obstacles(
            levels,
            ids,
            passages=contacts,
            known_leaves=known,
            known_values=np.array([1.0, 2.0, complex(1.0, np.nan)]),
        )


def test_station_on_a_leaf_that_is_not_water_warns_and_names_it():
    levels, ids = _region()
    contacts = passages_from_polygons(levels, ids, open_polygons=_river(0.01))
    on = np.zeros(levels.size, dtype=bool)
    on[contacts[0]] = on[contacts[1]] = True
    order = np.flatnonzero(on)
    land = int(np.flatnonzero(~on)[0])
    good = int(order[5])
    with pytest.warns(UserWarning, match=rf"station\(s\) 1 \(leaf {land}\)") as record:
        out = interpolate_around_obstacles(
            levels,
            ids,
            passages=contacts,
            known_leaves=np.array([good, land]),
            known_values=np.array([1.0, 2.0]),
        )
    assert "nearest open leaf" in str(record[0].message)
    assert out[land] == 2.0 and np.isnan(out[np.flatnonzero(~on)[1]])
    np.testing.assert_allclose(out[order], 1.0, rtol=1e-12)  # the land station influences nothing
    # an open_fraction of 0 is also not water
    wet = np.ones(levels.size)
    wet[good] = 0.0
    with pytest.warns(UserWarning, match="station"):
        interpolate_around_obstacles(
            levels,
            ids,
            passages=contacts,
            known_leaves=np.array([good]),
            known_values=np.array([1.0]),
            open_fraction=wet,
        )
    # on water: no warning
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        interpolate_around_obstacles(
            levels,
            ids,
            passages=contacts,
            known_leaves=np.array([good]),
            known_values=np.array([1.0]),
        )


def test_complex_interpolation_factorises_once_and_matches_the_two_real_fields(monkeypatch):
    import scipy.sparse.linalg as sla

    levels, ids, contacts, order, position = _chain()
    known = np.array([int(order[2]), int(order[9]), int(order[14])])
    amplitude = np.array([1.0, 3.0, 2.0])
    phase = np.radians([10.0, 40.0, 25.0])
    values = amplitude * np.exp(1j * phase)
    kw = {"passages": contacts, "known_leaves": known}
    calls = []
    real_splu = sla.splu
    monkeypatch.setattr(sla, "splu", lambda *a, **k: calls.append(1) or real_splu(*a, **k))
    out = interpolate_around_obstacles(levels, ids, known_values=values, **kw)
    assert len(calls) == 1  # one factorisation for the amplitude and the phase
    monkeypatch.undo()
    amp = interpolate_around_obstacles(levels, ids, known_values=amplitude, **kw)
    ph = interpolate_around_obstacles(levels, ids, known_values=phase, **kw)
    np.testing.assert_allclose(out, amp * np.exp(1j * ph), rtol=1e-12, atol=1e-12)
    # a zero amplitude has no phase: different fixed sets, two factorisations, same results
    values0 = np.array([0.0, 3.0 * np.exp(1j * phase[1]), 2.0 * np.exp(1j * phase[2])])
    out0 = interpolate_around_obstacles(levels, ids, known_values=values0, **kw)
    amp0 = interpolate_around_obstacles(levels, ids, known_values=np.abs(values0), **kw)
    ph0 = interpolate_around_obstacles(
        levels,
        ids,
        passages=contacts,
        known_leaves=known[1:],
        known_values=phase[1:],
    )
    np.testing.assert_allclose(np.abs(out0), amp0, rtol=1e-12)
    inner = order[9:15]
    np.testing.assert_allclose(np.angle(out0[inner]), ph0[inner], atol=1e-12)


def test_realistic_scale_33_m_river_keeps_every_crossed_leaf_wet_and_connected():
    levels, ids = _fine_region(13, (3.95, 4.15), (51.15, 51.35))
    line = shapely.LineString([(4.0, 51.2), (4.04, 51.23), (4.07, 51.26), (4.1, 51.3)])
    # 33 m wide: 16.5 m each side, in degrees of latitude and of longitude at this latitude
    half_lat = 16.5 / 111_200.0
    river = shapely.union_all(
        [
            shapely.box(
                x - half_lat / np.cos(np.radians(y)),
                y - half_lat,
                x + half_lat / np.cos(np.radians(y)),
                y + half_lat,
            )
            for x, y in shapely.segmentize(line, 0.0001).coords
        ]
    )
    wet = open_fraction_from_polygons(levels, ids, open_polygons=river)
    contacts = passages_from_polygons(levels, ids, open_polygons=river)
    walk = np.array(shapely.segmentize(line, 0.0003).coords)
    crossed = np.unique(
        leaves_containing(walk[:, 0].astype(np.float64), walk[:, 1].astype(np.float64), levels, ids)
    )
    assert crossed.size > 10 and crossed.min() >= 0
    assert np.all(wet[crossed] > 0)
    mask = reachable_leaves(levels, ids, open_fraction=wet, passages=contacts)
    assert mask[crossed].all()
    # in one component: the largest component holds every crossed leaf
    assert reachable_leaves(
        levels, ids, open_fraction=wet, passages=contacts, containing=tuple(walk[0])
    )[crossed].all()


def test_obstacle_polygons_are_the_complement_of_open_polygons():
    """``obstacle_polygons`` gives the same fractions and passages as the
    open area drawn as its complement on the whole sphere."""
    levels, ids = _region()
    land = shapely.box(8, 6, 18, 16)
    sea = shapely.box(-180, -90, 180, 90).difference(land)
    for refine in (2, 4):
        np.testing.assert_allclose(
            open_fraction_from_polygons(levels, ids, obstacle_polygons=land, refine=refine),
            open_fraction_from_polygons(levels, ids, open_polygons=sea, refine=refine),
            rtol=0,
            atol=1e-12,
        )
    a = passages_from_polygons(levels, ids, obstacle_polygons=[land])
    b = passages_from_polygons(levels, ids, open_polygons=sea)
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)


def test_open_and_obstacle_polygons_are_exclusive():
    levels, ids = _region()
    box = shapely.box(5, 5, 20, 20)
    with pytest.raises(ValueError, match="exactly one"):
        open_fraction_from_polygons(levels, ids, open_polygons=box, obstacle_polygons=box)
    with pytest.raises(ValueError, match="exactly one"):
        passages_from_polygons(levels, ids, open_polygons=box, obstacle_polygons=box)
    with pytest.raises(ValueError, match="whole sphere"):
        open_fraction_from_polygons(levels, ids, obstacle_polygons=shapely.box(-180, -90, 180, 90))
    with pytest.raises(TypeError, match="obstacle_polygons"):
        open_fraction_from_polygons(levels, ids, obstacle_polygons=[1, 2])


def test_fine_is_obstacle_is_the_negation_of_fine_is_open():
    levels = np.array([3, 3, 4, 4, 4, 4], dtype=np.int64)
    ids = np.array([0, 1, 8, 9, 10, 11], dtype=np.int64)
    fine_level = 6
    rng = np.random.default_rng(0)
    fine_ids = np.arange(3 * 4 ** (fine_level - 3), dtype=np.int64)
    is_open = rng.random(fine_ids.size) < 0.4
    a = open_fraction_from_cells(levels, ids, fine_ids, fine_level, is_open)
    b = open_fraction_from_cells(levels, ids, fine_ids, fine_level, fine_is_obstacle=~is_open)
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="exactly one"):
        open_fraction_from_cells(
            levels, ids, fine_ids, fine_level, is_open, fine_is_obstacle=~is_open
        )
    with pytest.raises(ValueError, match="fine_is_obstacle"):
        open_fraction_from_cells(
            levels, ids, fine_ids, fine_level, fine_is_obstacle=is_open.astype(int)
        )


@pytest.mark.parametrize("path", ["dense", "cg"])
def test_interpolation_without_scipy_matches_splu(monkeypatch, path):
    """Without SciPy the harmonic field is the same: dense Cholesky (torch) for a
    small system, the preconditioned conjugate gradient (with a warning) above."""
    import sys

    import healpix_analyse.obstacles as obstacles

    levels, ids = _region(lon=(8, 27), lat=(8, 22))
    contacts = passages_from_polygons(levels, ids, open_polygons=shapely.box(0, 0, 40, 40))
    lon, lat = _centres(levels, ids)
    gauges = np.flatnonzero((lon < 10) | (lon > 25))
    values = np.stack([np.sin(lat[gauges]), lon[gauges]], axis=1)
    kw = {"passages": contacts, "known_leaves": gauges}
    expected = [
        interpolate_around_obstacles(levels, ids, known_values=values[:, j], **kw) for j in (0, 1)
    ]
    monkeypatch.setitem(sys.modules, "scipy.sparse.linalg", None)
    if path == "cg":
        monkeypatch.setattr(obstacles, "_DENSE_MAX", 0)
        with pytest.warns(UserWarning, match="without SciPy"):
            got = interpolate_around_obstacles(levels, ids, known_values=values[:, 0], **kw)
        np.testing.assert_allclose(got, expected[0], rtol=1e-9, atol=1e-11)
        # several right-hand sides at once (amplitude and phase)
        solve = obstacles._factorised_solver(
            levels.size, *_weighted_graph(levels, ids, contacts), gauges
        )
        both = solve(values)
        for j in (0, 1):
            np.testing.assert_allclose(both[:, j], expected[j], rtol=1e-9, atol=1e-11)
    else:
        got = interpolate_around_obstacles(levels, ids, known_values=values[:, 0], **kw)
        np.testing.assert_allclose(got, expected[0], rtol=1e-11, atol=1e-12)


def _weighted_graph(levels, ids, contacts):
    """(first, second, weight) as interpolate_around_obstacles builds them."""
    import healpix_analyse.obstacles as obstacles

    first, second = contacts
    lon, lat = obstacles._centres(levels, ids, "WGS84")
    length = obstacles._geodesic_m(lon[first], lat[first], lon[second], lat[second], "WGS84")
    width = obstacles._contact_widths(levels, ids, first, second, None, "WGS84")
    return first, second, width / length


def test_components_and_nearest_source_on_a_small_graph():
    from healpix_analyse.obstacles import _components, _nearest_source

    # two chains 0-1-2-3 and 5-6, an isolated node 4
    first = np.array([0, 2, 1, 5])
    second = np.array([1, 3, 2, 6])
    count, label = _components(7, first, second)
    assert count == 3
    np.testing.assert_array_equal(label, [0, 0, 0, 0, 1, 2, 2])
    length = np.array([1.0, 1.0, 5.0, 1.0])
    owner = _nearest_source(7, first, second, length, np.array([0, 3]))
    # node 1 is 1 from source 0; node 2 is 1 from source 3 (6 from source 0)
    np.testing.assert_array_equal(owner, [0, 0, 3, 3, -1, -1, -1])


@pytest.mark.parametrize("k", [1, 4])
def test_point_index_matches_brute_force(k):
    from healpix_analyse.leaf_values import _PointIndex

    rng = np.random.default_rng(3)
    lon, lat = rng.uniform(-5, 5, 4000), rng.uniform(40, 50, 4000)
    geod = Geod(ellps="WGS84")
    xyz = _ecef_points(lon, lat, geod)
    # targets inside, at the edge and far outside the points
    tl = np.concatenate([rng.uniform(-5, 5, 300), [20.0, -60.0, 0.0]])
    ta = np.concatenate([rng.uniform(40, 50, 300), [45.0, 10.0, -30.0]])
    targets = _ecef_points(tl, ta, geod)
    got = _PointIndex(xyz).query(targets, k)
    d = np.linalg.norm(xyz[None, :, :] - targets[:, None, :], axis=2)
    expected = np.sort(d, axis=1)[:, :k]
    np.testing.assert_allclose(np.take_along_axis(d, got, axis=1), expected, rtol=0, atol=1e-6)


def _ecef_points(lon, lat, geod):
    from healpix_analyse.leaf_values import _ecef

    return _ecef(lon, lat, geod)


def test_point_index_on_a_curve_and_far_away():
    """Points along one parallel (each cube holds many points) and targets far
    from all of them: still the exact k nearest."""
    from healpix_analyse.leaf_values import _PointIndex

    geod = Geod(ellps="WGS84")
    lon = np.linspace(-20, 20, 20000)
    xyz = _ecef_points(lon, np.full(lon.size, 45.0), geod)
    rng = np.random.default_rng(4)
    tl = np.concatenate([rng.uniform(-25, 25, 200), rng.uniform(100, 150, 50)])
    ta = np.concatenate([rng.uniform(40, 50, 200), rng.uniform(-60, 60, 50)])
    targets = _ecef_points(tl, ta, geod)
    for k in (1, 6):
        got = _PointIndex(xyz).query(targets, k)
        d = np.linalg.norm(xyz[None, :, :] - targets[:, None, :], axis=2)
        expected = np.sort(d, axis=1)[:, :k]
        np.testing.assert_allclose(np.take_along_axis(d, got, axis=1), expected, rtol=0, atol=1e-6)
