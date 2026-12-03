"""Tests of the values-onto-leaves tools.

The references are brute force and independent of the library: descendants of
a leaf are enumerated with plain integer arithmetic, the containing leaf of a
point is found by comparing ``lonlat_to_healpix`` at the level of every leaf,
and the nearest cell by a full pyproj geodesic search.
"""

from __future__ import annotations

import numpy as np
import pytest
from healpix_geo import nested
from pyproj import Geod

import healpix_analyse.leaf_values as lvmod
from healpix_analyse import (
    aggregate_to_leaves,
    field_to_leaves,
    raster_to_leaves,
    source_ids_for_leaves,
)

_GEOD = Geod(ellps="WGS84")
SRC = 10


def _scene():
    """Leaves of levels 6, 8, 10, 11 and 12 inside a patch of level-6 cells."""
    centre = np.asarray(
        nested.lonlat_to_healpix(np.array([10.0]), np.array([45.0]), 6, ellipsoid="WGS84"),
        dtype=np.uint64,
    )
    ring = np.asarray(nested.kth_neighbourhood(centre, 6, 2))[0]
    base = np.sort(ring[ring >= 0].astype(np.int64))
    lv, ci = [], []
    for k, b in enumerate(base):
        if k % 4 == 0:  # stay at level 6
            lv.append(6)
            ci.append(b)
        elif k % 4 == 1:  # level 8 children (a quarter of their 16)
            for c in range(16)[::2]:
                lv.append(8)
                ci.append(b * 16 + c)
        elif k % 4 == 2:  # level 10, and 11 / 12 inside the first level-10 cell
            lv += [10, 10]
            ci += [b * 256 + 3, b * 256 + 100]
            lv += [11, 11, 11]
            ci += [(b * 256 + 7) * 4 + j for j in (0, 1, 3)]
            lv += [12] * 4
            ci += [((b * 256 + 7) * 4 + 2) * 4 + j for j in range(4)]
        # k % 4 == 3: no leaf (outside the set)
    return base, np.array(lv), np.array(ci, dtype=np.int64)


def _source(base, seed=0, hole=0.1):
    ids = (base[:, None] * 4**4 + np.arange(4**4)).ravel()
    lon, lat = nested.healpix_to_lonlat(ids.astype(np.uint64), SRC, ellipsoid="WGS84")
    rng = np.random.default_rng(seed)
    val = (
        50 * np.sin(np.radians(np.asarray(lon)) * 40)
        + 30 * np.asarray(lat)
        + rng.normal(size=ids.size)
    )
    val[rng.random(ids.size) < hole] = np.nan
    return ids, val


def _brute(ids, val, valid, lv, ci):
    """Per leaf: values of the source cells inside / containing it, as lists."""
    where = {int(i): k for k, i in enumerate(ids)}
    out = []
    for level, cell in zip(lv, ci):
        if level <= SRC:
            sh = 2 * (SRC - level)
            cells = range(int(cell) << sh, (int(cell) + 1) << sh)
        else:
            cells = [int(cell) >> (2 * (level - SRC))]
        pos = [where[c] for c in cells if c in where]
        out.append(pos)
    return out


@pytest.fixture(scope="module")
def scene():
    base, lv, ci = _scene()
    ids, val = _source(base)
    perm = np.random.default_rng(1).permutation(ids.size)
    return base, lv, ci, ids[perm], val[perm]


def test_scene_covers_levels(scene):
    _, lv, _, _, _ = scene
    assert set(lv) == {6, 8, 10, 11, 12}


def test_aggregate_matches_brute_force(scene):
    _, lv, ci, ids, val = scene
    res = aggregate_to_leaves(val, SRC, ids, lv, ci)
    pos = _brute(ids, val, None, lv, ci)
    for k, p in enumerate(pos):
        x = val[p]
        x = x[np.isfinite(x)]
        assert res["count"][k] == x.size
        if x.size:
            np.testing.assert_allclose(res["mean"][k], x.mean(), rtol=1e-12)
            np.testing.assert_allclose(res["std"][k], x.std(), rtol=1e-9, atol=1e-12)
            assert res["min"][k] == x.min() and res["max"][k] == x.max()
        else:
            assert np.isnan(res["mean"][k]) and np.isnan(res["std"][k])
            assert np.isnan(res["min"][k]) and np.isnan(res["max"][k])
    assert (res["std"][lv > SRC][res["count"][lv > SRC] == 1] == 0).all()
    assert res["count"][lv == 6].min() > 200  # a coarse leaf really aggregates


def test_aggregate_fine_leaf_takes_containing_cell(scene):
    _, lv, ci, ids, val = scene
    res = aggregate_to_leaves(val, SRC, ids, lv, ci, stats=("count", "mean"))
    k = np.flatnonzero(lv == 12)[0]
    parent = ci[k] >> 4
    value = val[np.flatnonzero(ids == parent)[0]]
    if np.isfinite(value):
        assert res["mean"][k] == value and res["count"][k] == 1
    else:
        assert res["count"][k] == 0


def test_aggregate_zuniq_and_order(scene):
    _, lv, ci, ids, val = scene
    z = np.asarray(nested.to_zuniq(ci.astype(np.uint64), lv.astype(np.uint8)))
    a = aggregate_to_leaves(val, SRC, ids, lv, ci)
    perm = np.random.default_rng(3).permutation(lv.size)
    b = aggregate_to_leaves(val, SRC, ids, zuniq=z[perm])
    for key in a:
        np.testing.assert_array_equal(a[key][perm], b[key])


def test_thresholds_and_valid(scene):
    _, lv, ci, ids, val = scene
    wet = (np.arange(ids.size) % 3) != 0
    res = aggregate_to_leaves(
        val,
        SRC,
        ids,
        lv,
        ci,
        stats=("count", "mean"),
        thresholds={"deep": 1370.0, "shallow": ("<=", 1360.0), "ge": (">=", 1370.0)},
        valid=wet,
    )
    pos = _brute(ids, val, wet, lv, ci)
    for k, p in enumerate(pos):
        p = np.asarray(p, dtype=int)
        x = val[p][wet[p] & np.isfinite(val[p])]
        assert res["valid_count"][k] == wet[p].sum()
        total = 4 ** (SRC - lv[k]) if lv[k] <= SRC else 1
        assert res["valid_fraction"][k] == pytest.approx(wet[p].sum() / total)
        assert res["count"][k] == x.size
        if x.size:
            assert res["deep"][k] == pytest.approx((x > 1370).mean())
            assert res["shallow"][k] == pytest.approx((x <= 1360).mean())
            assert res["ge"][k] == pytest.approx((x >= 1370).mean())
    assert 0 < np.nanmean(res["deep"]) < 1


def test_partial_source_gives_partial_fraction(scene):
    _, lv, ci, ids, val = scene
    keep = np.arange(ids.size) % 2 == 0
    res = aggregate_to_leaves(
        np.ones(keep.sum()), SRC, ids[keep], lv, ci, valid=np.ones(keep.sum(), bool)
    )
    big = lv == 6
    np.testing.assert_allclose(res["valid_fraction"][big], 0.5, atol=0.08)
    assert (res["valid_fraction"] <= 1).all()
    assert (res["valid_fraction"][~big] <= 1).all()


def test_integer_values_and_errors(scene):
    _, lv, ci, ids, val = scene
    res = aggregate_to_leaves((np.nan_to_num(val) * 10).astype(np.int16), SRC, ids, lv, ci)
    assert np.isfinite(res["mean"]).all()
    with pytest.raises(ValueError, match="Unknown statistic"):
        aggregate_to_leaves(val, SRC, ids, lv, ci, stats=("median",))
    with pytest.raises(ValueError, match="duplicates"):
        aggregate_to_leaves(val[:3], SRC, ids[[0, 0, 1]], lv, ci)
    with pytest.raises(ValueError, match="cell ids"):
        aggregate_to_leaves(val[:-1], SRC, ids, lv, ci)
    with pytest.raises(ValueError, match="operator"):
        aggregate_to_leaves(val, SRC, ids, lv, ci, thresholds={"x": ("!", 1)})


# ---------------------------------------------------------------------------
# raster
# ---------------------------------------------------------------------------


def _containing_brute(lon, lat, lv, ci):
    out = np.full(lon.size, -1)
    for level in np.unique(lv):
        cell = np.asarray(nested.lonlat_to_healpix(lon, lat, int(level), ellipsoid="WGS84"))
        for k in np.flatnonzero(lv == level):
            out[cell == ci[k]] = k
    return out


def test_raster_matches_brute_force(scene):
    base, lv, ci, _, _ = scene
    lon1 = np.linspace(8.0, 12.5, 83)
    lat1 = np.linspace(43.5, 46.5, 61)
    lon, lat = np.meshgrid(lon1, lat1)
    rng = np.random.default_rng(4)
    val = rng.normal(size=lon.shape) + lat
    val[rng.random(val.shape) < 0.1] = np.nan
    res = raster_to_leaves(val, lon1, lat1, lv, ci, thresholds={"hi": 45.0})
    own = _containing_brute(lon.ravel(), lat.ravel(), lv, ci)
    flat = val.ravel()
    assert (own >= 0).any() and (own < 0).any()  # some pixels outside, ignored
    for k in range(lv.size):
        x = flat[own == k]
        assert res["pixels"][k] == x.size
        x = x[np.isfinite(x)]
        assert res["count"][k] == x.size
        if x.size:
            np.testing.assert_allclose(res["mean"][k], x.mean(), rtol=1e-12)
            assert res["min"][k] == x.min() and res["max"][k] == x.max()
            assert res["hi"][k] == pytest.approx((x > 45).mean())
        else:
            assert np.isnan(res["mean"][k])
    assert res["count"].sum() > 0
    # same with 2-D coordinates
    res2 = raster_to_leaves(val, lon, lat, lv, ci, stats=("count",))
    np.testing.assert_array_equal(res2["count"], res["count"])


def test_raster_pixels_on_boundaries():
    """Pixel centres exactly on cell vertices and edges go to one leaf each."""
    ids = np.array([100, 101, 102, 103], dtype=np.int64)
    lv = np.full(4, 6)
    lonv, latv = nested.vertices(ids.astype(np.uint64), 6, ellipsoid="WGS84")
    lon = np.asarray(lonv)  # (4, 4): vertices of each cell
    lat = np.asarray(latv)
    # edge midpoints from the two vertices of an edge are not exact; vertices are
    val = np.arange(lon.size, dtype=float).reshape(lon.shape)
    res = raster_to_leaves(val, lon, lat, lv, ids, stats=("count", "mean"))
    own = _containing_brute(lon.ravel(), lat.ravel(), lv, ids)
    expect = np.bincount(own[own >= 0], minlength=4)
    np.testing.assert_array_equal(res["pixels"], expect)
    assert res["pixels"].sum() == (own >= 0).sum()
    for k in range(4):
        if expect[k]:
            assert res["mean"][k] == val.ravel()[own == k].mean()


def test_raster_fallback_nearest(scene):
    base, lv, ci, _, _ = scene
    lon1 = np.linspace(8.0, 12.5, 23)  # coarse pixels: level-12 leaves hold none
    lat1 = np.linspace(43.5, 46.5, 17)
    lon, lat = np.meshgrid(lon1, lat1)
    val = np.sin(lon) + np.cos(2 * lat)
    val[3, 3] = np.nan
    plain = raster_to_leaves(val, lon1, lat1, lv, ci)
    fb = raster_to_leaves(val, lon1, lat1, lv, ci, fallback="nearest", max_distance_m=None)
    empty = plain["count"] == 0
    assert empty.any() and (~empty).any()
    np.testing.assert_array_equal(fb["mean"][~empty], plain["mean"][~empty])
    assert (fb["nearest_distance_m"][~empty] == 0).all()
    assert np.isfinite(fb["mean"]).all() and (fb["count"][empty] == 1).all()
    assert (fb["std"][empty] == 0).all()
    # brute-force nearest valid pixel by geodesic distance from the leaf centre
    good = np.isfinite(val.ravel())
    for k in np.flatnonzero(empty)[:15]:
        x, y = nested.healpix_to_lonlat(
            np.array([ci[k]], dtype=np.uint64), int(lv[k]), ellipsoid="WGS84"
        )
        d = _GEOD.inv(
            np.full(good.sum(), float(x[0])),
            np.full(good.sum(), float(y[0])),
            lon.ravel()[good],
            lat.ravel()[good],
        )[2]
        assert fb["nearest_distance_m"][k] == pytest.approx(d.min(), rel=1e-9)
        assert fb["mean"][k] == val.ravel()[good][np.argmin(d)]


# ---------------------------------------------------------------------------
# field_to_leaves
# ---------------------------------------------------------------------------


def _field(scene, nt=3):
    base, lv, ci, ids, val = scene
    t = np.arange(nt)[:, None] * 0.5
    field = val[None, :] + t
    return field


def test_parent_rule_with_time(scene):
    _, lv, ci, ids, val = scene
    field = _field(scene)
    res = field_to_leaves(field, SRC, ids, lv, ci, rule="parent")
    assert res.values.shape == (3, lv.size)
    got = np.isfinite(res.values)
    np.testing.assert_array_equal(res.distance_m == 0, got)
    assert np.isnan(res.distance_m[~got]).all()
    assert res.distance_m.shape == res.source_index.shape == res.values.shape
    pos = _brute(ids, val, None, lv, ci)
    where = {int(i): k for k, i in enumerate(ids)}
    for k, p in enumerate(pos):
        x = field[:, p]  # (T, ncells)
        for t in range(3):
            xt = x[t][np.isfinite(x[t])]
            if xt.size:
                np.testing.assert_allclose(res.values[t, k], xt.mean(), rtol=1e-12)
            else:
                assert np.isnan(res.values[t, k])
        if lv[k] >= SRC:
            c = int(ci[k]) >> (2 * (lv[k] - SRC))
            expect = np.where(np.isfinite(field[:, where[c]]), where[c], -1)
            np.testing.assert_array_equal(res.source_index[:, k], expect)
        else:
            assert (res.source_index[:, k] == -1).all()


def test_parent_rule_valid_mask_and_missing_cells(scene):
    _, lv, ci, ids, val = scene
    wet = np.arange(ids.size) % 2 == 0
    res = field_to_leaves(np.nan_to_num(val), SRC, ids[wet | True], lv, ci, valid=wet)
    where = {int(i): k for k, i in enumerate(ids)}
    k = np.flatnonzero(lv == 10)[0]
    c = where[int(ci[k])]
    if wet[c]:
        assert res.values[k] == np.nan_to_num(val)[c]
    else:
        assert np.isnan(res.values[k]) and np.isnan(res.distance_m[k])
    # a source without the cells under some leaves: NaN there
    keep = np.arange(ids.size) % 2 == 0
    res = field_to_leaves(val[keep], SRC, ids[keep], lv, ci)
    absent = [
        k for k in np.flatnonzero(lv == 12) if (int(ci[k]) >> 4) not in set(ids[keep].tolist())
    ]
    assert absent and np.isnan(res.values[absent]).all()
    assert (res.source_index[absent] == -1).all()


def test_nearest_rule_matches_brute_force(scene):
    _, lv, ci, ids, val = scene
    field = _field(scene)
    # ocean-like mask: remove (NaN) a block so some leaves are far from a valid cell
    lon, lat = nested.healpix_to_lonlat(ids.astype(np.uint64), SRC, ellipsoid="WGS84")
    lon, lat = np.asarray(lon), np.asarray(lat)
    field = field.copy()
    land = (lon > np.median(lon)) & (lat > np.median(lat))
    field[:, land] = np.nan
    field[:, np.isnan(val)] = np.nan
    res = field_to_leaves(field, SRC, ids, lv, ci, rule="nearest")
    good = np.flatnonzero(np.isfinite(field).all(axis=0))
    cx, cy = [], []
    for k in range(lv.size):
        x, y = nested.healpix_to_lonlat(
            np.array([ci[k]], dtype=np.uint64), int(lv[k]), ellipsoid="WGS84"
        )
        cx.append(float(x[0]))
        cy.append(float(y[0]))
    one = field_to_leaves(field, SRC, ids, lv, ci, rule="nearest", candidates=1)
    np.testing.assert_allclose(one.distance_m, res.distance_m, rtol=1e-9, atol=1e-6)
    assert res.distance_m.shape == (3, lv.size)
    far = 0
    for k in range(lv.size):
        d = _GEOD.inv(np.full(good.size, cx[k]), np.full(good.size, cy[k]), lon[good], lat[good])[2]
        np.testing.assert_allclose(res.distance_m[:, k], d.min(), rtol=1e-9, atol=1e-6)
        # centres of coarse leaves can sit exactly between cells: accept any tied cell
        chosen = res.source_index[0, k]
        assert (res.source_index[:, k] == chosen).all() and chosen in good
        assert d[np.searchsorted(good, chosen)] == pytest.approx(d.min(), rel=1e-9, abs=1e-6)
        np.testing.assert_array_equal(res.values[:, k], field[:, chosen])
        assert res.values.shape == (3, lv.size)
        far += d.min() > 5000
    assert far > 0 and far < lv.size  # the mask matters, and not for every leaf
    assert np.isfinite(res.values).all()


def test_nearest_rule_valid_mask_and_errors(scene):
    _, lv, ci, ids, val = scene
    only = np.zeros(ids.size, bool)
    only[7] = True
    res = field_to_leaves(np.nan_to_num(val), SRC, ids, lv, ci, rule="nearest", valid=only)
    assert (res.source_index == 7).all()
    with pytest.raises(ValueError, match="no valid"):
        field_to_leaves(val, SRC, ids, lv, ci, rule="nearest", valid=np.zeros(ids.size, bool))
    with pytest.raises(ValueError, match="rule"):
        field_to_leaves(val, SRC, ids, lv, ci, rule="linear")
    with pytest.raises(ValueError, match="valid"):
        field_to_leaves(val, SRC, ids, lv, ci, valid=np.ones(3, bool))


def test_threshold_operators_on_ties(scene):
    """Integer depths, so that values equal to the threshold exist."""
    _, lv, ci, ids, val = scene
    depth = (np.arange(ids.size) * 7 % 10).astype(np.int16)
    ops = {"gt": (">", 5), "ge": (">=", 5), "lt": ("<", 5), "le": ("<=", 5)}
    res = aggregate_to_leaves(depth, SRC, ids, lv, ci, stats=("count",), thresholds=ops)
    pos = _brute(ids, val, None, lv, ci)
    for k, p in enumerate(pos):
        x = depth[np.asarray(p, dtype=int)]
        assert res["gt"][k] == pytest.approx((x > 5).mean())
        assert res["ge"][k] == pytest.approx((x >= 5).mean())
        assert res["lt"][k] == pytest.approx((x < 5).mean())
        assert res["le"][k] == pytest.approx((x <= 5).mean())


def test_raster_valid_mask_and_fallback_respects_it(scene):
    _, lv, ci, _, _ = scene
    lon1 = np.linspace(8.0, 12.5, 23)
    lat1 = np.linspace(43.5, 46.5, 17)
    lon, lat = np.meshgrid(lon1, lat1)
    val = np.sin(lon) + np.cos(2 * lat)
    wet = (np.arange(val.size).reshape(val.shape) % 3) != 0
    res = raster_to_leaves(
        val, lon1, lat1, lv, ci, valid=wet, fallback="nearest", max_distance_m=None
    )
    own = _containing_brute(lon.ravel(), lat.ravel(), lv, ci)
    for k in range(lv.size):
        w = wet.ravel()[own == k]
        if w.size:  # leaves without a pixel are filled by the fallback (one pixel)
            assert res["valid_count"][k] == w.sum()
            assert res["valid_fraction"][k] == w.mean()
        else:
            assert res["pixels"][k] == 1 and res["from_fallback"][k]
            assert res["valid_fraction"][k] == res["valid_count"][k] <= 1
    empty = res["from_fallback"]
    assert empty.any()
    # the fallback value comes from a valid pixel only
    allowed = set(np.round(val[wet], 12))
    for k in np.flatnonzero(res["nearest_distance_m"] > 0):
        if res["count"][k]:
            assert round(float(res["mean"][k]), 12) in allowed
        else:
            assert np.isnan(res["mean"][k])


def test_overlapping_leaves_refused(scene):
    _, lv, ci, ids, val = scene
    bad_l = np.append(lv, 7)
    bad_c = np.append(ci, ci[lv == 6][0] * 4)  # a child of a level-6 leaf
    with pytest.raises(ValueError, match="overlap"):
        aggregate_to_leaves(val, SRC, ids, bad_l, bad_c)


# ---------------------------------------------------------------------------
# review follow-ups
# ---------------------------------------------------------------------------


def _centre(level, cell):
    x, y = nested.healpix_to_lonlat(
        np.array([cell], dtype=np.uint64), int(level), ellipsoid="WGS84"
    )
    return float(x[0]), float(y[0])


def _cell_lonlat(ids):
    lon, lat = nested.healpix_to_lonlat(ids.astype(np.uint64), SRC, ellipsoid="WGS84")
    return np.asarray(lon), np.asarray(lat)


def test_parent_with_nearest_fallback_per_time(scene):
    """A leaf NaN at time t takes the nearest cell valid at t, nothing else changes."""
    _, lv, ci, ids, val = scene
    lon, lat = _cell_lonlat(ids)
    field = np.stack([np.nan_to_num(val, nan=1.0)] * 3) + np.arange(3)[:, None]
    rng = np.random.default_rng(8)
    holes = rng.random(field.shape) < 0.3
    holes[0] = False
    holes[:, rng.random(ids.size) < 0.1] = False
    field[holes] = np.nan
    plain = field_to_leaves(field, SRC, ids, lv, ci, rule="parent")
    res = field_to_leaves(field, SRC, ids, lv, ci, rule="parent", fallback="nearest")
    own = np.isfinite(plain.values)
    np.testing.assert_array_equal(res.values[own], plain.values[own])
    assert (res.distance_m[own] == 0).all()
    assert (~own).any() and np.isfinite(res.values[~own]).all()
    for t in range(3):
        good = np.flatnonzero(np.isfinite(field[t]))
        for k in np.flatnonzero(~own[t])[:12]:
            cx, cy = _centre(lv[k], ci[k])
            d = _GEOD.inv(np.full(good.size, cx), np.full(good.size, cy), lon[good], lat[good])[2]
            assert res.distance_m[t, k] == pytest.approx(d.min(), rel=1e-9, abs=1e-6)
            chosen = res.source_index[t, k]
            assert np.isfinite(field[t, chosen])
            assert res.values[t, k] == field[t, chosen]
    # max_distance_m: far fallbacks become NaN, distance kept
    cut = field_to_leaves(
        field, SRC, ids, lv, ci, rule="parent", fallback="nearest", max_distance_m=1.0
    )
    far = ~own & (cut.distance_m > 1.0)
    assert far.any() and np.isnan(cut.values[far]).all() and (cut.source_index[far] == -1).all()


def test_nearest_validity_is_per_index(scene):
    """(time, depth, cells) with NaN below a depth-dependent seabed: no 'finite everywhere'."""
    _, lv, ci, ids, val = scene
    lon, lat = _cell_lonlat(ids)
    depth_cut = np.array([np.inf, 0.25, -0.25])  # shallower levels lose more cells
    z = (lon - lon.min()) / (lon.max() - lon.min()) - 0.5
    field = np.empty((2, 3, ids.size))
    for d_i, cut in enumerate(depth_cut):
        base = np.where(z < cut, np.nan_to_num(val), np.nan)
        field[:, d_i] = base[None, :] + np.arange(2)[:, None]
    res = field_to_leaves(field, SRC, ids, lv, ci, rule="nearest")
    assert res.values.shape == (2, 3, lv.size)
    for d_i in range(3):
        good = np.flatnonzero(np.isfinite(field[0, d_i]))
        for k in range(0, lv.size, 7):
            cx, cy = _centre(lv[k], ci[k])
            dd = _GEOD.inv(np.full(good.size, cx), np.full(good.size, cy), lon[good], lat[good])[2]
            for t in range(2):
                assert res.distance_m[t, d_i, k] == pytest.approx(dd.min(), rel=1e-9, abs=1e-6)
                assert np.isfinite(res.values[t, d_i, k])
                assert np.isfinite(field[t, d_i, res.source_index[t, d_i, k]])
    # the deepest layer (most NaN) matches farther cells than the surface one
    assert res.distance_m[0, 2].max() > res.distance_m[0, 0].max()


def test_parent_source_index_minus_one_when_never_valid(scene):
    _, lv, ci, ids, val = scene
    wet = np.ones(ids.size, bool)
    k = np.flatnonzero(lv == 11)[0]
    cell = int(ci[k]) >> 2
    wet[np.flatnonzero(ids == cell)[0]] = False
    res = field_to_leaves(np.nan_to_num(val), SRC, ids, lv, ci, valid=wet)
    assert res.source_index[k] == -1 and np.isnan(res.values[k]) and np.isnan(res.distance_m[k])


def test_nearest_means_cell_centre_not_containing_cell(scene):
    _, lv, ci, ids, val = scene
    k = np.flatnonzero(lv == 12)[0]
    cell = int(ci[k]) >> 4
    pos = int(np.flatnonzero(ids == cell)[0])
    res = field_to_leaves(np.nan_to_num(val), SRC, ids, lv, ci, rule="nearest")
    lon, lat = _cell_lonlat(ids)
    cx, cy = _centre(lv[k], ci[k])
    d = _GEOD.inv(np.full(ids.size, cx), np.full(ids.size, cy), lon, lat)[2]
    assert res.distance_m[k] == pytest.approx(d.min(), rel=1e-9, abs=1e-6)
    assert d[res.source_index[k]] <= d[pos] + 1e-6  # never worse than the containing cell


def test_reserved_threshold_names_and_bad_specs(scene):
    _, lv, ci, ids, val = scene
    for name in ("mean", "count", "valid_fraction", "valid_count", "pixels", "nearest_distance_m"):
        with pytest.raises(ValueError, match="reserved"):
            aggregate_to_leaves(val, SRC, ids, lv, ci, thresholds={name: 1.0})
    with pytest.raises(ValueError, match="not the string"):
        aggregate_to_leaves(val, SRC, ids, lv, ci, thresholds={"deep": ">20"})
    with pytest.raises(ValueError, match="reserved"):
        raster_to_leaves(np.zeros((2, 2)), [8.0, 9.0], [44.0, 45.0], lv, ci, thresholds={"std": 1})


def test_argument_refusals(scene):
    _, lv, ci, ids, val = scene
    with pytest.raises(ValueError, match="masked"):
        aggregate_to_leaves(np.ma.masked_invalid(val), SRC, ids, lv, ci)
    with pytest.raises(ValueError, match="integer"):
        aggregate_to_leaves(val, 10.0, ids, lv, ci)
    with pytest.raises(ValueError, match="boolean"):
        aggregate_to_leaves(val, SRC, ids, lv, ci, valid=np.where(np.isnan(val), np.nan, 1.0))
    with pytest.raises(ValueError, match="field is empty"):
        field_to_leaves(np.zeros((2, 0)), SRC, np.zeros(0, np.int64), lv, ci)
    with pytest.raises(ValueError, match="fallback"):
        field_to_leaves(val, SRC, ids, lv, ci, rule="nearest", fallback="nearest")
    with pytest.raises(ValueError, match="fallback"):
        raster_to_leaves(np.zeros((2, 2)), [8.0, 9.0], [44.0, 45.0], lv, ci, fallback="linear")


@pytest.mark.parametrize("name", ["wgs84", "Wgs84", "WGS84"])
def test_ellipsoid_case_insensitive(scene, name):
    _, lv, ci, ids, val = scene
    ref = field_to_leaves(np.nan_to_num(val), SRC, ids, lv, ci, rule="nearest")
    res = field_to_leaves(np.nan_to_num(val), SRC, ids, lv, ci, rule="nearest", ellipsoid=name)
    np.testing.assert_array_equal(res.distance_m, ref.distance_m)
    r1 = raster_to_leaves(np.ones((3, 3)), [9, 10, 11], [44, 45, 46], lv, ci, ellipsoid=name)
    r0 = raster_to_leaves(np.ones((3, 3)), [9, 10, 11], [44, 45, 46], lv, ci)
    np.testing.assert_array_equal(r1["count"], r0["count"])


def test_ellipsoid_sphere_differs_and_unknown_refused(scene):
    _, lv, ci, ids, val = scene
    f = np.nan_to_num(val)
    a = field_to_leaves(f, SRC, ids, lv, ci, rule="nearest", ellipsoid="WGS84")
    b = field_to_leaves(f, SRC, ids, lv, ci, rule="nearest", ellipsoid="SPHERE")
    assert not np.array_equal(a.distance_m, b.distance_m)
    with pytest.raises(ValueError, match="unknown ellipsoid"):
        field_to_leaves(f, SRC, ids, lv, ci, rule="parent", ellipsoid="nowhere")
    with pytest.raises(ValueError, match="unknown ellipsoid"):
        raster_to_leaves(np.ones((2, 2)), [9, 10], [44, 45], lv, ci, ellipsoid="nowhere")


def test_raster_fallback_only_for_leaves_without_pixel(scene):
    """Land leaves (pixels present, all invalid) stay without data; tiny leaves get a pixel."""
    _, lv, ci, _, _ = scene
    lon1 = np.linspace(8.0, 12.5, 41)
    lat1 = np.linspace(43.5, 46.5, 31)
    lon, lat = np.meshgrid(lon1, lat1)
    val = np.sin(lon) + np.cos(2 * lat)
    wet = lon < 10.5  # land east of 10.5
    plain = raster_to_leaves(val, lon1, lat1, lv, ci, valid=wet)
    fb = raster_to_leaves(
        val, lon1, lat1, lv, ci, valid=wet, fallback="nearest", max_distance_m=None
    )
    land = (plain["pixels"] > 0) & (plain["count"] == 0)
    assert land.any()
    assert np.isnan(fb["mean"][land]).all() and (fb["count"][land] == 0).all()
    assert not fb["from_fallback"][land].any()
    empty = plain["pixels"] == 0
    assert fb["from_fallback"][empty].all() and (fb["pixels"][empty] == 1).all()
    assert (fb["valid_count"] <= fb["pixels"]).all()
    assert (fb["count"] <= fb["valid_count"]).all()
    # a fallback leaf whose nearest pixel is land stays without data, valid_fraction 0
    east = empty & (fb["nearest_distance_m"] > 0)
    wet_pixel = fb["count"][east] == 1
    assert (fb["valid_fraction"][east][wet_pixel] == 1).all()
    assert (fb["valid_fraction"][east][~wet_pixel] == 0).all()
    assert np.isnan(fb["mean"][east][~wet_pixel]).all()
    # max_distance_m
    cut = raster_to_leaves(
        val, lon1, lat1, lv, ci, valid=wet, fallback="nearest", max_distance_m=1.0
    )
    assert not cut["from_fallback"].any() and (cut["pixels"][empty] == 0).all()


def test_blocks_do_not_change_results(scene, monkeypatch):
    _, lv, ci, ids, val = scene
    a = aggregate_to_leaves(val, SRC, ids, lv, ci, valid=np.isfinite(val), thresholds={"t": 1370.0})
    f = np.stack([val, val + 1])
    p = field_to_leaves(f, SRC, ids, lv, ci)
    lon1 = np.linspace(8.0, 12.5, 83)
    lat1 = np.linspace(43.5, 46.5, 61)
    r = raster_to_leaves(np.sin(lon1)[None, :] + lat1[:, None], lon1, lat1, lv, ci)
    monkeypatch.setattr(lvmod, "_BLOCK", 37)
    monkeypatch.setattr(lvmod, "_BLOCK_FIELD", 91)
    b = aggregate_to_leaves(val, SRC, ids, lv, ci, valid=np.isfinite(val), thresholds={"t": 1370.0})
    q = field_to_leaves(f, SRC, ids, lv, ci)
    s = raster_to_leaves(np.sin(lon1)[None, :] + lat1[:, None], lon1, lat1, lv, ci)
    for key in a:
        np.testing.assert_allclose(a[key], b[key], rtol=1e-12, equal_nan=True)
    for key in r:
        np.testing.assert_allclose(r[key], s[key], rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(p.values, q.values, rtol=1e-12, equal_nan=True)
    assert len(lvmod._blocks(np.full(100, 5), 37)) > 5


def test_source_ids_for_leaves(scene):
    _, lv, ci, ids, val = scene
    need = source_ids_for_leaves(SRC, lv, ci)
    pos = _brute(ids, val, None, lv, ci)
    expect = np.unique(np.concatenate([ids[np.asarray(p, dtype=int)] for p in pos]))
    np.testing.assert_array_equal(need, expect)
    sub = np.isin(ids, need)
    full = aggregate_to_leaves(val, SRC, ids, lv, ci)
    part = aggregate_to_leaves(val[sub], SRC, ids[sub], lv, ci)
    np.testing.assert_array_equal(full["count"], part["count"])


def _ring_leaves(level, lon, lat):
    cell = np.unique(
        np.asarray(nested.lonlat_to_healpix(lon, lat, level, ellipsoid="WGS84")).astype(np.int64)
    )
    return np.full(cell.size, level), cell


@pytest.mark.parametrize(
    "lon0,lat0", [(180.0, 0.0), (180.0, 60.0), (0.0, 89.7), (45.0, -89.7), (359.9, 10.0)]
)
def test_poles_and_antimeridian(lon0, lat0):
    """Aggregation, raster and nearest across the antimeridian and at the poles."""
    pts_lon = lon0 + np.linspace(-6, 6, 25) / np.cos(np.radians(min(abs(lat0), 80)))
    if abs(lat0) > 85:
        pts_lon = np.linspace(0, 360, 49)  # all longitudes at the pole
    pts_lat = np.clip(lat0 + np.linspace(-1.2, 1.2, 25), -89.99, 89.99)
    gl, ga = np.meshgrid(pts_lon, pts_lat)
    lv, ci = _ring_leaves(5, gl.ravel(), ga.ravel())
    assert ci.size > 3
    sids = (ci[:, None] * 4**5 + np.arange(4**5)).ravel()  # level-10 source
    slon, slat = nested.healpix_to_lonlat(sids.astype(np.uint64), 10, ellipsoid="WGS84")
    slon, slat = np.asarray(slon), np.asarray(slat)
    val = np.cos(np.radians(slat)) * 100 + np.sin(np.radians(slon))
    agg = aggregate_to_leaves(val, 10, sids, lv, ci)
    for k in range(ci.size):
        inside = (sids >> 10) == ci[k]
        assert agg["count"][k] == 4**5
        np.testing.assert_allclose(agg["mean"][k], val[inside].mean(), rtol=1e-12)
        assert agg["min"][k] == val[inside].min() and agg["max"][k] == val[inside].max()
    # raster straddling the line (longitudes written in 0..360)
    lon1 = np.mod(np.linspace(lon0 - 3, lon0 + 3, 61), 360.0)
    lat1 = np.clip(np.linspace(lat0 - 0.8, lat0 + 0.8, 41), -89.9, 89.9)
    lonm, latm = np.meshgrid(lon1, lat1)
    rv = np.cos(np.radians(latm))
    res = raster_to_leaves(rv, lon1, lat1, lv, ci)
    own = _containing_brute(lonm.ravel(), latm.ravel(), lv, ci)
    for k in range(ci.size):
        x = rv.ravel()[own == k]
        assert res["pixels"][k] == x.size
        if x.size:
            np.testing.assert_allclose(res["mean"][k], x.mean(), rtol=1e-12)
    # nearest: leave out the cells of one leaf, the nearest centre comes from a neighbour
    keep = (sids >> 10) != ci[0]
    near = field_to_leaves(val[keep], 10, sids[keep], lv, ci, rule="nearest")
    g = np.flatnonzero(keep)
    cx, cy = _centre(lv[0], ci[0])
    d = _GEOD.inv(np.full(g.size, cx), np.full(g.size, cy), slon[g], slat[g])[2]
    assert near.distance_m[0] == pytest.approx(d.min(), rel=1e-9, abs=1e-6)


def test_ecef_points_lie_on_the_ellipsoid():
    lon = np.array([0.0, 90.0, 179.9, -45.0, 10.0])
    lat = np.array([0.0, 89.9, -45.0, 60.0, -89.9])
    for name in ("WGS84", "sphere"):
        geod = Geod(ellps=name)
        x, y, z = lvmod._ecef(lon, lat, geod).T
        np.testing.assert_allclose(
            (x**2 + y**2) / geod.a**2 + z**2 / geod.b**2, 1.0, rtol=0, atol=1e-12
        )


def test_raster_fallback_default_stays_within_one_pixel(scene):
    """Leaves outside the raster footprint, or in a NaN-coordinate gap, get nothing by default."""
    _, lv, ci, _, _ = scene
    lon1 = np.linspace(9.0, 11.0, 9)  # only part of the leaf set is covered
    lat1 = np.linspace(44.0, 46.0, 9)
    lon, lat = np.meshgrid(lon1, lat1)
    val = np.sin(lon) + np.cos(2 * lat)
    lon_gap = lon.copy()
    lat_gap = lat.copy()
    lon_gap[3:6, 3:6] = np.nan  # a hole of unknown coordinates
    lat_gap[3:6, 3:6] = np.nan
    for xs, ys in ((lon1, lat1), (lon_gap, lat_gap)):
        default = raster_to_leaves(val, xs, ys, lv, ci, fallback="nearest")
        free = raster_to_leaves(val, xs, ys, lv, ci, fallback="nearest", max_distance_m=None)
        plain = raster_to_leaves(val, xs, ys, lv, ci)
        diag = _GEOD.inv(lon1[0], lat1[0], lon1[1], lat1[1])[2] * 1.1  # one pixel diagonal
        empty = plain["pixels"] == 0
        assert free["from_fallback"][empty].all()
        assert free["nearest_distance_m"].max() > 3 * diag  # unbounded reaches far leaves
        used = default["from_fallback"]
        assert used.any() and (~used & empty).any()
        assert default["nearest_distance_m"][used].max() < diag
        assert np.isnan(default["mean"][~used & empty]).all()
        assert (default["pixels"][~used & empty] == 0).all()
        np.testing.assert_array_equal(default["mean"][used], free["mean"][used])
    # an explicit bound in metres
    lim = float(np.median(default["nearest_distance_m"][default["from_fallback"]]))
    cut = raster_to_leaves(val, lon1, lat1, lv, ci, fallback="nearest", max_distance_m=lim)
    assert (
        cut["from_fallback"].any() and cut["from_fallback"].sum() < default["from_fallback"].sum()
    )
    assert cut["nearest_distance_m"][cut["from_fallback"]].max() <= lim


def test_argument_checks_distance_and_candidates(scene):
    _, lv, ci, ids, val = scene
    f = np.nan_to_num(val)
    for bad in (-1.0, np.nan, "far"):
        with pytest.raises(ValueError, match="max_distance_m"):
            field_to_leaves(f, SRC, ids, lv, ci, rule="nearest", max_distance_m=bad)
    for bad in (0, -2, 1.5):
        with pytest.raises(ValueError, match="candidates"):
            field_to_leaves(f, SRC, ids, lv, ci, rule="nearest", candidates=bad)
    with pytest.warns(UserWarning, match="ignored"):
        field_to_leaves(f, SRC, ids, lv, ci, rule="parent", max_distance_m=5.0)
    with pytest.warns(UserWarning, match="ignored"):
        raster_to_leaves(np.ones((2, 2)), [9, 10], [44, 45], lv, ci, max_distance_m=5.0)


def test_empty_leading_axis_is_consistent(scene):
    _, lv, ci, ids, val = scene
    empty = np.zeros((0, ids.size))
    for rule in ("parent", "nearest"):
        res = field_to_leaves(empty, SRC, ids, lv, ci, rule=rule)
        assert res.values.shape == res.distance_m.shape == res.source_index.shape == (0, lv.size)


def test_pattern_split_trees_match_single_tree(scene):
    """Rows whose usable cells change a little share a base tree: same result as per-row brute force."""
    _, lv, ci, ids, val = scene
    lon, lat = _cell_lonlat(ids)
    rng = np.random.default_rng(11)
    field = np.tile(np.nan_to_num(val), (5, 1))
    field[:, lon > np.median(lon)] = np.nan  # a large unusable block everywhere
    for t in range(5):  # a few cells change from row to row
        field[t, rng.random(ids.size) < 0.02] = np.nan
        field[t, (rng.random(ids.size) < 0.02) & (lon > np.median(lon))] = 1.0
    res = field_to_leaves(field, SRC, ids, lv, ci, rule="nearest")
    for t in range(5):
        good = np.flatnonzero(np.isfinite(field[t]))
        for k in range(0, lv.size, 5):
            cx, cy = _centre(lv[k], ci[k])
            d = _GEOD.inv(np.full(good.size, cx), np.full(good.size, cy), lon[good], lat[good])[2]
            assert res.distance_m[t, k] == pytest.approx(d.min(), rel=1e-9, abs=1e-6)


def test_pixel_diagonal_is_the_largest_geodesic_diagonal():
    lat1 = np.linspace(80.0, 0.0, 400)  # the widest pixels are at the equator, last rows
    lon1 = np.linspace(0.0, 300.0, 400)
    lon, lat = np.meshgrid(lon1, lat1)
    got = lvmod._pixel_diagonal_m(lon, lat, "WGS84")
    brute = _GEOD.inv(
        lon[:-1, :-1].ravel(), lat[:-1, :-1].ravel(), lon[1:, 1:].ravel(), lat[1:, 1:].ravel()
    )[2]
    assert got == pytest.approx(brute.max(), rel=2e-3) and got <= brute.max() + 1e-6
    assert got > 1.5 * brute.min()
    assert lvmod._pixel_diagonal_m(lon[:1], lat[:1], "WGS84") > 0  # a single row: step length
    assert lvmod._pixel_diagonal_m(lon[:1, :1], lat[:1, :1], "WGS84") == np.inf
