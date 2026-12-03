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

from healpix_analyse import aggregate_to_leaves, field_to_leaves, raster_to_leaves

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
    fb = raster_to_leaves(val, lon1, lat1, lv, ci, fallback="nearest")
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
    got = np.isfinite(res.values).any(axis=0)
    np.testing.assert_array_equal(res.distance_m == 0, got)
    assert np.isnan(res.distance_m[~got]).all()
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
            assert res.source_index[k] == where[c]
        else:
            assert res.source_index[k] == -1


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
    field[:, np.nan_to_num(val) > 1500] = np.nan  # no-op guard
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
    far = 0
    for k in range(lv.size):
        d = _GEOD.inv(np.full(good.size, cx[k]), np.full(good.size, cy[k]), lon[good], lat[good])[2]
        assert res.distance_m[k] == pytest.approx(d.min(), rel=1e-9, abs=1e-6)
        # centres of coarse leaves can sit exactly between cells: accept any tied cell
        chosen = res.source_index[k]
        assert chosen in good
        assert d[np.searchsorted(good, chosen)] == pytest.approx(d.min(), rel=1e-9, abs=1e-6)
        np.testing.assert_array_equal(res.values[:, k], field[:, chosen])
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
    res = raster_to_leaves(val, lon1, lat1, lv, ci, valid=wet, fallback="nearest")
    own = _containing_brute(lon.ravel(), lat.ravel(), lv, ci)
    for k in range(lv.size):
        w = wet.ravel()[own == k]
        assert res["valid_count"][k] == w.sum()
        assert res["valid_fraction"][k] == (w.mean() if w.size else 0)
    empty = res["pixels"] == 0
    assert empty.any()
    # the fallback value comes from a valid pixel only
    allowed = set(np.round(val[wet], 12))
    for k in np.flatnonzero(res["nearest_distance_m"] > 0):
        assert round(float(res["mean"][k]), 12) in allowed


def test_overlapping_leaves_refused(scene):
    _, lv, ci, ids, val = scene
    bad_l = np.append(lv, 7)
    bad_c = np.append(ci, ci[lv == 6][0] * 4)  # a child of a level-6 leaf
    with pytest.raises(ValueError, match="overlap"):
        aggregate_to_leaves(val, SRC, ids, bad_l, bad_c)
