"""Tests of ``multiorder_obstacle_distances`` and
``multiorder_filter_operator_from_distances``.

The claim under test: the distances computed once at the largest radius, then
cut down for a smaller ``sigma_m``, give the operator that
``multiorder_filter_operator`` builds directly for that ``sigma_m``, pair for
pair and bit for bit, with the lattice correction and its search limits
around holes included.  The scenes are those of ``test_multiorder_filter.py``
(real HEALPix cells around lon 10, lat 45, WGS84, levels 8 and 9).
"""

from __future__ import annotations

import dataclasses
import re

import numpy as np
import pytest
from _scenes import (
    CELL,
    _dense,
    _mixed,
    _plane,
    _reference_distance,
    _reference_graph,
    _uniform,
    _wall_scene,
)
from healpix_geo import nested
from pyproj import Geod

from healpix_analyse import (
    MultiorderDistances,
    apply_filter_operator,
    multiorder_filter_operator,
    multiorder_filter_operator_from_distances,
    multiorder_obstacle_distances,
    transpose_filter_operator,
)
from healpix_analyse.multiorder_filter import leaf_adjacency

_WGS84 = Geod(ellps="WGS84")
SIGMAS = (1.5 * CELL, 2.5 * CELL, 4.0 * CELL)


def _same(a, b):
    assert a.n_columns == b.n_columns
    assert np.array_equal(a.row_offsets, b.row_offsets)
    assert np.array_equal(a.column_indices, b.column_indices)
    assert np.array_equal(a.weights, b.weights)  # bit-identical


def _scene():
    """Mixed levels with a hole, a blocked band and a river-like contact cut."""
    levels, ids = _mixed(10)
    u, v = _plane(levels, ids)
    keep = ~(np.hypot(u + 2.0, v - 1.0) <= 1.5)  # a hole
    levels, ids, u, v = levels[keep], ids[keep], u[keep], v[keep]
    blocked = (np.abs(u - 2.5) <= 0.6) & (np.abs(v) <= 3.0)
    wet = np.random.default_rng(4).uniform(0.2, 1.0, ids.size)
    first, second, _ = leaf_adjacency(levels, ids)
    drop = (np.abs(v[first] - 4.0) < 0.5) & (np.abs(v[second] - 4.0) < 0.5)
    contacts = (first[~drop], second[~drop])
    return levels, ids, blocked, wet, contacts


@pytest.mark.parametrize("shortest_path", ["builtin", "scipy"])
@pytest.mark.parametrize("normalization", ["source", "present"])
@pytest.mark.parametrize("correction", ["none", "lattice"])
def test_operators_from_distances_equal_direct_builds(correction, normalization, shortest_path):
    if shortest_path == "scipy":
        pytest.importorskip("scipy")
    levels, ids, blocked, wet, contacts = _scene()
    truncate = 3.5
    kw = {
        "correction": correction,
        "blocked": blocked,
        "open_fraction": wet,
        "passages": contacts,
        "shortest_path": shortest_path,
    }
    distances = multiorder_obstacle_distances(
        levels, ids, max_distance_m=truncate * max(SIGMAS), **kw
    )
    assert distances.ellipsoid == "WGS84"
    for sigma in SIGMAS:
        direct = multiorder_filter_operator(
            levels, ids, sigma_m=sigma, truncate=truncate, normalization=normalization, **kw
        )
        cut = multiorder_filter_operator_from_distances(
            distances,
            sigma_m=sigma,
            truncate=truncate,
            normalization=normalization,
        )
        _same(direct, cut)


def test_area_weights_false_and_sphere_are_carried_by_the_object():
    levels, ids, blocked, wet, _ = _scene()
    kw = {
        "blocked": blocked,
        "open_fraction": wet,
        "area_weights": False,
        "ellipsoid": "sphere",
        "correction": "lattice",
    }
    distances = multiorder_obstacle_distances(levels, ids, max_distance_m=4.0 * SIGMAS[-1], **kw)
    assert distances.ellipsoid == "sphere"
    assert np.all(distances.leaf_weight == 1.0)
    _same(
        multiorder_filter_operator(levels, ids, sigma_m=SIGMAS[0], **kw),
        multiorder_filter_operator_from_distances(distances, sigma_m=SIGMAS[0]),
    )


@pytest.mark.parametrize("shortest_path", ["builtin", "scipy"])
@pytest.mark.parametrize("seed", [0, 2, 5])
def test_lattice_with_holes_cut_down_equals_direct(seed, shortest_path):
    """Random holes and a blocked band: for every radius up to the stored
    one, the retry rule of the direct build is reproduced exactly."""
    if shortest_path == "scipy":
        pytest.importorskip("scipy")
    levels, ids = _mixed(6)
    keep = np.random.default_rng(seed).random(ids.size) > 0.08
    levels, ids = levels[keep], ids[keep]
    u, v = _plane(levels, ids)
    blocked = (np.abs(u - v) < 0.8) & (np.abs(u + v) < 6.0)
    kw = {"correction": "lattice", "blocked": blocked, "shortest_path": shortest_path}
    distances = multiorder_obstacle_distances(levels, ids, max_distance_m=12.0 * CELL, **kw)
    assert np.isfinite(distances.rim_reach).any()  # holes are within reach
    for sigma in (0.5 * CELL, 1.0 * CELL, 2.0 * CELL, 3.0 * CELL):
        _same(
            multiorder_filter_operator(levels, ids, sigma_m=sigma, **kw),
            multiorder_filter_operator_from_distances(distances, sigma_m=sigma),
        )


def test_long_hole_is_a_barrier_only_for_the_radii_it_is_longer_than():
    """A wall of absent leaves: the detour is above three radii of a small
    sigma (the pair across is dropped, as documented) and below three radii
    of a large one.  A distance object built for the large radius must not
    leak the pair across into the small operator."""
    levels, ids, u, v, blocked = _wall_scene(20, 16.0)
    kw = {"correction": "lattice", "blocked": blocked}
    small, large = 2.0 * CELL, 6.0 * CELL
    distances = multiorder_obstacle_distances(levels, ids, max_distance_m=4.0 * large, **kw)
    left = int(np.argmin(np.hypot(u + 1.0, v)))
    right = int(np.argmin(np.hypot(u - 1.0, v)))
    # the stored pair is there ...
    sources, _ = distances.distances_from(left)
    assert right in sources
    # ... the small operator drops it, as a direct build does, the large keeps it
    op_small = multiorder_filter_operator_from_distances(distances, sigma_m=small)
    op_large = multiorder_filter_operator_from_distances(distances, sigma_m=large)
    assert _dense(op_small)[right, left] == 0
    assert _dense(op_large)[right, left] > 0
    _same(op_small, multiorder_filter_operator(levels, ids, sigma_m=small, **kw))
    _same(op_large, multiorder_filter_operator(levels, ids, sigma_m=large, **kw))
    # without the stored limits a plain cut at d <= R would keep the pair
    assert (
        distances.distance[(distances.target == right) & (distances.source == left)][0]
        <= 4.0 * small
    )


def test_the_radius_must_fit_in_the_stored_distance():
    levels, ids = _uniform(3)
    distances = multiorder_obstacle_distances(levels, ids, max_distance_m=3.0 * CELL)
    multiorder_filter_operator_from_distances(
        distances, sigma_m=0.75 * CELL, truncate=4.0
    )  # exactly the maximum: allowed
    with pytest.raises(ValueError, match="exceeds the maximum distance"):
        multiorder_filter_operator_from_distances(distances, sigma_m=1.0 * CELL)
    with pytest.raises(ValueError, match="sigma_m"):
        multiorder_filter_operator_from_distances(distances, sigma_m=-1.0)
    with pytest.raises(ValueError, match="normalization"):
        multiorder_filter_operator_from_distances(
            distances, sigma_m=CELL, normalization="full_disc"
        )
    with pytest.raises(ValueError, match="max_distance_m"):
        multiorder_obstacle_distances(levels, ids, max_distance_m=0.0)
    with pytest.raises(ValueError, match="correction"):
        multiorder_obstacle_distances(levels, ids, max_distance_m=CELL, correction="x")
    with pytest.raises(ValueError, match="shortest_path"):
        multiorder_obstacle_distances(levels, ids, max_distance_m=CELL, shortest_path="networkx")


def test_shortest_path_auto_follows_scipy():
    levels, ids, blocked, wet, _ = _scene()
    kw = {"max_distance_m": 3.0 * CELL, "blocked": blocked, "open_fraction": wet}
    auto = multiorder_obstacle_distances(levels, ids, shortest_path="auto", **kw)
    try:
        import scipy  # noqa: F401
    except ImportError:
        want = multiorder_obstacle_distances(levels, ids, shortest_path="builtin", **kw)
        assert np.array_equal(auto.distance, want.distance)
        return
    want = multiorder_obstacle_distances(levels, ids, shortest_path="scipy", **kw)
    assert np.array_equal(auto.distance, want.distance)
    built = multiorder_obstacle_distances(levels, ids, shortest_path="builtin", **kw)
    assert np.array_equal(auto.source, built.source)  # the same pairs
    np.testing.assert_allclose(auto.distance, built.distance, rtol=1e-12)


@pytest.mark.parametrize("correction", ["none", "lattice"])
def test_save_and_load_round_trip(tmp_path, correction):
    levels, ids, blocked, wet, contacts = _scene()
    distances = multiorder_obstacle_distances(
        levels,
        ids,
        max_distance_m=4.0 * SIGMAS[1],
        correction=correction,
        blocked=blocked,
        open_fraction=wet,
        passages=contacts,
    )
    path = tmp_path / "distances.npz"
    distances.save(path)
    with np.load(path, allow_pickle=False) as data:  # no pickled object
        assert all(data[k].dtype != object for k in data.files)
    back = MultiorderDistances.load(path)
    for field in dataclasses.fields(MultiorderDistances):
        a, b = getattr(distances, field.name), getattr(back, field.name)
        if isinstance(a, np.ndarray):
            assert np.array_equal(a, b) and a.dtype == b.dtype, field.name
            assert not b.flags.writeable
        else:
            assert a == b and type(a) is type(b), field.name
    assert back.correction == correction and back.ellipsoid == "WGS84"
    assert back.shortest_path in ("builtin", "scipy")  # never "auto"
    assert back.area_weights is True
    assert back.version == distances.version != ""
    _same(
        multiorder_filter_operator_from_distances(distances, sigma_m=SIGMAS[0]),
        multiorder_filter_operator_from_distances(back, sigma_m=SIGMAS[0]),
    )


def test_the_object_is_read_only():
    levels, ids = _uniform(3)
    distances = multiorder_obstacle_distances(
        levels, ids, max_distance_m=2.0 * CELL, correction="lattice"
    )
    for name in ("target", "source", "distance", "open_path", "rim_reach"):
        with pytest.raises(ValueError):
            getattr(distances, name)[0] = 0
    with pytest.raises(AttributeError):  # frozen
        distances.max_distance_m = 1.0
    with pytest.raises(AttributeError):
        distances.distance = distances.distance
    same = distances
    assert distances == same  # identity: no elementwise ``==`` on arrays


def test_distances_from_one_leaf_against_the_brute_force_path():
    levels, ids, blocked, _, _ = _scene()
    distances = multiorder_obstacle_distances(
        levels, ids, max_distance_m=5.0 * CELL, blocked=blocked
    )
    graph = _reference_graph(levels, ids, blocked)
    for leaf in (0, ids.size // 3, ids.size - 1):
        sources, metres = distances.distances_from(leaf)
        if blocked[leaf]:
            assert sources.size == 0
            continue
        want = _reference_distance(graph, leaf)
        inside = np.flatnonzero((want <= 5.0 * CELL) & ~blocked)
        assert np.array_equal(sources, inside)
        np.testing.assert_allclose(metres, want[inside], rtol=1e-9)
        assert metres[sources == leaf][0] == 0.0
    blocked_leaf = int(np.flatnonzero(blocked)[0])
    assert distances.distances_from(blocked_leaf)[0].size == 0
    with pytest.raises(IndexError):
        distances.distances_from(ids.size)


def test_transpose_of_a_multiorder_operator_is_the_backward_pass():
    levels, ids, blocked, wet, _ = _scene()
    op = multiorder_filter_operator(
        levels, ids, sigma_m=SIGMAS[1], blocked=blocked, open_fraction=wet
    )
    top = transpose_filter_operator(op)
    rng = np.random.default_rng(0)
    values = rng.normal(size=(2, ids.size))
    np.testing.assert_allclose(
        apply_filter_operator(values, *top),
        values @ _dense(op),
        rtol=1e-12,
        atol=1e-15,
    )
    # "source" normalisation: a signal of masses keeps its total, and the
    # transpose of the operator keeps the total of what it receives per column
    np.testing.assert_allclose(_dense(op).sum(axis=0)[~blocked], 1.0, rtol=1e-12)


# ------------------------------------------------------------ ellipsoid


def _pair_table(distances):
    return {
        (int(t), int(s)): float(d)
        for t, s, d in zip(distances.target, distances.source, distances.distance)
    }


def test_wgs84_and_sphere_follow_their_own_ellipsoid():
    """The ellipsoid sets the centres (geodetic against authalic latitude, up
    to 0.13 degree) and the geodesic of every hop: a hop between two leaves is
    the geodesic, on that ellipsoid, between the centres of that ellipsoid
    (healpix_geo's sphere has radius 6 370 997 m).  The graph is the same and
    the two sets of distances differ by less than one percent."""
    from healpix_analyse._ellipsoid import geod_of

    levels, ids = _mixed(10)
    radius = 4.0 * CELL
    tables = {}
    for name in ("WGS84", "sphere"):
        distances = multiorder_obstacle_distances(
            levels, ids, max_distance_m=radius, ellipsoid=name
        )
        assert distances.ellipsoid == name
        tables[name] = _pair_table(distances)
        # a one-hop pair: the geodesic between the centres, with this ellipsoid
        first, second, _ = leaf_adjacency(levels, ids)
        lon = np.empty(ids.size)
        lat = np.empty(ids.size)
        for level in np.unique(levels):
            m = levels == level
            x, y = nested.healpix_to_lonlat(ids[m], int(level), ellipsoid=name)
            lon[m], lat[m] = np.asarray(x), np.asarray(y)
        for a, b in list(zip(first.tolist(), second.tolist()))[::37]:
            want = geod_of(name).inv(lon[a], lat[a], lon[b], lat[b])[2]
            assert tables[name][(a, b)] == pytest.approx(want, rel=1e-9)
    wgs84, sphere = tables["WGS84"], tables["sphere"]
    both = sorted(set(wgs84) & set(sphere))
    only = set(wgs84) ^ set(sphere)
    assert len(only) < 0.02 * len(both)  # pairs at the very edge of the radius
    a = np.array([wgs84[k] for k in both])
    b = np.array([sphere[k] for k in both])
    assert np.any(a != b)  # the ellipsoid is not ignored
    off = a > 0
    # the radii differ by up to 0.3 % (6 357 to 6 378 km against 6 371 km) and
    # the centres move by about 0.1 degree here
    assert np.max(np.abs(a[off] - b[off]) / a[off]) < 1e-2
    # the operators differ little, and are both exactly conserving
    for name in ("WGS84", "sphere"):
        op = multiorder_filter_operator(levels, ids, sigma_m=CELL, ellipsoid=name)
        np.testing.assert_allclose(_dense(op).sum(axis=0), 1.0, rtol=1e-12)


def test_what_was_used_is_recorded():
    levels, ids = _uniform(3)
    auto = multiorder_obstacle_distances(levels, ids, max_distance_m=2.0 * CELL)
    assert auto.shortest_path in ("builtin", "scipy")
    built = multiorder_obstacle_distances(
        levels,
        ids,
        max_distance_m=2.0 * CELL,
        shortest_path="builtin",
        area_weights=False,
    )
    assert built.shortest_path == "builtin" and built.area_weights is False
    assert built.version == auto.version


def test_matches_tells_the_leaf_set_and_its_order():
    levels, ids = _mixed(4)
    distances = multiorder_obstacle_distances(levels, ids, max_distance_m=CELL)
    assert distances.matches(levels, ids)
    assert distances.matches(levels.tolist(), ids.tolist())
    assert not distances.matches(levels[::-1], ids[::-1])  # another order
    assert not distances.matches(levels[:-1], ids[:-1])
    other = ids.copy()
    other[0] += 1
    assert not distances.matches(levels, other)


def _saved(tmp_path, correction="lattice"):
    levels, ids = _uniform(3)
    distances = multiorder_obstacle_distances(
        levels, ids, max_distance_m=2.0 * CELL, correction=correction
    )
    path = tmp_path / "d.npz"
    distances.save(path)
    return path


def _rewrite(path, drop=(), **replace):
    with np.load(path, allow_pickle=False) as data:
        content = {k: data[k] for k in data.files if k not in drop}
    content.update({k: np.asarray(v) for k, v in replace.items()})
    np.savez(path, **content)


@pytest.mark.parametrize(
    "name",
    ["levels", "cell_ids", "target", "source", "distance", "leaf_weight", "blocked"],
)
def test_load_refuses_a_file_without_a_required_array(tmp_path, name):
    path = _saved(tmp_path, "none")
    _rewrite(path, drop=(name,))
    with pytest.raises(ValueError, match=name):
        MultiorderDistances.load(path)


@pytest.mark.parametrize("name", ["open_path", "free_path", "rim_reach"])
def test_load_refuses_a_lattice_file_without_its_arrays(tmp_path, name):
    path = _saved(tmp_path, "lattice")
    _rewrite(path, drop=(name,))
    with pytest.raises(ValueError, match=name):
        MultiorderDistances.load(path)


@pytest.mark.parametrize(
    "drop",
    [
        "format",
        "max_distance_m",
        "correction",
        "ellipsoid",
        "shortest_path",
        "area_weights",
        "version",
    ],
)
def test_load_refuses_a_file_without_a_setting(tmp_path, drop):
    path = _saved(tmp_path, "none")
    _rewrite(path, drop=(drop,))
    with pytest.raises(ValueError, match="not a saved MultiorderDistances"):
        MultiorderDistances.load(path)


def test_load_refuses_other_files(tmp_path):
    np.save(tmp_path / "a.npy", np.arange(3))
    with pytest.raises(ValueError, match="not a saved"):
        MultiorderDistances.load(tmp_path / "a.npy")
    other = tmp_path / "b.npz"
    np.savez(other, x=np.arange(3))
    with pytest.raises(ValueError, match="not a saved"):
        MultiorderDistances.load(other)
    text = tmp_path / "c.npz"
    text.write_text("not an archive")
    with pytest.raises(ValueError, match="not a saved"):
        MultiorderDistances.load(text)
    path = _saved(tmp_path, "none")
    _rewrite(path, format=99)
    with pytest.raises(ValueError, match="Unsupported format"):
        MultiorderDistances.load(path)
    path = _saved(tmp_path, "none")
    _rewrite(path, correction="x")
    with pytest.raises(ValueError, match="correction"):
        MultiorderDistances.load(path)


def test_load_refuses_arrays_that_do_not_fit_together(tmp_path):
    path = _saved(tmp_path, "none")
    _rewrite(path, distance=np.zeros(3))
    with pytest.raises(ValueError, match="one value per pair"):
        MultiorderDistances.load(path)


@pytest.mark.parametrize("through", ["operator", "distances"])
def test_the_contact_warning_points_at_the_caller(through):
    levels, ids = _uniform(3)
    bad = (np.array([0]), np.array([ids.size - 1]))  # not neighbours
    build = {
        "operator": lambda: multiorder_filter_operator(levels, ids, sigma_m=CELL, passages=bad),
        "distances": lambda: multiorder_obstacle_distances(
            levels, ids, max_distance_m=4.0 * CELL, passages=bad
        ),
    }[through]
    with pytest.warns(UserWarning, match="passages") as record:
        build()
    assert re.search(r"test_multiorder_distances\.py$", record[0].filename)


def test_load_accepts_the_name_given_to_save(tmp_path):
    """save("x") writes x.npz; load("x") reads it back."""
    levels, ids = _uniform(3)
    distances = multiorder_obstacle_distances(levels, ids, max_distance_m=2.0 * CELL)
    distances.save(str(tmp_path / "x"))
    assert (tmp_path / "x.npz").exists()
    back = MultiorderDistances.load(str(tmp_path / "x"))
    np.testing.assert_array_equal(back.distance, distances.distance)
    back = MultiorderDistances.load(tmp_path / "x")  # a Path too
    np.testing.assert_array_equal(back.source, distances.source)
