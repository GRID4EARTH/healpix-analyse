"""The Gaussian operator of a large domain is built a block of rows at a time.

Every test compares with the single pass over the whole domain and asks for
the same arrays, bit for bit: a block boundary must not change a pair, a
distance or a weight.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest
from healpix_geo import nested

import healpix_analyse.radial_filter  # noqa: F401  (the module; the package exports the function)
from healpix_analyse import _neighbourhood, gaussian_filter_operator
from healpix_analyse._neighbourhood import (
    _centre_blocks,
    build_metric_neighbourhood_geometry,
    build_outside_domain_distances,
)

radial_filter = sys.modules["healpix_analyse.radial_filter"]

LEVEL = 9
ONE_BLOCK = 10**12


@pytest.fixture(scope="module")
def cells():
    """Cells of a 3 x 3 degree patch with holes, not sorted."""
    rng = np.random.default_rng(0)
    lon, lat = np.meshgrid(np.arange(140.0, 143.0, 0.05), np.arange(33.0, 36.0, 0.05))
    ids = np.unique(nested.lonlat_to_healpix(lon.ravel(), lat.ravel(), LEVEL, ellipsoid="WGS84"))
    return rng.permutation(ids[rng.random(ids.size) > 0.15]).astype(np.uint64)


def _same(first, second):
    assert first.dtype == second.dtype
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("max_candidate_pairs", [1, 700, 40_000])
def test_geometry_does_not_depend_on_the_block_size(cells, max_candidate_pairs):
    radius = 60_000.0
    whole = build_metric_neighbourhood_geometry(cells, radius, LEVEL, max_candidate_pairs=ONE_BLOCK)
    blocks = build_metric_neighbourhood_geometry(
        cells, radius, LEVEL, max_candidate_pairs=max_candidate_pairs
    )
    assert len(_centre_blocks(cells.size, radius, LEVEL, max_candidate_pairs)) > 1
    _same(whole.center_ids, blocks.center_ids)
    _same(whole.neighbour_indices, blocks.neighbour_indices)
    _same(whole.row_offsets, blocks.row_offsets)
    _same(whole.distance_m, blocks.distance_m)

    whole_outside = build_outside_domain_distances(
        cells, radius, LEVEL, max_candidate_pairs=ONE_BLOCK
    )
    blocks_outside = build_outside_domain_distances(
        cells, radius, LEVEL, max_candidate_pairs=max_candidate_pairs
    )
    assert whole_outside[1].size > 0
    for first, second in zip(whole_outside, blocks_outside, strict=True):
        _same(first, second)


def test_blocks_cover_every_centre_once():
    blocks = _centre_blocks(1000, 60_000.0, LEVEL, 5000)
    assert blocks[0][0] == 0 and blocks[-1][1] == 1000
    assert all(stop == start for (_, stop), (start, _) in zip(blocks, blocks[1:], strict=False))
    assert _centre_blocks(1000, 60_000.0, LEVEL, ONE_BLOCK) == [(0, 1000)]
    # one centre per block when a single disc exceeds the limit
    assert len(_centre_blocks(7, 60_000.0, LEVEL, 1)) == 7


@pytest.mark.parametrize("value", [0, -3])
def test_block_size_must_be_positive(cells, value):
    with pytest.raises(ValueError, match="max_candidate_pairs"):
        build_metric_neighbourhood_geometry(cells, 1000.0, LEVEL, max_candidate_pairs=value)


@pytest.mark.parametrize("value", [2.5, True, "4"])
def test_block_size_must_be_an_integer(cells, value):
    with pytest.raises(TypeError, match="max_candidate_pairs"):
        build_outside_domain_distances(cells, 1000.0, LEVEL, max_candidate_pairs=value)


@pytest.mark.parametrize("normalization", ["present", "full_disc"])
@pytest.mark.parametrize("width_rule", ["sampled", "matched"])
@pytest.mark.parametrize("sigma_m", [3_000.0, 12_000.0, 40_000.0])
@pytest.mark.parametrize("with_domain", [False, True])
def test_operator_in_blocks_is_the_single_pass(
    cells, monkeypatch, normalization, width_rule, sigma_m, with_domain
):
    """``sigma_m`` covers the blend with the identity (below the cell size),
    the matched shape and a wide kernel; the domain is a subset of the cells."""
    domain = cells[: 2 * cells.size // 3][::-1].copy() if with_domain else None
    options = dict(
        sigma_m=sigma_m, normalization=normalization, width_rule=width_rule, domain=domain
    )

    monkeypatch.setattr(_neighbourhood, "_MAX_CANDIDATE_PAIRS", ONE_BLOCK)
    whole = gaussian_filter_operator(cells, LEVEL, **options)

    called = []
    in_blocks = radial_filter._gaussian_operator_in_blocks

    def recording(*args, **kwargs):
        called.append(True)
        return in_blocks(*args, **kwargs)

    monkeypatch.setattr(radial_filter, "_gaussian_operator_in_blocks", recording)
    assert not called
    for max_candidate_pairs in (300, 5_000):
        monkeypatch.setattr(_neighbourhood, "_MAX_CANDIDATE_PAIRS", max_candidate_pairs)
        called.clear()
        blocks = gaussian_filter_operator(cells, LEVEL, **options)
        assert called == [True]
        _same(whole.row_offsets, blocks.row_offsets)
        _same(whole.column_indices, blocks.column_indices)
        _same(whole.weights, blocks.weights)
        assert whole.n_columns == blocks.n_columns


@pytest.mark.parametrize(
    "options",
    [
        dict(normalization="source"),
        dict(normalization="full_disc", blocked=True),
    ],
)
def test_source_normalisation_and_blocked_cells_keep_the_single_pass(cells, monkeypatch, options):
    """Their weights depend on other rows (column sums, paths through water)."""
    options = dict(options)
    if options.pop("blocked", False):
        options["blocked_cells"] = cells[::7]
    monkeypatch.setattr(_neighbourhood, "_MAX_CANDIDATE_PAIRS", 900)

    def refuse(*args, **kwargs):
        raise AssertionError("built in blocks")

    monkeypatch.setattr(radial_filter, "_gaussian_operator_in_blocks", refuse)
    operator = gaussian_filter_operator(cells, LEVEL, sigma_m=12_000.0, **options)
    assert operator.weights.size > 0
