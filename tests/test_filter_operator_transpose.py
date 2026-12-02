"""Tests of ``transpose_filter_operator``.

The transpose is checked against SciPy's, entry by entry, and through
``apply_filter_operator`` on NumPy and Torch input, for a hand-made
rectangular operator (with empty rows and empty columns) and for the operators
of ``gaussian_filter_operator`` (with and without a barrier).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from healpix_geo import nested

from healpix_analyse import (
    FilterOperator,
    apply_filter_operator,
    gaussian_filter_operator,
    transpose_filter_operator,
)
from healpix_analyse.radial_filter import _cell_size_m

sp = pytest.importorskip("scipy.sparse")

LEVEL = 8


def _matrix(op):
    return sp.csr_matrix(
        (op.weights, op.column_indices, op.row_offsets),
        shape=(op.row_offsets.size - 1, op.n_columns),
    )


def _patch(k=4):
    centre = np.asarray(
        nested.lonlat_to_healpix(
            np.array([10.0]), np.array([45.0]), LEVEL, ellipsoid="WGS84"
        ),
        dtype=np.uint64,
    )
    ring = np.asarray(nested.kth_neighbourhood(centre, LEVEL, k))[0]
    return ring[ring >= 0].astype(np.int64)


def _rectangular():
    rng = np.random.default_rng(3)
    dense = rng.random((7, 11)) * (rng.random((7, 11)) < 0.3)
    dense[2, :] = 0  # an empty row
    dense[:, 5] = 0  # an empty column
    matrix = sp.csr_matrix(dense)
    matrix.sort_indices()
    return FilterOperator(
        matrix.indptr.astype(np.int64),
        matrix.indices.astype(np.int64),
        matrix.data.copy(),
        11,
    )


def _gaussian(blocked):
    ids = _patch()
    kw = {}
    if blocked:
        kw["blocked_cells"] = ids[np.arange(ids.size) % 7 == 3]
    return gaussian_filter_operator(
        ids, LEVEL, sigma_m=1.5 * _cell_size_m(LEVEL), normalization="source", **kw
    )


@pytest.mark.parametrize("make", [_rectangular, lambda: _gaussian(False),
                                  lambda: _gaussian(True)])
def test_transpose_equals_scipy(make):
    op = make()
    out = transpose_filter_operator(op)
    want = _matrix(op).T.tocsr()
    want.sort_indices()
    assert isinstance(out, FilterOperator)
    assert out.n_columns == op.row_offsets.size - 1
    assert out.row_offsets.size - 1 == op.n_columns
    assert np.array_equal(out.row_offsets, want.indptr)
    assert np.array_equal(out.column_indices, want.indices)
    assert np.array_equal(out.weights, want.data)  # same numbers, moved


@pytest.mark.parametrize("make", [_rectangular, lambda: _gaussian(True)])
def test_applying_the_transpose_is_the_transposed_product(make):
    op = make()
    top = transpose_filter_operator(op)
    rng = np.random.default_rng(0)
    values = rng.normal(size=(3, op.row_offsets.size - 1))
    want = values @ _matrix(op).toarray()  # (A.T @ v) for each row v
    got = apply_filter_operator(values, *top)
    np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-15)
    got_torch = apply_filter_operator(torch.from_numpy(values), *top)
    np.testing.assert_allclose(got_torch.numpy(), want, rtol=1e-13, atol=1e-15)
    one = apply_filter_operator(values[0], *top)
    np.testing.assert_allclose(one, want[0], rtol=1e-13, atol=1e-15)


def test_adjoint_identity_and_double_transpose():
    op = _gaussian(True)
    n = op.n_columns
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=n), rng.normal(size=n)
    lhs = apply_filter_operator(x, *op) @ y
    rhs = x @ apply_filter_operator(y, *transpose_filter_operator(op))
    assert lhs == pytest.approx(rhs, rel=1e-12)
    back = transpose_filter_operator(transpose_filter_operator(op))
    assert np.array_equal(back.row_offsets, op.row_offsets)
    assert np.array_equal(_matrix(back).toarray(), _matrix(op).toarray())


def test_empty_operator():
    op = FilterOperator(
        np.zeros(4, np.int64), np.empty(0, np.int64), np.empty(0), 2
    )
    out = transpose_filter_operator(op)
    assert out.n_columns == 3
    assert np.array_equal(out.row_offsets, [0, 0, 0])
    assert out.column_indices.size == 0
