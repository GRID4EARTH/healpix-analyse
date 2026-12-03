"""Tests of ``filter_operator_csr``: the CSR apply equals the gather path."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import torch
from test_multiorder_filter import SIGMA, _three_levels

from healpix_analyse import (
    FilterOperator,
    apply_filter_operator,
    filter_operator_csr,
    multiorder_filter_operator,
    transpose_filter_operator,
)

rf = sys.modules["healpix_analyse.radial_filter"]  # the package name is a function
BACKENDS = ["torch", "scipy"]


def _random_operator(n_rows=60, n_cols=50, seed=0, empty_rows=(3, 17)):
    rng = np.random.default_rng(seed)
    counts = rng.integers(1, 12, n_rows)
    counts[list(empty_rows)] = 0
    offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    cols = rng.integers(0, n_cols, offsets[-1]).astype(np.int64)
    weights = rng.random(offsets[-1])
    return FilterOperator(offsets, cols, weights, n_cols)


def _multiorder():
    levels, ids = _three_levels(4)
    return multiorder_filter_operator(levels, ids, sigma_m=SIGMA)


def _reference(values, op, **kw):
    # the small operators here stay below the automatic CSR threshold
    assert op.weights.size < rf._AUTO_CSR_MIN_NNZ
    return apply_filter_operator(values, *op, **kw)


def _values(shape, seed=1, nan=False):
    x = np.random.default_rng(seed).random(shape)
    if nan:
        x[..., ::5] = np.nan
        x[..., 7] = np.nan
    return x


@pytest.fixture(params=["random", "multiorder"])
def op(request):
    return _random_operator() if request.param == "random" else _multiorder()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("shape", [(), (6,), (2, 3)])
@pytest.mark.parametrize("nan", [False, True])
@pytest.mark.parametrize("renorm", [False, True])
def test_equals_gather_path(op, backend, shape, nan, renorm):
    x = _values(shape + (op.n_columns,), nan=nan)
    csr = filter_operator_csr(op, backend=backend)
    want = _reference(x, op, renormalize_missing=renorm)
    got = csr.apply(x, renormalize_missing=renorm)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14, equal_nan=True)
    again = apply_filter_operator(x, csr, renormalize_missing=renorm)
    np.testing.assert_array_equal(again, got)


@pytest.mark.parametrize("renorm", [False, True])
def test_torch_input_and_autograd(op, renorm):
    x = torch.from_numpy(_values((4, op.n_columns), nan=renorm)).requires_grad_()
    csr = filter_operator_csr(op)
    out = csr.apply(x, renormalize_missing=renorm)
    assert isinstance(out, torch.Tensor)
    want = _reference(x.detach().numpy(), op, renormalize_missing=renorm)
    np.testing.assert_allclose(out.detach().numpy(), want, rtol=1e-12, equal_nan=True)
    if not renorm:
        out.sum().backward()
        ones = np.ones(op.weights.size and len(op.row_offsets) - 1)
        grad = _reference(ones, transpose_filter_operator(op))
        np.testing.assert_allclose(x.grad[0].numpy(), grad, rtol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("renorm", [False, True])
def test_transpose(op, backend, renorm):
    n_rows = len(op.row_offsets) - 1
    x = _values((3, n_rows), nan=True)
    csr = filter_operator_csr(op, backend=backend, transpose=True)
    assert csr.shape == (op.n_columns, n_rows)
    want = _reference(x, transpose_filter_operator(op), renormalize_missing=renorm)
    got = csr.apply(x, renormalize_missing=renorm)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14, equal_nan=True)


def test_n_columns_check(op):
    csr = filter_operator_csr(op)
    with pytest.raises(ValueError, match="final axis"):
        csr.apply(np.zeros(op.n_columns + 1))
    with pytest.raises(ValueError, match="final axis"):
        apply_filter_operator(np.zeros(op.n_columns - 1), csr)
    with pytest.raises(TypeError):
        csr.apply(np.zeros(op.n_columns), renormalize_missing=1)
    with pytest.raises(TypeError):
        apply_filter_operator(np.zeros(op.n_columns), csr, op.column_indices)


def test_empty_rows_are_zero_and_all_nan_rows_nan():
    op = _random_operator()
    x = np.full(op.n_columns, np.nan)
    for backend in BACKENDS:
        out = filter_operator_csr(op, backend=backend).apply(x, renormalize_missing=True)
        empty = np.diff(op.row_offsets) == 0
        assert (out[empty] == 0).all() and np.isnan(out[~empty]).all()


def test_float32_option():
    op = _random_operator()
    x = _values((5, op.n_columns))
    out = filter_operator_csr(op, dtype="float32").apply(x)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, _reference(x, op), rtol=1e-4)
    with pytest.raises(ValueError):
        filter_operator_csr(op, dtype="int32")


_THREADS_SCRIPT = """
import torch  # first: some OpenMP builds crash when NumPy is imported before
import numpy as np
from healpix_analyse import FilterOperator, filter_operator_csr

rng = np.random.default_rng(3)
n = 3000
counts = rng.integers(0, 12, n)
offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
cols = rng.integers(0, n, offsets[-1]).astype(np.int64)
op = FilterOperator(offsets, cols, rng.random(offsets[-1]), n)
x = rng.random((4, n))
x[:, ::7] = np.nan
res = []
for k in (1, 4):
    torch.set_num_threads(k)
    res.append(filter_operator_csr(op).apply(x, renormalize_missing=True))
np.testing.assert_array_equal(res[0], res[1])
print("identical")
"""


def test_thread_count_independence(tmp_path):
    # in a fresh interpreter: torch.set_num_threads and the OpenMP runtime
    script = tmp_path / "threads.py"
    script.write_text(_THREADS_SCRIPT)
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    if done.returncode < 0:  # killed by a signal: the OpenMP runtime of the env
        pytest.skip(f"OpenMP runtime crashed with several threads ({done.returncode})")
    assert done.returncode == 0, done.stderr[-2000:]
    assert "identical" in done.stdout


def test_automatic_path_for_large_operators(monkeypatch):
    op = _random_operator(n_rows=400, n_cols=300, seed=5)
    x = _values((3, 300), nan=True)
    want = _reference(x, op, renormalize_missing=True)
    monkeypatch.setattr(rf, "_AUTO_CSR_MIN_NNZ", 1)
    calls = []
    orig = rf.FilterOperatorCSR.apply
    monkeypatch.setattr(
        rf.FilterOperatorCSR, "apply", lambda s, *a, **k: calls.append(1) or orig(s, *a, **k)
    )
    got = apply_filter_operator(x, *op, renormalize_missing=True)
    assert calls
    np.testing.assert_allclose(got, want, rtol=1e-12, equal_nan=True)


def test_inconsistent_operator_is_refused():
    op = _random_operator()
    with pytest.raises(ValueError):
        filter_operator_csr((op.row_offsets, op.column_indices + 1000, op.weights, 50))
    with pytest.raises(ValueError):
        filter_operator_csr(op, backend="cupy")
