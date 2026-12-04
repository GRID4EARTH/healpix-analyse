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
    out = done.stdout + done.stderr
    if done.returncode != 0 and ("OMP: Error #15" in out or "libomp" in out and "already" in out):
        pytest.skip("two OpenMP runtimes in this environment (see the docs)")
    assert done.returncode == 0, done.stderr[-2000:]
    assert "identical" in done.stdout


def test_tuple_call_never_switches_to_csr(monkeypatch):
    # 200,000 entries and more: the gather path is still the one used
    n = 2000
    counts = np.full(n, 100)
    offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    rng = np.random.default_rng(0)
    op = FilterOperator(offsets, rng.integers(0, n, offsets[-1]), rng.random(offsets[-1]), n)

    def boom(*a, **k):
        raise AssertionError("CSR used by the tuple call")

    monkeypatch.setattr(rf.FilterOperatorCSR, "__init__", boom)
    x32 = torch.rand(3, n, dtype=torch.float32)
    assert apply_filter_operator(x32, *op).dtype == torch.float32
    assert apply_filter_operator(np.zeros(n, dtype=complex) + 1j, *op).dtype == complex


@pytest.mark.parametrize("backend", BACKENDS)
def test_dtype_complex_and_empty_inputs(backend):
    op = _random_operator()
    csr = filter_operator_csr(op, backend=backend)
    n = op.n_columns
    x32 = _values((2, n)).astype(np.float32)
    assert csr.apply(x32).dtype == np.float32
    if backend == "torch":
        assert csr.apply(torch.from_numpy(x32)).dtype == torch.float32
        assert csr.apply(torch.zeros(0, n)).shape == (0, len(op.row_offsets) - 1)
    assert csr.apply(np.zeros((0, n))).shape == (0, len(op.row_offsets) - 1)
    z = _values((3, n)) + 1j * _values((3, n), seed=2)
    want = _reference(z.real, op) + 1j * _reference(z.imag, op)
    for arg in (z, torch.from_numpy(z)):
        got = csr.apply(arg)
        assert np.iscomplexobj(np.asarray(got))
        np.testing.assert_allclose(np.asarray(got), want, rtol=1e-12)
    # no entry at all, and no column
    empty = FilterOperator(np.zeros(4, dtype=np.int64), np.zeros(0, np.int64), np.zeros(0), 0)
    assert filter_operator_csr(empty, backend=backend).apply(np.zeros((2, 0))).shape == (2, 3)


def test_scalar_and_nan_weights():
    op = _random_operator()
    scalar = (op.row_offsets, op.column_indices, np.float64(0.5), op.n_columns)
    x = _values(op.n_columns)
    np.testing.assert_allclose(
        filter_operator_csr(scalar).apply(x),
        _reference(x, op._replace(weights=0.5 + 0 * op.weights)),
    )
    bad = op.weights.copy()
    bad[4] = np.nan
    with pytest.raises(ValueError, match="finite"):
        apply_filter_operator(x, op.row_offsets, op.column_indices, bad, op.n_columns)
    with pytest.raises(ValueError, match="finite"):
        filter_operator_csr(op._replace(weights=bad))


@pytest.mark.parametrize("backend", BACKENDS)
def test_cancelling_weights_gradient(backend):
    # one row whose valid weights cancel (1, -1), one ordinary row
    op = FilterOperator(
        np.array([0, 2, 4]), np.array([0, 1, 0, 1]), np.array([1.0, -1.0, 0.5, 0.5]), 2
    )
    x = torch.tensor([2.0, 2.0], dtype=torch.float64, requires_grad=True)
    out = filter_operator_csr(op).apply(x, renormalize_missing=True)
    assert torch.isnan(out[0]) and out[1] == 2
    torch.nansum(out).backward()
    np.testing.assert_allclose(x.grad.numpy(), [0.5, 0.5])
    y = x.detach().clone().requires_grad_()
    torch.nansum(apply_filter_operator(y, *op, renormalize_missing=True)).backward()
    np.testing.assert_allclose(x.grad.numpy(), y.grad.numpy())


@pytest.mark.parametrize("backend", BACKENDS)
def test_unsorted_and_duplicate_columns(backend):
    # row 0: columns 3, 1, 3, 0 (duplicate 3); row 1 empty; row 2: 2, 2
    offsets = np.array([0, 4, 4, 6])
    cols = np.array([3, 1, 3, 0, 2, 2])
    w = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.25])
    op = FilterOperator(offsets, cols, w, 4)
    x = _values((3, 4))
    x[:, 1] = np.nan
    csr = filter_operator_csr(op, backend=backend)
    assert csr.nnz == 4
    for renorm in (False, True):
        np.testing.assert_allclose(
            csr.apply(x, renormalize_missing=renorm),
            _reference(x, op, renormalize_missing=renorm),
            rtol=1e-12,
            equal_nan=True,
        )


def test_bad_row_offsets_are_refused():
    cols, w = np.array([0, 1, 2]), np.ones(3)
    for offsets in ([1, 2, 3], [0, 2, 1, 3], [0, 1, 2], [0, 4]):
        with pytest.raises(ValueError):
            filter_operator_csr((np.array(offsets), cols, w, 3))


def test_inconsistent_operator_is_refused():
    op = _random_operator()
    with pytest.raises(ValueError):
        filter_operator_csr((op.row_offsets, op.column_indices + 1000, op.weights, 50))
    with pytest.raises(ValueError):
        filter_operator_csr(op, backend="cupy")


@pytest.mark.parametrize("backend", BACKENDS)
def test_transpose_validates_the_original_operator(backend):
    # row_offsets [-1, 1, 2] is refused as given, also with transpose=True
    cols, w = np.array([0, 1]), np.ones(2)
    with pytest.raises(ValueError):
        filter_operator_csr((np.array([-1, 1, 2]), cols, w, 2), backend=backend)
    with pytest.raises(ValueError):
        filter_operator_csr((np.array([-1, 1, 2]), cols, w, 2), backend=backend, transpose=True)


@pytest.mark.parametrize("backend", BACKENDS)
def test_transpose_with_scalar_weights(backend):
    op = _random_operator()
    scalar = (op.row_offsets, op.column_indices, np.float64(0.5), op.n_columns)
    x = _values(len(op.row_offsets) - 1)
    expected = _reference(x, transpose_filter_operator(op._replace(weights=0.5 + 0 * op.weights)))
    got = filter_operator_csr(scalar, backend=backend, transpose=True).apply(x)
    np.testing.assert_allclose(got, expected)


@pytest.mark.parametrize("backend", BACKENDS)
def test_csr_owns_its_weights(backend):
    offsets, cols = np.array([0, 1]), np.array([0])
    w = np.array([1.0])
    csr = filter_operator_csr((offsets, cols, w, 1), backend=backend)
    x32, x64 = np.ones(1, np.float32), np.ones(1)
    assert csr.apply(x32)[0] == 1
    w[0] = 9.0
    assert csr.apply(x32)[0] == 1
    assert csr.apply(x64)[0] == 1


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("udtype", [np.uint32, np.int64])
def test_row_offsets_decrease_is_refused_for_any_integer_dtype(backend, transpose, udtype):
    cols, w = np.array([0]), np.ones(1)
    # [0, 2, 1] decreases at the end; for unsigned ints np.diff would wrap.
    with pytest.raises(ValueError):
        filter_operator_csr(
            (np.array([0, 2, 1], dtype=udtype), cols, w, 1), backend=backend, transpose=transpose
        )
    ok = filter_operator_csr(
        (np.array([0, 1, 1], dtype=udtype), cols, w, 1), backend=backend, transpose=transpose
    )
    assert ok.nnz == 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_duplicate_columns_are_summed_in_a_wide_dtype(backend):
    x = np.ones((1, 1))
    cols, offsets = np.array([0, 0]), np.array([0, 2])
    # float32 duplicates whose sum exceeds float32 max
    w = np.full(2, 3e38, dtype=np.float32)
    op = FilterOperator(offsets, cols, w, 1)
    want = apply_filter_operator(x, *op)
    got = filter_operator_csr((offsets, cols, w, 1), backend=backend, dtype=np.float64).apply(x)
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, want, rtol=1e-6)
    # default dtype with a float64 input: the sum is kept wide, not inf
    x1 = np.ones(1)
    got = filter_operator_csr((offsets, cols, w, 1), backend=backend).apply(x1)
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, apply_filter_operator(x1, *op), rtol=1e-6)
    # int64 maximum duplicates must not wrap
    wi = np.full(2, np.iinfo(np.int64).max, dtype=np.int64)
    want = apply_filter_operator(x, offsets, cols, wi, 1)
    got = filter_operator_csr((offsets, cols, wi, 1), backend=backend).apply(x)
    assert got[0, 0] > 0
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_torch_empty_batch_keeps_the_graph(op):
    csr = filter_operator_csr(op, backend="torch")
    n_rows = len(op.row_offsets) - 1
    x = torch.zeros(0, op.n_columns, dtype=torch.float64, requires_grad=True)
    out = csr.apply(x)
    assert tuple(out.shape) == (0, n_rows)
    out.sum().backward()
    assert x.grad is not None and tuple(x.grad.shape) == (0, op.n_columns)


def test_inference_mode_apply_does_not_break_later_autograd():
    cols, offsets = np.array([0, 1]), np.array([0, 1, 2])
    csr = filter_operator_csr((offsets, cols, np.array([2.0, 3.0]), 2), backend="torch")
    with torch.inference_mode():
        csr.apply(torch.ones(2, dtype=torch.float32))
    x = torch.ones(2, dtype=torch.float32, requires_grad=True)
    csr.apply(x).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [2.0, 3.0])


def test_float32_request_stores_one_float32_matrix():
    n, per = 200, 50
    rng = np.random.default_rng(1)
    offsets = np.arange(0, n * per + 1, per, dtype=np.int64)
    cols = np.stack([np.sort(rng.choice(1000, per, replace=False)) for _ in range(n)]).ravel()
    w = rng.random(n * per)
    for backend in BACKENDS:
        c64 = filter_operator_csr((offsets, cols, w, 1000), backend=backend)
        c32 = filter_operator_csr((offsets, cols, w, 1000), backend=backend, dtype="float32")
        assert c32.dtype == np.float32 and c64.dtype == np.float64
        before = c32.nbytes
        c32.apply(rng.random(1000))
        c32.apply(rng.random(1000).astype(np.float32))
        assert c32.nbytes == before  # no second matrix
        assert before < 0.75 * c64.nbytes
        c64.apply(rng.random(1000).astype(np.float32))
        assert (
            c64.nbytes > filter_operator_csr((offsets, cols, w, 1000), backend=backend).nbytes
        )  # nbytes counts the cached copy


def test_csr_built_in_inference_mode_still_supports_autograd():
    cols, offsets = np.array([0, 1]), np.array([0, 1, 2])
    with torch.inference_mode():
        csr = filter_operator_csr((offsets, cols, np.array([2.0, 3.0]), 2), backend="torch")
    x = torch.ones(2, dtype=torch.float64, requires_grad=True)
    csr.apply(x).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [2.0, 3.0])


def test_scipy_backend_refuses_requires_grad_input():
    csr = filter_operator_csr(
        (np.array([0, 1]), np.array([0]), np.array([1.0]), 1), backend="scipy"
    )
    with pytest.raises(ValueError, match="autograd"):
        csr.apply(torch.ones(1, dtype=torch.float64, requires_grad=True))
    assert csr.apply(torch.ones(1, dtype=torch.float64)).shape == (1,)


def test_canonical_input_skips_the_sort(monkeypatch):
    op = _random_operator()
    # random operator has unsorted rows: make it canonical first
    canon = rf._canonical_csr_arrays(
        np.asarray(op.row_offsets),
        np.asarray(op.column_indices),
        np.asarray(op.weights),
        op.n_columns,
    )

    def boom(*a, **k):
        raise AssertionError("sort path used")

    monkeypatch.setattr(rf.np, "argsort", boom)
    filter_operator_csr((canon[0], canon[1], canon[2], op.n_columns))
    with pytest.raises(AssertionError, match="sort path"):
        filter_operator_csr(op)  # the unsorted input does sort


@pytest.mark.parametrize("backend", BACKENDS)
def test_to_filter_operator_is_the_canonical_tuple_as_read_only_views(backend):
    op = _multiorder()
    csr = filter_operator_csr(op, backend=backend)
    got = csr.to_filter_operator()
    assert isinstance(got, FilterOperator)
    np.testing.assert_array_equal(got.row_offsets, op.row_offsets)
    np.testing.assert_array_equal(got.column_indices, op.column_indices)
    np.testing.assert_array_equal(got.weights, op.weights)
    assert got.n_columns == op.n_columns and isinstance(got.n_columns, int)
    assert got.row_offsets.dtype.kind == "i" and got.column_indices.dtype.kind == "i"
    for array in got[:3]:
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array[...] = 0
        with pytest.raises(ValueError):  # the flag cannot be switched back on
            array.flags.writeable = True
    # views of the matrix itself, not copies
    if backend == "scipy":
        held = (csr._matrix.indptr, csr._matrix.indices, csr._matrix.data)
    else:
        m = csr._matrix
        held = (m.crow_indices().numpy(), m.col_indices().numpy(), m.values().numpy())
    for array, original in zip(got[:3], held):
        assert np.shares_memory(array, original)
    # the buffers outlive the object
    del csr
    np.testing.assert_array_equal(got.weights, op.weights)
    csr = filter_operator_csr(op, backend=backend)
    values = np.random.default_rng(0).random(op.n_columns)
    np.testing.assert_allclose(csr.apply(values), apply_filter_operator(values, *op), rtol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_to_filter_operator_sorts_duplicates_and_follows_transpose(backend):
    op = _random_operator()  # unsorted columns, possible duplicates
    csr = filter_operator_csr(op, backend=backend, transpose=True)
    got = csr.to_filter_operator()
    dense = np.zeros((len(op.row_offsets) - 1, op.n_columns))
    for i in range(dense.shape[0]):
        for k in range(op.row_offsets[i], op.row_offsets[i + 1]):
            dense[i, op.column_indices[k]] += op.weights[k]
    back = np.zeros((got.n_columns, len(got.row_offsets) - 1))
    for i in range(len(got.row_offsets) - 1):
        cols = got.column_indices[got.row_offsets[i] : got.row_offsets[i + 1]]
        assert (np.diff(cols) > 0).all()
        back[cols, i] = got.weights[got.row_offsets[i] : got.row_offsets[i + 1]]
    np.testing.assert_allclose(back, dense)
    assert csr.shape == (op.n_columns, dense.shape[0])
