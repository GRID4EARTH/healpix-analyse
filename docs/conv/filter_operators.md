# Filter operators and the land barrier

Build the weights of a metric filter once and apply them many times, keep the
total of a field (`normalization="source"`), or stop the kernel at a coast
(`blocked_cells`). The filters themselves are described in
{doc}`/conv/radial_filter`.

```{include} ../_generated/glance/filter_operators.md
```

## Reusable weights

The weights of a filter can be built once and applied many times, for example
to every time step of a model, or chunk by chunk:

```python
from healpix_analyse import apply_filter_operator, gaussian_filter_operator

op = gaussian_filter_operator(
    cell_ids,
    refinement_level=10,
    sigma_m=6000.0,
    normalization="full_disc",
)
row_offsets, column_indices, weights, n_columns = op  # three arrays and N

out = apply_filter_operator(values, *op)  # values: (time, N) or (N,)
```

`radial_filter_operator` does the same for a kernel. The result is a
`FilterOperator`, a named tuple of three arrays in compressed-row form and the
number of columns `n_columns` (`len(cell_ids)`):

```text
out[..., i] = sum_k weights[k] * values[..., column_indices[k]]
              for k in row_offsets[i]:row_offsets[i + 1]
```

Row `i` is the output cell `domain[i]` and the column indices point into
`cell_ids`. The weights already contain the normalisation (an operator is always
normalised: there is no `normalize=False`), and
`apply_filter_operator` gives the same values as the filter with the same
options (NumPy and Torch input; leading dimensions are kept). No SciPy or
`sparse` import is needed. A caller that has one of them can wrap the arrays:

```python
import scipy.sparse as sp

matrix = sp.csr_matrix(
    (op.weights, op.column_indices, op.row_offsets),
    shape=(len(op.row_offsets) - 1, op.n_columns),  # (len(domain), len(cell_ids))
)
out = matrix @ values
```

`apply_filter_operator(values, *op)` checks that the final axis of `values` has
length `n_columns`; with the three-array call the length is not checked.

`normalization="full_disc"` and `width_rule="matched"` rebuild their weights at
every `gaussian_filter` / `radial_filter` call (only the geometry is cached), so
in a loop over time steps build the operator once.

`apply_filter_operator` leaves `NaN` values out of the sum, so a `NaN` counts as
zero, which is the rule of `"full_disc"`; the equality with the filter for an
operator built with `"present"` holds for data without `NaN`. With `renormalize_missing=True` the weights of the remaining cells are
divided by their sum, which is what the filters do with
`normalization="present"`.

`transpose_filter_operator(op)` returns the `FilterOperator` of the transposed
matrix, so that `apply_filter_operator(v, *transpose_filter_operator(op))` is
`A.T @ v` (the backward pass of a smoother, or the spread of a signal back to
the cells it came from). It is NumPy only, keeps the weights as they are and
sorts the column indices of each row; it works for every operator of this page
and of `multiorder_filter_operator`.

### Applying one operator many times: `filter_operator_csr`

`apply_filter_operator(values, *op)` gathers every non-zero in NumPy at each
call, on one thread. When the same operator is applied at every step of a
forward and backward pass, build its sparse matrix once and apply that, as the
CSR path of `HealPixConv` does:

```python
from healpix_analyse import apply_filter_operator, filter_operator_csr

fwd = filter_operator_csr(op)                    # built once (torch CSR)
bwd = filter_operator_csr(op, transpose=True)    # A.T, its own CSR
for step in range(n_steps):
    state = fwd.apply(state)                     # forward step, same as apply_filter_operator(state, fwd)
# ... and in the backward pass:
#     back = bwd.apply(back)                     # applies A.T
```

`backend="scipy"` uses a SciPy CSR (one thread, no autograd; needs SciPy);
`dtype="float32"` stores the matrix once in float32 (the weights take half the
memory; the 32-bit indices stay; no second matrix is cached). The semantics are those of
`apply_filter_operator`: NaN left out of the sum, `renormalize_missing=True`
divides by the weights of the present cells (a second product on the validity
mask), empty rows are zero, `(..., N)` input keeps its leading dimensions, the
`n_columns` length is checked. float64 results agree with the gather to
rounding (about 1e-15 relative). A torch input stays a torch output and keeps
autograd with respect to `values`. `transpose=True` builds the CSR of
`transpose_filter_operator(op)`: a second matrix, so forward and backward
matrices add up in memory (the transposed CSR is not a view of the first:
`torch.sparse.mm` on a CSC view was measured at 4.5 s per product).

Dtype rules, which differ from the tuple path. The matrix is stored in the
weights' dtype (float32 or float64; any other weight type, and summed duplicate
columns, in float64) or, with `dtype=`, once in the requested dtype (duplicates
are summed in float64 first, then cast; a sum beyond the float32 range becomes
inf only when float32 was requested). The result follows the values: float32 /
complex64 stay single (also NumPy float32), everything else gives float64, so
float16 and bfloat16 inputs give float64 and int64 gives float64 (the tuple path
gives float32 for int64). With `dtype=None`, applying float32 values to a
float64 matrix caches a float32 copy at the first call; `csr.nbytes` counts the
canonical matrix plus all such copies. Measured on 8e6 non-zeros (1,000 rows,
int32 indices): float64 91.6 MiB, 152.6 MiB after a float32 apply (cached copy),
`dtype="float32"` 61.0 MiB before and after. Extrapolated linearly to 59.35 M
non-zeros: 679 MiB, 1,132 MiB, 453 MiB. A float32 `requires_grad` torch input
needs the torch backend (the SciPy backend raises).

`apply_filter_operator(values, *op, ...)` (the tuple form) never switches to
this path: it always uses the gather, whatever the size, with its dtype, NaN
and validation rules unchanged. The CSR path is used only when you build
`filter_operator_csr(op)` yourself, and the build is not free (0.04 s on the
operator below), so **build once and reuse**: for an HMM build
`filter_operator_csr(op)` and `filter_operator_csr(op, transpose=True)` outside
the time loop. At 2 x 10^5 non-zeros (4 threads) one product took 1.17 ms with
the gather, 0.19 ms when the matrix is built at each call and 0.09 ms with a
matrix built beforehand.

On build the operator is checked like the gather path (row offsets start at 0,
do not decrease and end at the number of entries; columns in range; weights
finite, a NaN weight is refused; scalar weights accepted), the columns of each
row are sorted and duplicate columns are summed (so the matrix is canonical
whatever the input order). The result keeps the float precision of `values`
(float32 stays float32, other types give float64) unless `dtype` is given;
the object keeps a private copy of the weights taken at build time, so
changing the caller's array afterwards changes nothing (in any dtype). The
explicit CSR path keeps a NumPy float32 input as float32, while the tuple path
`apply_filter_operator(values, *operator)` returns float64 for it: the dtype
rule differs by design. `transpose=True` validates the operator as given (and
expands scalar weights) before transposing;
complex input is multiplied by real and imaginary parts; an empty batch or an
operator without columns gives zeros of the right shape. The product is
`torch.mv` on a CSR tensor, one call per leading index (`torch.sparse.mm` on
the same matrix was measured at 0.4 s per call whatever the number of
threads). Each output row is computed by one thread, so the values do not
depend on `torch.set_num_threads`. For a torch input on a CUDA device the
matrix is copied to that device at the first call; this was never run on CUDA
(untested), and the sorted, duplicate-free columns are what cuSPARSE expects.

Environment caveat: if a Python environment holds two OpenMP runtimes (for
example the one of PyTorch and the one of MKL or NumPy from another channel),
importing them in the wrong order can abort with "OMP: Error #15" when several
threads are used. This depends on how the environment was installed, not on
this code: the runtimes must match (one `libomp`/`libiomp`), or set
`KMP_DUPLICATE_LIB_OK=TRUE` for a test run.

Measured on 15,789 leaves with 59.3 million non-zeros (3,759 per row), float64,
Apple laptop, time per leading index:

| apply | T = 1 | T = 24 block |
|---|---|---|
| `apply_filter_operator` gather (before) | 335 ms | 605 ms |
| SciPy CSR `A @ x` (1 thread) | 69 ms | 16 ms |
| torch CSR, 1 thread | 69 ms | 68 ms |
| torch CSR, 4 threads | 23 ms | 24 ms |
| torch CSR, 8 threads | 9 ms | 15 ms |
| torch CSR float32, 8 threads | 11 ms | 15 ms |

SciPy's matrix-matrix product is cache-friendlier on a block of many time steps
(16 ms per step on one thread); `torch.mv` wins step by step on several threads,
which is the HMM loop. Build time: 0.04 s (torch float64), 0.06 s (float32),
0.05 s (SciPy); memory of the matrix 679 MiB (float64, 32-bit indices) or
453 MiB (`dtype="float32"`: the stored matrix is float32, nothing else cached),
against 906 MiB for the three NumPy arrays; build and one
apply together 49 ms against 308 ms for the gather. The check that the columns
are sorted and duplicate-free is a boolean of length nnz - 1; the int64 sort
work arrays are only allocated when the operator is not canonical. On a sorted
synthetic operator of 59.35 million non-zeros (15,789 rows, 3,759 per row,
int64 input, float64 weights, same harness, torch backend) the build took 0.22
to 0.27 s and the process peak RSS was 1,884 MiB, against 0.59 s and 2,333 MiB
with the previous validation (which allocated two int64 arrays of nnz length);
the build itself adds about 0.74 GiB, the private copy of the weights and of
the 32-bit indices. Building the transposed
operator takes 6.7 s, almost all of it in `transpose_filter_operator`. On
small random operators with 50 entries per row (one call, 8 threads) the gather
and the build-and-apply cost the same at 2 x 10^4 non-zeros (0.09 and 0.08 ms);
at 2 x 10^5 they take 1.0 and 0.23 ms, at 2 x 10^6 7.2 and 1.8 ms.

xarray and dask wrappers are left to the calling package.

## Land barrier

`gaussian_filter_operator` and `radial_filter_operator` take `blocked_cells`,
an array of HEALPix cell ids (land). Without it the kernel acts on the
straight-line distance, so a kernel that is wider than a strip of land puts
weight on the far side of it, and land cells only act as zero padding. With it:

- a blocked cell **receives nothing and gives nothing**: its row is empty (the
  output there is zero, also with `renormalize_missing=True`) and it appears
  in no row (its input value is ignored);
- a cell reaches another one only along a path of neighbouring non-blocked
  cells, and the kernel sees the length of the **shortest such path**, not the
  straight distance. A strait lets weight through at the water distance, an
  unbroken coast lets none through, and an island is gone around.

The blocked cells must be part of the domain (`cell_ids`, or `domain`), as land
cells are when a land mask is applied to a field. Cells that are not in the
domain are never crossed, but they do not start the search by themselves: a
coast made of absent cells does not stop weight that jumps over it. Ids in
`blocked_cells` that are not in the domain are ignored.

```python
op = gaussian_filter_operator(
    cell_ids,
    level,
    sigma_m=2 * cell,
    width_rule="matched",
    normalization="source",  # or "full_disc", see below
    blocked_cells=cell_ids[land_mask],
)
state = apply_filter_operator(state, *op)
```

### Distance through water

The graph has the cells of the domain as nodes and the eight immediate
neighbours as edges, with the geodesic distance between the centres as length.
Of the eight neighbours of a HEALPix cell, four share an edge and four only a
vertex. A vertex edge is removed when both cells that touch that vertex between
the two ends are blocked (or outside the domain), so that a diagonal chain of
land cells, which is what a coast along a line of constant latitude looks like
on this grid, does not leak. The same rule applies to the path with every cell
passable (`D0` below), so a hole in the domain, whether the two cells meet at
an edge or at a vertex, is no barrier as long as the detour around it stays inside the candidate
disc of 1.5 radii around the source: it lengthens `D` and `D0` alike and the
correction cancels it. A longer detour leaves the disc and the pair is dropped,
so a long hole then acts as a barrier. Only blocked cells are land.

The path on such a lattice is longer than the straight geodesic. Measured over
the whole sphere (levels 3 to 7, `benchmarks/land_barrier_lattice.json`, no
land): at most **1.10** within 30 degrees of the equator and up to **1.39** in
the polar caps and just below them (above about 30 degrees), where the cells
are more distorted; the mean is 1.04. A check at levels 8 to 10 found up to
1.42 near 41 to 45 degrees of latitude, and the ratio grows slowly with the
level, so the search factor is 1.5 (`tests/test_land_barrier.py` guards the
margin). The metrication error is therefore not
the 8 % of a square lattice. It is removed instead of being tolerated: the same
pair of cells is searched twice, with the blocked cells removed (`D`) and with
every cell passable (`D0`), and the kernel sees

    d = straight * D / D0

In open water `D = D0` and `d` is the straight distance. Near land `d` is the
detour, with the lattice's own distortion divided out. `D >= D0`, so `d` is never
shorter than the straight distance. Consequences:

- A row with no blocked cell within `1.5 * truncate * sigma_m` (1.5 bounds
  `D0 / straight`, with margin) takes a fast path, is built as without the
  barrier, and is equal to it (tested at 1e-12). With no blocked cell at all,
  or an empty `blocked_cells`, the result is identical to the operator without
  the option.
- The search is restricted to the cells within `1.5 * truncate * sigma_m` of the
  row (a path that must leave this disc is not found, see the hole note above) and runs, vectorised, for the rows that have a blocked cell inside that
  disc only. The cost therefore grows with the length of the coast, not with
  the size of the domain; build time and peak memory are given below. The
  geometry is built at the 1.5 times larger radius whenever `blocked_cells` is
  given.
- **The water distance is a lattice path distance, corrected in open water; it is
not a geodesic around the coast.** For example, the detour around the tip of a
wall depends on the orientation of the wall relative to the lattice (measured
7.9 to 11.3 cells for the same wall at different angles). Near land the distance is the lattice detour divided by the lattice's own
factor for the unblocked pair. It equals the straight distance only where land
does not change the shortest lattice path; where it does, the remaining error
is the difference of the metrication of the two paths, which is not bounded
here. The tests compare the operator with an unbounded Dijkstra on the same
graph (to 1e-10), not with true geodesics around a coast.

### What happens to the mass that would go to land or behind it

The option `normalization` decides. Two operators with the same `blocked_cells`
differ only in it:

| `normalization` | mass that cannot be reached | rows | columns | constant field |
|---|---|---|---|---|
| `"full_disc"` | **lost** (zero padding: rows are divided by the open-water disc, so a likelihood built on it penalises coasts) | sum to the reachable fraction of the open-water disc, below 1 near land | sum to at most about 1 | decays next to land |
| `"source"` | **kept** (reflecting coast): every source cell divides its outgoing weights by their sum over the cells it reaches | free | sum to exactly 1 (to rounding): the total is conserved, and never above 1 for a non-negative signal | not preserved (rises or falls next to land) |
| `"present"` | renormalised per output cell over the cells that reach it | sum to 1 | free | preserved on water |

`"source"` works without `blocked_cells` too, where it makes the
domain edge reflecting. In the interior it differs from `"present"` only
through the cell-to-cell variation (about 1e-4) of the kernel sum. With
`width_rule="matched"` the blend with the identity below about 0.6 cell is
applied per source cell, so that the columns still sum to 1. `gaussian_filter`
and `radial_filter` do not take `"source"` or `blocked_cells`: they are
operator options.

For `radial_filter_operator` the kernel is called once on the distances
through water, and once more on the straight distances of the whole disc when
`normalization="full_disc"` (to get the open-water normalisation).

### Measured

Synthetic coast on the 8125-cell level-10 domain of the small-sigma check
(`benchmarks/land_barrier_experiment.py`, results and figure next to it): a
strip of two cells across the whole domain with and without a four-cell strait,
and an island of radius four cells; delta 3 cells from the strip, `"matched"`.
Mass on the far side of the unbroken strip (operator without barrier, with land masked
after every step, against the barrier):

| sigma (cells) | after 1 step, no barrier | after 40 steps, no barrier | barrier |
|---|---|---|---|
| 0.7 | 0 | 0.0009 | 0 |
| 1 | 0 | 0.0062 | 0 |
| 2 | 0.0037 | 0.032 | 0 |
| 4 | 0.094 | 0.060 | 0 |

Total mass after 1 and 40 steps for sigma 2 cells (no barrier / `"full_disc"` /
`"source"`): 0.946 / 0.930 / 1.000 and 0.283 / 0.241 / 1.000; for sigma 4
cells: 0.891 / 0.757 / 1.000 and 0.178 / 0.085 / 1.000. Mass lost in one step by
a delta at 1, 3 and 6 cells from the strip (sigma 2 cells): no barrier 0.128, 0.054,
0.0005; `"full_disc"` 0.188, 0.070, 0.0005; `"source"` 0 (4e-16).

Time to build the operator (caches cleared, 8125 cells, strip of 192 land
cells, `"full_disc"`): sigma 1 cell 0.42 s (no barrier) against 0.56 s, peak memory
63 against 111 MiB; sigma 2 cells 1.4 s against 2.5 s, 194 against 366 MiB (the
memory is that of the geometry at 1.5 times the radius).

Real land mask of a fish-tracking demo domain (level 10,
39 388 cells of which 29.6 % are land, read from disk, no download; sigma 1 and
2 cells, `"matched"`, `"full_disc"`). Weight that the no barrier operator puts on
water cells the barrier does not connect, per source cell, one step, by
distance of the source to the nearest land cell:

| distance to land | sources | sigma 1: mean / max | sigma 2: mean / max |
|---|---|---|---|
| up to 1 cell | 2089 | 0.0025 / 0.28 | 0.0051 / 0.50 |
| 1 to 3 cells | 3441 | 0.0001 / 0.012 | 0.0008 / 0.082 |
| 3 to 6 cells | 4172 | 0 / 0 | 0 / 0.004 |

The maxima are sources next to a thin or narrow piece of coast (a spit, an
inlet), where up to half of the weight sits on cells that are close in a
straight line and far through water. Mean mass lost per step by sources up to
1 cell from land, no barrier / `"full_disc"` barrier: 0.287 / 0.292 (sigma 1) and
0.382 / 0.399 (sigma 2); the columns of `"source"` sum to 1 (largest deviation
0, to rounding). Build time: 1.8 s against 2.8 s (sigma 1) and 7.6 s against
15.7 s (sigma 2), 1.98 M and 7.62 M non-zeros for no barrier against 1.34 M and 4.97 M
with the barrier (blocked cells carry no weight). Sigma 4 cells was not run on
this domain (the cost grows with the square of sigma).

### Limits

- Sigma that is large compared with the domain or with the width of a channel:
  the disc then holds much of the domain, and the search and the geometry (at
  1.5 times the radius) are as large as the dense operator.
- Cost near long coasts: every row within `1.5 * truncate * sigma_m` of land is
  searched; a coast that runs through the whole domain makes this every row.
  Measured on the 8125-cell level-10 domain with a long coast (1596 land
  cells), `"source"` with `"matched"`, barrier against none: sigma 1 cell 0.61
  against 0.42 s and 585 against 438 MiB; sigma 2 cells 3.6 against 1.3 s and
  983 against 532 MiB; sigma 4 cells 25.7 against 5.2 s and 2730 against
  1352 MiB.
- The lattice metrication is divided out, but not for pairs whose shortest
  lattice path changes because of land (see above).
- Real coasts were tried on one demo domain only; GPU and dask were not tried.
