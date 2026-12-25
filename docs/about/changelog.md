# Changelog

## Unreleased

## 2026.12.3 (2026-12-21)

### Added
- `HealPixDivCurl.sparse_matrix(input="uv")` returns the divergence and curl
  operators as sparse matrices `(D, C)` (`"uv"`: `[N, 2N]`; `"cartesian"`:
  `[N, 3N]`), equal to `forward` with `gauge_reduce="mean"`.
- `HealPixGradient.sparse_matrix()` returns the gradient as `(G_east, G_north)`.
- Spin-1 transforms on ring grids: `RingSHT.map2alm_spin(u, v, n_iter=0)` and
  `RingSHT.alm2map_spin(almE, almB)` (east/north components, the E and B
  coefficients of `HEALPixSHT` with `Q = −v`, `U = u`), and the functions
  `map2alm_spin_latlon`, `alm2map_spin_latlon`. Built from the scalar Legendre
  recurrence: no `spherical` tables, so they work at level 8 and `lmax = 639`.
  Rings at a pole are accepted (value at longitude φ: the limit along that
  meridian).
- Wind from vorticity and divergence coefficients: `curl_div_to_eb` and
  `RingSHT.curl_div_to_uv` (keyword-only, explicit radius).
- `alm_from_ecmwf`: ECMWF spectral coefficients to this package's `a_lm`, with
  the assumed factor and sign as explicit keywords.
- Iterated analysis: `n_iter` in `RingSHT.map2alm`, `map2alm_latlon`,
  `anafast_latlon` and `HEALPixSHT.map2alm`, the scheme of
  `healpy.map2alm(iter=n)`, for grids without an exact quadrature (reduced
  Gaussian grids, HEALPix). Default 0, unchanged results.
- `RingSHT.reduced_gaussian(pl, lmax)`: plan of a reduced Gaussian grid from its
  ring lengths.
- `RingSHT`: a reusable spherical harmonic transform on a grid of iso-latitude
  rings (reduced or full Gaussian grid, regular lat/lon grid, HEALPix cell
  centres). It keeps the geometry of the grid, transforms the uniform rings of
  equal length together with one FFT, in analysis and in synthesis, splits
  large batches (`batch_size`) and can keep the Legendre tables
  (`cache_tables=True`). `RingSHT.from_latlon` takes the points in any order;
  `RingSHT.healpix(level, ellipsoid="WGS84")` places the rings at the geodetic
  latitude of the cell centres, so a field analysed on a Gaussian grid is
  synthesised exactly on a WGS84 HEALPix grid.

### Changed
- `HEALPixSHT` documents what `ellipsoid="WGS84"` does: rings at the geodetic
  latitude, analysis weight still `4π/N`.
- `map2alm_latlon` and `alm2map_latlon` run on `RingSHT`. Results are equal to
  rounding (1e-14 relative on a reduced grid with irregular rings). The
  synthesis no longer uses a direct Fourier sum on uniform rings. At level 8
  and `lmax = 639` (786,432 cells, float64, CPU with 14 threads) it takes
  9.3 s for one field and 11.2 s for four, most of it the Legendre recurrence
  shared by the batch, and 0.46 s for four fields with a `RingSHT` that keeps
  its tables. The direct sum, timed in NumPy on one 1024-cell ring (0.044 s
  per ring and field), comes to about 35 s per field.
- `map2alm_latlon` with a `weights` array applies the weight of each point.
  It used the weight of the first point of each uniform ring for the whole
  ring, which gave the same result only when the weights were constant along
  a ring.

## 2026.12.2 (2026-12-14)

### Fixed
- `.zenodo.json`: the `grants` entry named an award that Zenodo does not have,
  and no release has been archived on Zenodo since this file was added
  (2026.11.0 to 2026.12.1 have no Zenodo record). The funding is now given in
  `notes`, and the licence uses Zenodo's identifier `apache-2.0`.

## 2026.12.1 (2026-12-11)

### Added
- `FilterOperatorCSR.to_filter_operator()`: the canonical forward matrix as the
  fields of a `FilterOperator` (row offsets, column indices, weights, number of
  columns), as read-only views of the arrays held by the object, without copy
  (so a caller that needs the arrays, for example a Viterbi decoder, no longer has
  to keep the operator tuple next to the matrix). Indices are `int32` or `int64`
  according to the backend; CPU only.
- `filter_operator_csr` and `FilterOperatorCSR`: a `FilterOperator` kept as a
  CSR matrix (torch CSR with `torch.mv`, threaded, or SciPy; `dtype="float32"`
  and `transpose=True` options), built once and applied with `.apply(values)` or
  `apply_filter_operator(values, csr)`; same NaN and `renormalize_missing`
  rules, float64 equal to the gather to rounding, results independent of the
  number of threads. On 15,789 leaves with 59 M entries one apply takes 9 ms
  (8 threads), 23 ms (4), 69 ms (1) instead of 335 ms; the matrix takes 679 MiB
  instead of 906 MiB and is built in 0.04 s. The tuple call
  `apply_filter_operator(values, *op)` is unchanged (always the gather): the
  CSR path is used only when you build `filter_operator_csr(op)` yourself;
  build once and reuse, for an HMM outside the time loop (2e5 entries, 4
  threads: 1.17 ms gather, 0.19 ms built at each call, 0.09 ms prebuilt). The
  operator is checked on build (offsets, columns, finite weights), columns are
  sorted and duplicates summed; float32 and complex input are kept. CUDA
  untested.
- Values onto leaves (`healpix_analyse.leaf_values`, the leaf-set building part):
  `aggregate_to_leaves` (count, mean, std, min, max, shares beyond thresholds and
  valid fraction per leaf of a field on HEALPix at one level), `raster_to_leaves`
  (the same for a lat/lon raster through `leaves_containing`; `fallback="nearest"`
  only for leaves with no pixel centre inside and within `max_distance_m` of a
  centre, one pixel diagonal by default so that leaves outside the raster get
  nothing, then `valid` applies, so land stays land), `field_to_leaves` (a single-level field read
  at each leaf: `rule="parent"` with optional per-index `fallback="nearest"`,
  or `rule="nearest"`; usable cells are decided per leading index; `values`,
  `distance_m` and `source_index` are `(..., n_leaves)`) and
  `source_ids_for_leaves` (the cells a lazy field must provide).
  `ellipsoid="WGS84"` by default, any case. Work is done in blocks of covered
  cells. Measured on 10^7 source cells and 20,000 leaves of levels 9, 10 and 13:
  `aggregate_to_leaves` 0.4 s with sorted source ids and 4.1 s with shuffled ids
  (the sort dominates); `field_to_leaves` on a (10, 3 x 10^6) float32 field:
  0.06 s sorted and 0.65 s shuffled for `"parent"`. Peak allocation of
  `field_to_leaves` on (200, 10^6) float32 (763 MiB), outputs included: 181 MiB
  (`"parent"`), 334 MiB (with `fallback`), 293 MiB (`"nearest"`); the cost of the
  nearest search grows with the number of distinct usable-cell patterns (about
  0.2 to 0.6 s each on 10^6 cells when every row differs a lot). These timings
  use SciPy's k-d tree; without SciPy the nearest search uses an exact NumPy
  index that is several hundred times slower on large sets (with a
  `UserWarning` above 10^5 points).
- Builders of mixed-level leaf sets, exported from the package, with nothing
  specific to a field of study: `optimal_leaves` (the quad-tree that minimises
  `sum(cost) + penalty * n_leaves`, by dynamic programming, with an exact
  pruning of cells whose cost is at most `3 * penalty` and an optional
  `can_split`), `refine_leaves` (split the leaves selected by a rule until none
  splits or `max_level`) and `force_cells` (keep the leaves that overlap given
  cells at a minimum level; also `force=` in the two builders). The results are
  2:1 balanced (`balance=False` to skip), sorted by ZUNIQ code, and given as
  NESTED or `zuniq` like the input. `validate_leaves(..., balanced=False)`
  skips the 2:1 check (duplicates and overlap only).
- Leaf-set tools for mixed-level cells, exported from the package:
  `validate_leaves` (duplicates, overlap and 2:1 balance, with messages that
  name the first offending leaves), `balance_leaves` (split leaves until the
  set is 2:1 balanced, never merges, idempotent, `connectivity=`),
  `leaf_adjacency` (now public), `leaves_containing` (the leaf that holds each
  point, `-1` if none), `leaf_spacing` (metres to the nearest adjacent leaf
  centre) and `leaf_area` (square metres per leaf), all with
  `ellipsoid="WGS84"` as default where it applies.
- `zuniq=` in place of `levels, cell_ids` for `multiorder_filter_operator`,
  `multiorder_obstacle_distances`, `leaf_adjacency` and the tools above; the
  operator is identical and keeps the caller's order.
- `multiorder_obstacle_distances` and `multiorder_filter_operator_from_distances`:
  the search around the obstacles of `multiorder_filter_operator` is done once, up to
  a maximum distance, and the operator of every `sigma_m` with
  `truncate * sigma_m` within it is made from the result, with the same pairs
  and bit-identical weights as a direct build, also with
  `correction="lattice"` around holes (the stored paths and the distance to the
  nearest hole let the cut apply the search limits of the smaller radius).
  The result, `MultiorderDistances` (a frozen dataclass), is read-only, can be
  saved and loaded (`numpy.savez`, no pickle) and gives the distance around the obstacles
  from one leaf to the leaves within reach (`distances_from`).
  `multiorder_filter_operator` is now these two functions called in turn.
- `transpose_filter_operator`: the `FilterOperator` of the transposed matrix,
  for the backward pass of a smoother; works for every filter operator.
- `shortest_path="auto"` for the multi-order functions: SciPy when it can be
  imported, the built-in search otherwise. The default of
  `multiorder_filter_operator` stays `"builtin"`; that of
  `multiorder_obstacle_distances` is `"auto"`. SciPy was 4 to 5 times faster.
- Obstacles on leaves ("leaf-set building", module `healpix_analyse.obstacles`,
  own tests in `tests/test_obstacles.py`). An obstacle is a place that cannot
  be crossed (land for a marine animal, water for a land animal); the rest is
  open. `open_fraction_from_polygons` (share of each leaf in the open area,
  given as `open_polygons=` or as its complement `obstacle_polygons=`; midpoint
  rule on equal-area sub-cells on the ellipsoid; a leaf that the open area meets
  is never 0, an open strip narrower than a sub-cell gets a floor of half a
  sub-cell) and `open_fraction_from_cells` (from a fine HEALPix mask,
  `fine_is_open=` or `fine_is_obstacle=`) give `open_fraction`;
  `passages_from_polygons` gives `passages` (edge-adjacent leaves whose shared
  edge meets the open area that enters both leaves, so a river narrower than a
  leaf joins the leaves it crosses and a vertex touched on an obstacle joins
  nothing; antimeridian-safe); `renumber_passages` renumbers passages after
  keeping a subset of the leaves; `reachable_leaves` keeps the leaves reachable
  from a point (or the largest connected set); `interpolate_around_obstacles`
  spreads values known at a few leaves over the passage graph as the harmonic
  field (conductance width/length), which is linear in length on a chain,
  constant beyond the last gauge and smooth on wide open areas, junctions and
  islands (complex values as amplitude and unwrapped phase). Polygons are
  longitude/latitude shapely geometries within [-180, 180]. New optional extra
  `obstacles` (`shapely`); the polygon functions raise an ImportError that says
  so. SciPy is optional: connected components and the nearest-gauge search are
  NumPy; the harmonic solve uses `scipy.sparse.linalg.splu` when SciPy is
  installed, else a dense Cholesky (torch) up to 4000 free leaves and a
  preconditioned conjugate gradient above (exact to 1e-13, but up to several
  hundred times slower on long rivers, with a `UserWarning`).
- `HealPixGCN` and `HealPixGAT`: graph layers on the true HEALPix neighbour
  graph, new page "Graph layers".
  - The graph is each cell and its 8 NESTED neighbours (7 at the 8 special
    vertices) from `healpix_geo`, symmetrised, with no stencil and no
    interpolation. On a regional domain the neighbours outside are dropped and
    the degrees are those of the domain graph.
  - `HealPixGCN` is the Kipf graph convolution,
    `W (D^-1/2 (A + I) D^-1/2 X) + b`.
  - `HealPixGAT` is the Veličković graph attention: multi-head (by default
    the largest divisor of `out_channels` that is at most 4), LeakyReLU 0.2,
    softmax over the cell and its neighbours. With `oriented=True`, a learned
    Fourier series of the direction of each neighbour in the local east-north
    frame is added to the logits.
  - On CUDA (float32, float16, bfloat16, autocast), fused Triton kernels:
    the GCN gather; the GAT logits, softmax and weighted sum in one forward
    kernel, and one backward kernel with no atomics and no per-edge tensor.
  - On CPU, sparse CSR products: one `torch.sparse.mm` for the GCN; one
    product, plus one sampled product in the backward, for the GAT.
  - `benchmarks/benchmark_graph.py` compares them with the plain `[N, 9]`
    gather and edge-list versions; the tests check them against an
    edge-list reference in float64.

- `backend="cuda"` for `HealPixConv`, `HealPixConvTranspose`, `gauge_conv`
  and `gauge_conv_transpose`: the convolution algorithm of the hpx-unet
  trainer, on CUDA in float32 and float64.
  - One cuBLAS product `X W` for all the taps, then a gather kernel. The
    backward pass is one gather on a CSR form of the transposed stencil (no
    atomics, deterministic), then two products.
  - The kernels are compiled at run time by NVRTC and launched through the
    CUDA driver with `ctypes` (`healpix_analyse._cuda_rtc`): no C compiler and
    no Triton needed. `backend="auto"` keeps Triton when it can build and
    launch a test kernel. Otherwise it uses `"cuda"` on CUDA in float32 if the
    NVRTC kernels compile and load, and the PyTorch backend if not.
  - On an A100, a training step is 1.1–2.2× shorter than with Triton, for
    3–5× the peak memory. With a weight shared by the gauges
    (`[1, C_in, C_out, P]`, now accepted by `gauge_conv`), it is 1.3–4.4×
    shorter.
  - `benchmarks/benchmark_conv_cuda.py` compares it with Triton.
    `benchmarks/benchmark_hpx_kernels.py` compares the hpx-unet GCN, GAT and
    ELL kernels with the Triton kernels of `HealPixGCN`, `HealPixGAT`,
    `HealPixDown` and `HealPixUp`; those were not adopted.

### Changed
- `gaussian_filter_operator` on a large domain is built a block of rows at a
  time (about 4 million candidate pairs per block) when there are no blocked
  cells and the normalisation is `"present"` or `"full_disc"`: geometry,
  weights and normalisation of a row depend on the disc of that row only. The
  operator is the same, bit for bit; the memory needed is that of the operator
  plus one block instead of about 200 bytes per pair (9,312 cells at level 10,
  `sigma_m=60e3`, 28.7 M pairs: peak 2.3 GiB instead of 5.8 GiB, same time).
  `build_metric_neighbourhood_geometry` and `build_outside_domain_distances`
  work through the centres in blocks too (same result). `normalization="source"`
  and `blocked_cells` keep the single pass.
- `multiorder_filter_operator`: `wet_fraction` and `water_contacts` are renamed
  `open_fraction` and `passages`, as in the new obstacle functions (the module
  is for any place that cannot be crossed, not only land for water). The old
  names still work, with a `DeprecationWarning`.
- The duplicate, overlap and 2:1 error messages of the multi-order functions
  now name the first leaves at fault in input order (level, id, position).
- `multiorder_filter_operator`, `multiorder_obstacle_distances` and the
  leaf-set functions measure every geodesic on the `ellipsoid` they are given,
  with the parameters of `healpix_geo` (its `"sphere"` has radius 6 370 997 m).
  `multiorder_filter_operator(ellipsoid="sphere")` used WGS84 geodesics between
  the sphere's centres (up to about 0.5 % apart); it now agrees with
  `leaf_spacing(ellipsoid="sphere")`. The WGS84 default is unchanged.
  `leaves_containing`, `leaf_spacing`, `leaf_area`, the obstacle and leaf-value
  functions check `ellipsoid` alike (`TypeError` for a non-string, `ValueError`
  for an unknown name).
- `multiorder_filter_operator` is now built from
  `multiorder_obstacle_distances` and `multiorder_filter_operator_from_distances`;
  its results are unchanged.
- `HealPixConv` and `HealPixConvTranspose` on CPU in float32 and float64 (#131).
  - The PyTorch backend now runs every stencil tap as a sparse CSR matrix
    product (`torch.sparse.mm`), with the 4 bilinear neighbours and their
    weights in one matrix, instead of a loop of `index_select`, products by
    the weights and `index_add_`.
  - The stencil reads whichever side has fewer channels: the input when
    `3 * C_in < C_out`, the output channels otherwise, after the product by
    the weights.
  - The weight gradient keeps the tap loop for a batch of one, or when
    `B * min(C_in, C_out) < 16`, where the loop is faster.
  - A training step is 2–8× shorter on 8 cores. For example, 16→16 channels
    on a 65 536-cell regional domain go from 3.3 s to 0.56 s.
  - The results are the same to within rounding (1e-12 in float64) and do not
    depend on the number of threads.
  - The CSR matrices are built at the first CPU call and kept, at about twice
    the size of the stencil buffers.
  - `gauge_conv` and `gauge_conv_transpose` take a `csr=` callable;
    `build_csr_geometry` builds the matrices.

### Fixed
- Private leaf-contact path (`_open_pairs`, `_leaf_contacts_validated`), used by
  `benchmarks/multiorder_compare_shad.py` and the opt-in real-data tests: raw
  uint64 cell ids were turned into float64 (`4 * ids + np.arange(4)`, and the
  NUNIQ key at levels 25-28), which raised `TypeError: cell_ids must contain
  integers`. The ids are now cast to int64 on entry (ids from 2**63 are
  refused). The public API already cast them.

## 2026.12.0 (2026-12-02)

### Added
- `LargeConv(normalization="source")` (#65): every input cell is divided by
  the total weight it gives away (`A^T 1`, one cached adjoint pass), so the
  weights leaving each cell sum to one and the total of a field is conserved,
  e.g. for the transition of a probability map. With Down/Up stages the
  default operator gives away about 1.045 per cell. A constant field is then
  kept only approximately. The default `normalization="target"` is unchanged.
- Docstrings of the row-normalised filters (`mean_filter`,
  `directional_filter(normalize=True)`, `radial_filter`, `gaussian_filter`,
  `HealPixPyramidConv`, `HealPixUp(up_norm="col_l1")`) state that they keep
  constants but not the mean (#65), and point to the conservative variants.
- `healpix_analyse.nufft`: two-dimensional non-uniform FFT of scattered
  samples, using the optional `nufft` extra (`finufft`). NumPy sign convention,
  output `(Ny, Nx)` or `(K, Ny, Nx)`, configurable periods and Tukey windows
  for boxes and simple polygons (including concave polygons). Automatic periods
  use median spacing for rectangular grids and an area estimate otherwise;
  `period_vertices` computes the extent of cell vertices.
- `HealPixPatches(pixel_size=...)`: the step of the gauge grid in metres on
  the ground, independent of the level of the map (e.g. a Sentinel-2 map
  kept at level 20 and 10 m patches for a model trained on 10 m imagery).
  The grid is still built at the North Pole with a constant step and
  rotated to every centre; `centres="coarse"` becomes the coarsest level
  whose cells are not larger than the patch. The default (one cell of `L`)
  is unchanged.
- `GetDINOV3SAT` debugging and sampling options: `stride` (tangent images
  centred on a sub-grid of `parent_level`, with `stride_centres`),
  `pooling="centre"` (the tokens over the centre cell), and the public
  helpers `tangent_images`, `stride_centres`,
  `scale_input` and `input_range_of`.
- `GetDINOV3SAT(projection="gauge")`, the new default: the images are
  `HealPixPatches` patches centred on the cells of `parent_level` (the patch
  of a `HealPixConv` kernel, transposed to north up), and the tokens are
  folded back to the cells of `level - 4` with the adjoint of
  `HealPixPatches(level - 4, tile_px / 16)`, whose grid is exactly the token
  grid. One vector per cell of `level - 4`, with no half-cell shift (the
  `"nested"` mode with `over_sample >= 2` and the `stride < 1` labels are off
  by half a cell), no nearest-token duplicates and no holes. New arguments
  `ellipsoid`, `rotations` (average over the 4 quarter turns) and
  `centre_batch`; new result fields `image_embedding`, `image_cell_id`,
  `image_coverage`. Images and fold run on the device by batches of centres.
- `HealPixPatches`: `centres=<level>` (patches centred on the cells of any
  level between `L - p` and `L`), `centre_ids=` (a subset of centres, to
  build the geometry by batches), `ellipsoid=` (the patch square in metres on
  the ellipsoid; same cells, below 0.34 % change on WGS84) and
  `centre_lonlat()`.
- Docs: a "Basic tools for AI" section (`docs/ai/`, #109): the AI building
  blocks in one table (role, shapes, gradient, GPU kernel, deterministic
  backward), an API card per block with signatures read from the source
  code, a "which block for which architecture" table, a page on data
  (domains, NaN and masks, augmentation, batching), and runnable recipes
  (ResNet classifier, U-Net, ViT / MAE with `HealPixPatches` tokens, training
  loop with `HealPixAugment`, masks and bf16 autocast, Swin-like transformer with
  `HealPixWindowAttention`, neighbourhood-attention segmenter, GAN critic
  with a gradient penalty; the U-Net uses `HealPixConv(stride=2)` and
  `HealPixConvTranspose`, or `HealPixDown` / `HealPixUp`) run by
  `tests/test_ai_recipes.py`. The window and neighbourhood attention,
  `HealPixGradient`, `HealPixNeighbourReducer` and `HealPixDivCurl` have AI
  cards too.
  `docs/tools.yaml` gains an `ai:` field per block and an `ai:` section;
  `llms.txt` and `llms-full.txt` gain an "AI building blocks" section (API
  cards and the code of the recipes); new AI cases in the tool-choice
  evaluation set.
- `healpix_analyse.augment` (#109, section 8): batched data augmentation on
  the GPU. `HealPixAugment` applies a list of transforms to a whole batch
  with per-sample random parameters from a seeded `torch.Generator`:
  `RandomRotation` (any angle about the domain centre), `RandomSO3` (global
  rotation of a full-sphere field), `RandomShift` (translation on the
  sphere), `RandomZoom` (any scale, with `antialias="supersample"` or
  `"pyramid"` for zooms out), `RandomFlip`, `RandomGaugeRotation` (gauge axis
  of `HealPixConv` outputs), `AdditiveNoise`, `RandomMask` (MAE cell or
  NESTED-token masking) and `RandomCrop` (NESTED prefixes). Consecutive
  shift / rotation / zoom / flip transforms compose into one source map and
  one gather. On CUDA with the optional `triton` package, one fused kernel
  computes the bilinear weights from the per-sample parameters and gathers in
  the same pass (float32, float16, bfloat16; fp32 accumulation), and the
  backward pass recomputes them and scatters into an int64 fixed-point
  accumulator (deterministic, no map stored). Labels and masks follow with
  nearest neighbour; cells read outside the domain get NaN and
  `valid=False`, also across two gathers of one plan (a cell that reads a
  cell made invalid by an earlier gather is invalid). The geometry is float64
  by default (exact identity, kernel bit-identical to the torch reference);
  `geom_dtype=torch.float32` is opt-in and faster, but can pick a different
  bilinear neighbour near cell boundaries, with a weight that grows with the
  level; `neighbour_mismatch` measures it.
  `benchmarks/benchmark_augment.py` measures the throughput.
- `HealPixConv(stride=2)`, the strided gauge convolution of an encoder, and
  `HealPixConvTranspose`, its adjoint for a decoder (#109, 1c). The strided
  layer evaluates the stencil only at the centres of the parent cells (fine
  spacing, centred on the parent centre), so it computes N/4 outputs and
  replaces a convolution followed by `HealPixDown`; its output lies on
  `cell_ids_out` (sorted parents, as for `HealPixDown`). With the same
  arguments and weights, `HealPixConvTranspose` is its exact adjoint, from
  the parent cells back to the fine ones. Both reuse the geometry, the disk
  cache and the Triton kernels of `HealPixConv`, deterministic by default.
- `HealPixConv` on the Triton backend: a double backward
  (`create_graph=True`, gradient penalties) now runs on the Triton kernels
  instead of the PyTorch backward (#109, 9). The convolution, its adjoint and
  its weight gradient are three autograd Functions whose backward calls the
  others. They also define `jvp` and `vmap`, so `torch.func.vmap`,
  `jacrev`, `jacfwd` and `jvp` work again on the layer, as before #90.
- `HealPixConv` with the PyTorch backend on CUDA (no Triton):
  `deterministic=True` (the default) computes the input gradient by a gather
  on the transposed stencil map instead of `index_add_`, so it gives the same
  bits at every run without `torch.use_deterministic_algorithms` (#109, 9).
- `benchmarks/benchmark_healpix_conv.py encoder`: an encoder block,
  `HealPixConv` + `HealPixDown` against `HealPixConv(stride=2)`, and the
  transposed convolution; `conv` variants `torch_det` and `penalty`
  (gradient-penalty step).
- `HealPixPatches` (#109, section 2): square patches of `N = 2**p` pixels,
  the tokens of ViT, MAE and JEPA models, centred on the cells of level
  `L - p` or on every cell. `mode="gauge"` (default) samples an `N x N` grid
  oriented by the gauge, like a `HealPixConv` kernel; `mode="nested"` takes
  the NESTED descendants (a view plus one gather on complete domains). With
  the adjoint `fold` (normalised by the weights, the overlap count or not at
  all), masked token sampling (`index=`, one draw per sample), and fused
  Triton kernels on CUDA whose backward is a gather on the transposed map
  (deterministic). Experimental. The Triton fold (and the backward of an
  extraction) keeps four entries of each cell in flight, and with `index`
  and patches of at least 64 pixels it visits only the cells that the
  selected patches read: 1.4× faster at level 10 with `N = 16` (full fold,
  and the masked fold with 25 % of the tokens kept), with the same result
  bit for bit.
- `HealPixDown` / `HealPixUp(backend="auto" | "triton" | "torch" | "csr")`
  (#109, section 1). `"mean"` and `"maxpool"` Down on contiguous NESTED data
  (the full sphere, or sorted `cell_ids` whose parents are complete, detected
  at construction) reduce a `[B, N/4, 4]` view of the input, with no index
  array; an Up paired with such a `"mean"` Down is an `expand` of the
  coarse values, with no matrix. Both are bit-identical to the previous
  implementation. The Gaussian modes, and every other Up, store their matrix
  and its transpose in ELL form (fixed fan-in, int32 indices) and apply it
  with a Triton gather-reduce kernel on CUDA (float32, float16, bfloat16;
  float32 accumulation, so 16-bit data is no longer copied to float32). The
  backward is a gather with the stored transpose: no atomics,
  deterministic, twice differentiable. Where the Triton kernel does not run
  (CPU, float64, CUDA without Triton), `"auto"` keeps the CSR product,
  which is faster there; `backend="torch"` runs the ELL product with
  `embedding_bag`.
  On CUDA the other paths are fused Triton kernels too, forward and
  backward: `maxpool` (int8 argmax, one-pass backward), the expand Up, and
  `smooth_conservative` (float64 row sums in Triton; the backward is one ELL
  gather with the mean correction fused in).
  `backend="csr"` keeps the previous CSR / `torch.sparse.mm` implementation
  as the reference. `forward` now accepts `[..., N]` inputs (a `[B, C, N]`
  feature map is flattened by a view, without a copy) and returns a
  contiguous `[..., N_out]`. New benchmark `benchmarks/benchmark_updown.py`.
  Checkpoints: the child indices of `"mean"` / `"maxpool"` are no longer
  written to the `state_dict` (they are rebuilt by the constructor), so
  `"auto"` and `"csr"` checkpoints are the same. Checkpoints of earlier
  versions still load with `strict=True` (their `_children_idx` /
  `_children_valid` keys are dropped); a checkpoint written by this version
  loads into an earlier version only with `strict=False`.
- Neighbourhood reductions and the local gradient run as vectorised stencil
  operations (#109, section 4). `HealPixNeighbourReducer` no longer loops
  over the output cells in Python: its neighbourhoods are built once with
  vectorised NumPy and stored padded, and a call is a gather-reduce, a loop
  over the neighbours on CPU and fused Triton kernels on CUDA for `sum`,
  `mean`, `min`, `max` and `median` of floating-point data (the median by
  ranking the neighbours in registers). Their backward passes are written by
  hand and deterministic (a gather on the transposed neighbourhoods on
  CUDA); `min`, `max` and `median` keep the subgradient of torch, with ties
  going to the first cell in the order of `cell_ids`. `std`, `mode`, `any`,
  `all` and integer reductions are vectorised too. New keyword
  `backend="auto" | "triton" | "torch"` of `HealPixNeighbourReducer.__call__`.
  Values are unchanged (exact for `min`, `max`, `median`, `count`, `mode`,
  `any`, `all`; to rounding for the sums). One difference in the gradient:
  on ties, the median's subgradient now goes to the first cell in the order
  of `cell_ids` (a stable sort), where it depended on the unstable
  `torch.sort` before.
- `HealPixGradient`: the least-squares East/North gradient as a reusable
  operator. The WGS84 geometry is built once, a call takes values
  `[..., N]`. On CUDA with Triton, tensors run fused kernels with a
  deterministic hand-written backward, without building the `[..., N, 8]`
  gathered tensor (float16 / bfloat16 with fp32 accumulation); elsewhere the
  reference implementation runs. `gradient()` delegates to it (same values
  to about 1e-12 relative in float64).
- `HealPixDivCurl` (and `HealPixMultiScaleDivCurl`): on CUDA with Triton,
  the embedding of (u, v) in a Cartesian tangent vector and the contraction
  of the `HealPixConv` derivatives to divergence and curl (with the gauge
  mean) are fused kernels, forward and backward, instead of about ten
  PyTorch operations and their intermediate tensors. Values unchanged to
  rounding. `benchmarks/benchmark_reductions.py` measures the reductions,
  the gradient and `HealPixDivCurl` (time, peak memory, and bandwidth against
  the HBM peak of the GPU).
- `HealPixWindowAttention` and `HealPixNeighbourhoodAttention` (#109,
  section 3), new page "Attention layers". Window attention runs full
  multi-head attention inside NESTED blocks of `4**window_level` cells, by a
  reshape and `scaled_dot_product_attention` on the full sphere and on sorted
  domains of complete blocks, with padded and masked windows otherwise. The
  replacement of Swin's shifted windows is the option
  `shift="coarse_centred" | "alternate_level" | "none"`: the default,
  chosen in #109, is `"coarse_centred"` (windows centred on the cells of a
  coarser level, overlapping across block borders), set by the module
  constant `DEFAULT_WINDOW_SHIFT`. Neighbourhood attention lets each cell
  attend to the taps of the gauge-oriented `HealPixConv` stencil, with one
  relative position bias per head and tap. On CUDA both layers run fused
  Triton kernels (flash-style online softmax, 16-bit data with fp32
  accumulation, autotuned tiles, deterministic backward without atomics,
  the packed projection read and its gradient written in place); a
  PyTorch path runs elsewhere and serves as the reference. `benchmarks/benchmark_attention.py` compares them
  with dense attention and with a naive gather.
- Masked, coverage-aware normalisation and pooling for AI models (#109,
  section 5): `HealPixGroupNorm`, `HealPixLayerNorm` (over the channels of
  each cell) and `HealPixBatchNorm` (running statistics) take a validity
  mask or a coverage of shape `[N]`, `[B, N]` or `[B, C, N]`; with
  `mask=None` the NaN cells are invalid. Invalid cells stay out of the
  statistics and output 0, NaN or the input (`fill=`). With an all-valid
  mask the layers equal their `torch.nn` versions (same `state_dict`). On
  CUDA they run fused, deterministic Triton kernels (optional `triton`);
  elsewhere a few PyTorch passes with a hand-written backward. `global_pool`,
  `region_pool`, `HealPixGlobalPool` and `HealPixRegionPool`
  (`from_cell_ids` for parent cells) pool with the same masks.
- Positional encodings (#109, section 6): `HealPixPositionalEncoding` and
  `healpix_positional_encoding` give Fourier features of the cell-centre
  unit vector (healpix-geo centres, WGS84 by default), optionally the gauge
  angle of `HealPixConv` and the level; the geometry is cached per domain,
  keyed by a hash of the `cell_ids`, and the module buffer follows `.to()`.
- `HealPixConv(backend="auto" | "triton" | "torch", deterministic=True)`
  (#90). On CUDA, for float32, float16 and bfloat16, the forward and backward
  passes run as fused Triton kernels when the optional `triton` package is
  installed (new extra `triton`; the Linux CUDA wheels of PyTorch usually
  ship it already). 16-bit data accumulate in fp32, and under
  `torch.autocast` the kernels compute in the autocast dtype. Everything else
  (CPU, float64, no Triton) runs a PyTorch loop over the stencil taps with a
  hand-written backward. Neither backend materialises the gathered
  `[B, C_in, G, K, P]` tensor, so training needs a fraction of the memory
  and configurations that ran out of memory on an 80 GB GPU now fit.
  By default (`deterministic=True`), the Triton backend computes the input
  gradient without atomics, by a gather on the transposed stencil map: the
  same bits at every run, and a training step 1.6–2.2× shorter than with
  atomics on an A100. Its cost is GPU memory: the map is built at the first
  backward pass and kept, at about the size of the stencil buffers again
  (0.2–2.6 GiB in the benchmark configurations). `deterministic=False`
  scatters the gradient with fp32 atomics instead, with no extra memory and
  last bits that vary between runs. For the PyTorch backend on CUDA and the
  double backward (`create_graph=True`), see the #109 entries above.
  `missing="local_mean"` keeps the PyTorch reference path (gathered tensor
  and matrix product) on every device.
- `benchmarks/benchmark_healpix_conv.py`: forward, forward + backward, peak
  memory and geometry build time of `HealPixConv`, on CPU or CUDA, one JSON
  line per run, and the gain table between two versions.
- Wavelet power spectrum (`healpix_analyse.wavelet_spectrum`):
  `HealPixWaveletSpectrum` (complex Morlet, 4 orientations),
  `HealPixIsotropicWaveletSpectrum` (angle-averaged Morlet, no orientation)
  and the function `wavelet_power_spectrum`, with the profiles
  `wavelet_morlet` and `wavelet_morlet_isotropic`. Band powers per HEALPix
  level (down to level 0, or two per octave with `scales_per_octave=2`), on
  the full sphere or a regional domain with NaN: the field goes down with
  `HealPixDown` on the pair (w (x − M), w) (`down_mode="mean"` by default,
  area-weighted, so that the sums are conserved; `"smooth"` as an option),
  missing stencil points are completed with the local mean, and each valid
  pixel is weighted by the coverage of its kernel. Returns the frequency 0
  (the mean of the level-0 pixels, which is the mean of the valid pixels),
  the low-pass variance, `n_eff`, optional S1 and local maps; `cross()` gives
  co-spectra and coherence of two fields on the same cells; `windows()` and
  `littlewood_paley()` measure the band responses and fit band constants on
  the full sphere. Differentiable, batched, CPU or GPU; no SciPy. Per map on
  the full sphere, the finest band agrees with the band-averaged
  `HEALPixSHT.anafast` within about 4 %; the coarser bands within 9 % one
  level down and 19 % two levels down with the default descent (within 5 %
  with `down_mode="smooth"`), measured at level 4. Page:
  `docs/sht/wavelet_spectrum.md`.
- `HealPixConv(missing="local_mean")`: NaN values (and `mask=` zeros) are
  missing exactly like pixels outside `cell_ids`; a stencil point takes the
  renormalised bilinear interpolation of its valid neighbours, or the local
  mean of the valid stencil values when it has none
  (`local_mean_weights`). Finite outputs and gradients everywhere.
  `mask=` is `[N]`, `[B, N]` or `[B, C_in, N]`.
  `completed_stencil()` returns the stencil values and their valid
  fraction. The geometry of this mode is built in float64 (then cast), so
  float32 and float64 layers agree at the domain border. The default,
  `missing="centre"`, is the existing behaviour (identical outputs). The
  geometry cache now also stores the in-domain fraction of each stencil
  point; a file without it is recomputed once when `missing="local_mean"`
  needs it.

### Changed
- Development: pre-commit hooks (ruff, black, blackdoc, prettier, taplo,
  typos, nbstripout, action-validator, zizmor) also run in CI (#118, #129).
  The whole repository was formatted with black (line length 100) and ruff
  fixed the imports and annotations; no behaviour change. The formatting
  commit is listed in `.git-blame-ignore-revs`.
- **`GetDINOV3SAT` defaults to `projection="gauge"`**, which returns one
  vector per cell of `level - 4` in `embedding` / `cell_id` (the per-image
  vector moves to `image_embedding`). Pass `projection="tangent"` for the
  previous behaviour.
- **`GetDINOV3SAT` maps its input to [0, 1] in every projection**
  (`input_range="auto"`: the 1-99 percentiles of all bands together, then
  clipped), so data already in [0, 1] are stretched and the embeddings of the
  `tangent`, `nested` and `percell` projections change; pass
  `input_range="unit"` for the previous behaviour. Near-constant data raise
  ("empty input range"). Other choices: `"sat493m"`, `"reflectance"`,
  `"uint8"` or an explicit `(lo, hi)`; `scale_input` and `input_range_of`
  are public.
- `GetDINOV3SAT(verbose=True)` is the default: it prints the input mapping
  and the progress. Pass `verbose=False` to silence it.
- `GetDINOV3SAT` validates `fill` (`"mean"` or `"zero"`) and accepts a dict
  ellipsoid.
- `tangent_grid_lonlat`: the sign of `shift[0]` is flipped, so that row `r`
  of the shifted grid is row `r + shift[0]` of the unshifted one (it was
  `r - shift[0]`, which mis-interleaved the `over_sample` grids).
- Stencil binding (`HealPixConv`, its strided and transposed forms,
  `missing="local_mean"`, `HealPixNeighbourhoodAttention`, and the gauge mode
  of `HealPixPatches`): a bilinear neighbour inside the domain counts only if
  its weight is at least 1e-6 of the full 4-neighbour weight of its point
  (#109). A point left with no neighbour that counts falls back to the centre,
  as when all its neighbours are outside the domain (for `HealPixPatches`, it
  is 0, as before). Two kinds of points change:
  - a neighbour inside the domain with a rounding-size weight, which the
    renormalisation raised to 1, so the point read a far cell; it is dropped;
  - a point whose only neighbours inside the domain have an exact 0 weight:
    before, its weights summed to 0 and it contributed nothing; it now falls
    back to the centre, like a point with no neighbour inside.

  **Outputs change only at such degenerate points, mostly on regional
  domains with the `"phi"` gauge**, and the size of the change depends on the
  kernel and the data. Measured against the previous version (kernel 3, 2
  channels, maximum over 5 random kernels and inputs, change relative to
  max |y|):
  - `"phi"` gauge, ragged regional domain of 226 cells at level 6: 3 cells
    (G = 1 or 2), 20 cells (G = 4), by up to 43–73 %; ragged domain of 864
    cells at level 7: 5 cells (G = 1 or 2), 50 cells (G = 4), by up to
    31–53 %;
  - `"projected_ref"` gauge, the same domains: no change above 1e-6;
  - full sphere, levels 6 and 7, G = 4: 16 to 264 cells move by at most
    6e-7 (by up to 3e-6 with `missing="local_mean"`, in other runs).

  `HealPixPatches` now also builds its gauge grid in float64 for every dtype,
  as `HealPixConv`. The disk-cache format is bumped (4), so geometry cached by
  earlier versions is rebuilt once instead of being reused.
- `HealPixConv` builds its stencil geometry in float64 for every layer
  dtype and casts only the final weights (#109). **This changes the outputs
  of existing float32 layers at a few degenerate points, mostly on regional
  domains: float32 models trained on regional domains shift there.** A
  float32 build let a stencil point whose bilinear neighbours lie outside the
  domain keep a present neighbour with a rounding-size weight, which the
  renormalisation raised to 1, so the choice depended on rounding (device,
  float32 implementation, library version). Measured on float32 layers:
  regional domain at level 6 (`"phi"` gauge), 5 of 226 cells change, by up to
  43 % of max |y|; regional domain at level 7, 3 of 864 cells; full sphere at
  level 6 with `"projected_ref"`, about 1e-4 on 2 cells. float64 layers are
  unchanged. The build now runs by chunks of output cells, so its peak memory
  is lower than before despite float64: 2.5 GB instead of 10.0 GB at level 8,
  G = 4, kernel 3, full sphere (CPU, maximum resident set); float32 layers share the disk-cache entry of float64 layers,
  and existing float32 entries are rebuilt once.
- `HEALPixSHT.uv_to_curl_div` now returns the divergence and the relative
  vorticity, in s⁻¹ for u, v in m/s (#94): the spin-1 E/B coefficients are
  multiplied by −√(ℓ(ℓ+1))/R before the spin-0 synthesis, with the new
  parameter `radius=` (default 6 371 008.8 m, the IUGG mean Earth radius).
  Before, it returned the E/B potential maps in the units of u and v; they
  are now `HEALPixSHT.uv_to_eb(u, v, nest=False)`. The docstring labels,
  which were inverted, are fixed. The `-map2alm` sign of
  `map2alm_spin(Q, U, spin=0)` is kept (it is the HEALPix spin convention
  and matches `healpy.map2alm_spin`) and is now documented.
- `build_healpix_adjacency` (HEALPix Minkowski functionals) no longer imports
  `healpy`, which no dependency declared: the neighbours come from
  `healpix_geo.nested.neighbours`, the backend of the connected components,
  and the edges and triangles are built with vectorised NumPy instead of a
  Python loop over the cells (#96, item 4). The output is unchanged; an input
  without any edge now returns tensors of shape `[0, 2]` and `[0, 3]`
  instead of `[0]`, and duplicated `cell_ids` raise `ValueError` (the loop
  built an asymmetric graph from them and lost triangles).
- Topology tests: hard-coded NESTED neighbours at levels 0 and 1 (base-cell
  corners with 7 neighbours included); the comparisons with `healpy` run only
  when it is installed (#41). The private topology adapter rotates the
  `healpix-geo` direction order with one copy instead of two.
- `HealPixConv` stores its stencil as int32 neighbour positions in the order
  of the input (the sort permutation of a regional domain is folded in), in a
  tap-major layout: no per-call copy of the input, and half the index memory.
  The geometry is no longer part of the `state_dict` (it is rebuilt or
  reloaded from the disk cache at construction); state_dicts that hold the
  former `_pos_safe` and `_w_norm` entries still load. State dicts saved by
  this version have no `_pos_safe` / `_w_norm` entries, so an older release
  loads them only with `load_state_dict(..., strict=False)` (it builds the
  geometry at construction). `_pos_safe` and `_w_norm` remain readable as
  views built on access.
- `HealPixConv` follows `module.to(...)`, `.cuda()`, `.double()`, ...: the
  computation runs on the device and in the dtype of its parameters and
  buffers (`self.device` and `self.dtype` report them), with no per-call
  `.to()` of the buffers. With `use_norm=True` the `GroupNorm` is created in
  the layer dtype.
- `HealPixConv` geometry cache (format 3): the key hashes the raw bytes of
  `cell_ids` instead of serialising them, float64 layers keep float64
  bilinear weights in the cache (they were rounded to float32), and float16 or
  bfloat16 layers build their geometry in float32. Caches written by earlier
  versions are ignored and rebuilt once.
- `HealPixConv.set_kernel` copies the kernel in the layer dtype (it went
  through float32, which truncated the float64 kernels of `HealPixWideConv`
  and of the kernel pyramid), and accepts tensors.
- `LocalFFT.blur_floor_px` (called by `HealPixFFTConv.set_gaussian` and
  `LocalFFT.check_width` since 2026.11.1) no longer uses SciPy: the moments of
  the round-trip response are accumulated per grid pixel with
  `numpy.bincount` instead of building the sparse `N x N` response matrix.
  Same values to round-off, O(N), and about twice as fast.
  `tests/test_fft_conservative.py` no longer imports SciPy either.
- `import healpix_analyse` no longer needs SciPy: `validation.py` (imported by
  `kernel_pyramid`) imported `scipy.spatial.cKDTree` at module level; it is now
  imported inside `direct_spherical_convolution`, the only function that uses
  it, which raises a clear `ImportError` without SciPy. With SciPy
  installed, this also takes its import (about 0.7 s of the 5 to 7 s of
  `import healpix_analyse` on a laptop) off the package import; the first
  call of `direct_spherical_convolution` pays it instead.
- `AlmTransform` no longer prints in its constructor; the diagnostics are
  printed only with `debug=True`. `AlmTransform(method="alm")` now raises
  `NotImplementedError` instead of silently running the FFT path.
- `AlmCoeffs` is no longer exported from `healpix_analyse` (no function
  returns it); import it from `healpix_analyse.alm`.
- Packaging: `termcolor`, `umap-learn` and `healpix-plot` are no longer core
  dependencies (the package does not import them). `termcolor` stays in the
  `dino` and `examples` extras and `umap-learn` in the `examples` extra;
  `healpix-plot` is not on PyPI, so it is in no pyproject extra, only in the
  pixi `examples` feature (git source). New extra `sht` (`quaternionic`,
  `spherical`) for the spin ≠ 0 transforms of `HEALPixSHT`, whose
  `ImportError` now names it. `healpy`, used only by the tests, is added to
  the `test` extra and moved from the pixi core dependencies to the pixi
  `test` feature. `resample_to_latlon_grid` raises an `ImportError` naming
  the `scipy` extra when SciPy is missing.
- `HealPixConv`, `HEALPixSHT`, `binary_dilation`, `binary_erosion`,
  `get_interp_val`, `get_interp_weights` and `resample_to_latlon_grid` are
  now exported from `healpix_analyse`. `quaternionic` and `spherical` are
  imported on first spin ≠ 0 use, not when `healpix_sht` is imported.
- `alm2map_latlon`: `lmax` now defaults to `None` and is deduced from the
  length of `alm`; a value that does not match raises `ValueError`.
  `grid_summary` defaults to `lmax=64`, like `map2alm_latlon` and
  `anafast_latlon` (it was 24).

### Fixed
- **`HealPixConv` with an ellipsoid (the default `ellipsoid="WGS84"`) read
  the wrong cells.** It took the stencil centres at the *geodetic* latitude
  of each cell, then interpolated them as if they were latitudes of the
  authalic sphere, where the HEALPix grid lives. The whole stencil was moved
  towards the pole by `phi - beta`: 0 at the equator and the poles, up to
  0.128° (about 14 km) near 45°. In cells, that is 0.13 cell at level 6,
  0.56 at level 8, about 9 at level 12 and 2000 at level 20: at fine levels
  the output had nothing to do with the field around the cell (on a 64 × 64
  block at level 12 near 48° N, kernel 3, random input, the output
  correlated with the input at −0.01, against 0.49 with
  `ellipsoid="sphere"`). The stencil is now built on the authalic sphere,
  centred on its cell, for every ellipsoid; the ellipsoid only sets its
  metric, so that it is square in metres on the ground (its offsets are
  scaled by `k` along the meridian and `1/k` along the parallel, `k` between
  1 and 1.0011 on WGS84).

  **Every output of a layer built with an ellipsoid other than `"sphere"`
  changes, and models trained with the default `ellipsoid="WGS84"` are
  affected:** their kernels were learned on shifted stencils, so they should
  be retrained (or at least fine-tuned); at levels of 8 and above the old
  weights do not carry over. Layers with `ellipsoid="sphere"` are unchanged.
  The same applies to everything that builds its stencil with `HealPixConv`:
  its strided and transposed forms (`stride=2`, `HealPixConvTranspose`),
  `missing="local_mean"`, `HealPixNeighbourhoodAttention`,
  `HealPixDivCurl`, `HealPixKernelPyramid`, `HealPixLargeConv` and
  `HealPixWideConv`. `HealPixDivCurl` also takes its east/north frames on
  the authalic sphere now, to match the stencil. The disk-cache format is
  bumped (5), so geometry cached by earlier versions is rebuilt once.

  With it, `down_up_blur` at zero levels is 0 (a point-like compact kernel
  is now the identity; it was 0.74 cell) and 1.71 to 16.2 cells at 1 to 4
  levels (level 10; it was 2.01 to 16.5), and a constant now stays 1 at the
  edge of a regional domain in `LargeConv`. The other `LargeConv` accuracy
  figures in the documentation predate the fix.
- `get_interp_weights` (sphere): a longitude a hair below 0 (e.g.
  `-6.28e-15` degrees) gave `phi = 2 pi` exactly after the modulo, which put
  the weight on a cell of the wrong position on the ring; `phi` is now folded
  back into `[0, 2 pi)` as in the C++ reference.
- `alm2map_latlon` returned the m > 0 terms at half amplitude: the synthesis
  of a real field now carries the factor 2 of the pair ±m, and
  `alm2map_latlon(map2alm_latlon(f))` returns a band-limited `f` to rounding
  error with an exact quadrature (#92).
- `alm_latlon`: uniform rings with an odd number of points lost one
  frequency in the analysis, which corrupted the aliased modes when
  `lmax >= (N_r + 1) / 2`; irregular rings failed on CUDA input (kernel
  built on the CPU). New tests in `tests/test_alm_latlon.py`.
- `HealPixDown(mode="maxpool")` on a regional domain: a child absent from
  `cell_ids` was replaced by the first input cell, which can belong to
  another parent (cells `[100, 4, 5, 6]` at level 2 with values
  `[50, 1, 2, 3]` gave `[50, 50]`); it is now replaced by a present child of
  the same parent, so a parent is the max of its children present (#93).
- `docs/other/down.md`, `docs/other/up.md`: the regional-domain examples
  read a single-centre `cone_coverage` result as one array; with
  healpix-geo 0.5 it is a tuple `(cell_ids, depths, fully_covered)`, and the
  old recipe gave repeated ids.
- Ellipsoid names in any casing (`"wgs84"`, `"Wgs84"`, `"Sphere"`,
  `"SPHERE"`, ...) are accepted by the public functions and constructors
  that take `ellipsoid`, including `get_interp_val` / `get_interp_weights`,
  which rejected `"wgs84"` and `"Sphere"`, and the WGS84-only filters
  (`radial_filter`, `gaussian_filter`, `neighbour_reduce` and its
  `*_filter` shortcuts, `directional_filter`), which raised
  `NotImplementedError` for `"wgs84"`. `dino.set_ellipsoid` now also
  accepts title case. `AlmTransform` is not covered yet (#96).
- `HealPixWideConv` accepts `cell_ids` in any order: it sorts them
  internally and returns the result in the order given (it used to give
  wrong results silently on unsorted ids). A permutation of the same domain
  reuses the cached fit (#96).
- Doc paths in warnings and docstrings point to the reorganised pages
  (`docs/conv/large_conv.md`, `docs/conv/radial_filter.md`,
  `docs/conv/pyramid_conv_maths.md`, `docs/other/dino.md`); the
  `radial_filter` docstrings name the helpers the code calls
  (`build_metric_neighbourhood_geometry`,
  `compact_weighted_neighbourhood_reduce`); `nested_to_tiles` documents
  that repeated ids follow `duplicates`, and `GetDINOV3SAT` lists the
  `"percell"` projection (#96).

### Performance
- `HealPixDown` (`"smooth"`, `"smooth_conservative"`) and `HealPixUp` keep
  their matrix and its transpose as CSR buffers (int32 indices) built once in
  the constructor; they follow `.to()`. `forward` no longer assembles a COO
  tensor at each call, and the gradient applies the stored transpose (twice
  differentiable). Level 8 → 7, one CPU thread, one map: `HealPixDown`
  forward 167 → 12 ms, forward + backward 370 → 15 ms with a per-call peak
  of 151 → 6 MiB; `HealPixUp` forward 153 → 10 ms, forward + backward
  575 → 36 ms (157 → 9 MiB) (#59).
- `HealPixDown` and `HealPixUp`: one dtype rule for every mode. The output
  has the module dtype, which follows `.to(dtype)`, `.double()`, `.half()`
  (before, `"mean"` and `"maxpool"` kept the constructor dtype). After a cast
  to `bfloat16` or `float16`, the matrix and the normalisation vectors stay
  in float32 (the CPU sparse kernels have no 16-bit version), the linear
  part is computed there, and the output is cast to the 16-bit dtype. A
  `bfloat16` result for a numpy input is returned as float32.

### Compatibility
- The matrix of `HealPixDown` / `HealPixUp` is no longer in the
  `state_dict`. Loading a `state_dict` saved by an older version still works
  (its `_M_indices` / `_M_values` are ignored), but a `state_dict` saved by
  this version has no `_M_*` keys, so older versions fail to load it with
  `strict=True`. Whole modules pickled (`torch.save(module)`) by an older
  version do not unpickle with this version: rebuild them from their
  constructor arguments.

### Removed
- `down.py`: the old `_build_smooth_matrix` kept in a string, the unused
  `_normalize_weights_vec`, and the unused `pyproj` import; the `down.py` /
  `up.py` docstrings use healpix-geo instead of healpy (#61, #96).
- `healpix_analyse.powerspectra_lonlat`: it could not run (1-D cell ids
  passed to `AlmTransform`, `lon`/`lat`/`weights` ignored). For lon/lat
  iso-latitude grids, use `build_rings_from_latlon` + `anafast_latlon`.
- `healpix_analyse.ps` (a plain 2-D FFT of a NumPy array, not HEALPix).
- The legacy modules `LocalizedFlatSkyAlm`, `LocalizedAlm_optimized_v13_fixed`
  and the script `demo_ps` (they import `foscat`, which is not a dependency),
  and `make_rectangle` (it imports `cdshealpix`; no module of the package used
  it). The notebooks `Test_rectangle`, `Test_resampling_powerspectra` and
  `Test_resampling_powerspectra-s2-l2a` still import `make_rectangle` and `ps`.

### Deprecated
- `healpix_analyse.powerspectra.powerspectra` emits a `DeprecationWarning`
  and will be removed. Use `HEALPixSHT.anafast` on the full sphere,
  `HealPixWaveletSpectrum` on a regional domain or with missing data, and
  `build_rings_from_latlon` + `anafast_latlon` on lon/lat grids.

## 2026.11.1 (2026-11-23)

### Added
- `HealPixDown(mode="smooth_conservative")`: the Gaussian smoothing of
  `smooth` plus one global additive offset per input map, so that the mean of
  the output equals the mean of the input (to round-off, full sphere; on a
  partial sky the `coverage`-weighted mean). Constants are preserved and
  information still crosses parent boundaries, which `mean` does not allow.
  `delta` is built from finite values only, so a NaN stays local (the finite
  output cells have the mean of the finite input cells, over different
  cells). The shift is uniform, so a negative `delta` can make a
  non-negative field slightly negative. No new dependency.
  `sparse_matrix()` returns the Gaussian part without the offset.
  Accepted as `down_mode` by `HealPixResampler`, `resample_healpix` and
  `HealPixDecomp`, and by `HealPixUp(paired_down=...)`.
- `radial_filter` and `gaussian_filter` take `normalization="present"`
  (default, the existing behaviour) or `"full_disc"`: the weights are divided
  by their sum over the whole kernel disc, cells outside the domain included
  and contributing zero, so that mass diffusing out of the domain is lost (the
  `mode="constant", cval=0` of a raster filter). A `NaN` inside the domain
  counts as zero in that mode.
- `gaussian_filter_operator`, `radial_filter_operator` and
  `apply_filter_operator`: the weights of a filter as three plain arrays in
  compressed-row form plus the number of columns (`FilterOperator`: row
  offsets, column indices, weights, `n_columns`), built once and applied to
  values with leading dimensions (NumPy or Torch). `apply_filter_operator`
  checks the signal length when `n_columns` is given. Operators are always
  normalised. No new dependency; the result equals the filter with the same
  options.
- `gaussian_filter_operator` and `radial_filter_operator` take
  `blocked_cells` (land): a blocked cell neither receives nor gives weight, and
  the kernel acts through water, on the length of the shortest path over
  neighbouring non-blocked cells (corrected for the metrication error of the
  8-neighbour lattice), so that probability does not cross a coast. Cells far
  from land are untouched and keep the plain operator; only the rows near
  blocked cells are searched. Cells outside the domain are not land: a hole in
  the domain, at an edge or at a vertex, is no barrier as long as the detour
  around it stays inside the candidate disc of 1.5 radii around the source; a
  longer detour drops the pair, so a long hole then acts as a barrier. Without blocked cells
  the operator is the same as before.
- `multiorder_filter_operator`: a Gaussian filter operator on a mixed-level
  set of HEALPix leaves (a river at a fine level opening into a sea at a
  coarse one). Land is a place without a leaf, or a blocked leaf (with
  `correction="lattice"` only blocked leaves are land); the kernel acts on the
  shortest path through water over edge and corner contacts across levels (2:1
  balanced input, checked), with leaf areas (and an optional wet fraction) in
  the weights. `normalization="source"` conserves the total exactly; with one
  level and `correction="lattice"` the result equals the one-level operator with
  `blocked_cells` without holes, and with holes whose detours stay within both
  limits (the one-level operator limits the search by the disc of 1.5 radii,
  this one by a path length of three radii; a source with a hole or the edge of
  the set within reach is searched again up to three radii). For a long hole
  the two can differ, and a detour longer than the limit acts as a barrier. No new
  dependency: `shortest_path="scipy"` can use SciPy
  (optional extra `scipy`, imported only then).
- `normalization="source"` for the two operators: every source cell hands out
  weights that sum to one over the cells it reaches, so that the columns sum to
  one and the total of the signal is conserved (a reflecting coast and domain
  edge). With `blocked_cells`, `"full_disc"` gives the lost-mass behaviour
  (zero padding) and `"present"` renormalises per output cell. See
  "Land barrier" in `docs/radial_filter.md`.
- `gaussian_filter(..., width_rule="matched")` (and the operator): the
  requested width is reached below about one cell, by solving the Gaussian
  shape per cell above about 0.6 cell and blending with the identity below it.
  The default `"sampled"` is unchanged, and its documentation now says that its
  effective width is smaller than requested below about one cell.
- `benchmarks/benchmark_geo_release.py` and the report and timings of the
  HEALPIX-GEO 0.4.0 direct-sum benchmark
  (`benchmarks/results/geo040-performance/`), so that the first-call and
  cache timings of `gaussian_filter` can be cited and re-run.
- `LargeConv.from_gaussian`, `gaussian_plan`, `LargeConv.set_gaussian_kernel`,
  `down_up_blur` and `LargeConv(n_levels=...)`: a Gaussian smoothing of a
  given width whose effective width is continuous and strictly increasing in
  sigma. The automatic level rule gives a staircase (at level 10 the width
  sits on 2.0, 4.2, 8.3 and 16.5 cells: 592 flat steps out of 595 over 2.25
  to 32 cells). Measured over 756 widths from 2.25 to 40 cells across four
  level switches, the response to the calibration cell is strictly
  increasing and within 3.8e-4 of the requested width on the calibration
  patch (an inversion check). Widths above a quarter of the distance to the
  patch border (31.7 cells at level 10 with the default `patch_depth=8`)
  are refused: their tail is cut at the border during the calibration, and
  on a larger domain they came out up to 10.6 % too wide at 60 cells
  (within 3e-4 below the limit). `set_gaussian_kernel` refuses a plan
  measured with other options than the layer, and a domain that reaches
  more than 30 degrees from the calibration cell gives a warning. Other cells of the
  domain spread by 8 % at 3 cells, 3 % at 6 and at most 1.5 % from 9 cells (up
  to 240 cells from the calibration cell, clear of the patch edge), as much
  as the automatic rule around its own mean; the total of one cell is not
  conserved (0.92 to 1.05); near the edge of a partial domain the width is up to 12.7 % too
  narrow (zero padding); calibrated at the equator, 55 degrees latitude is
  up to 22 % too wide, so the calibration block comes from the domain by
  default. Widths are one-axis RMS (sigma, not FWHM) in radians; the
  narrowest width is about 2.2 to 2.8 cells, narrower ones are for
  `gaussian_filter`. The default behaviour of `LargeConv` is unchanged.
- `HealPixGeoFFT` / `geo_fft_convolve`: FFT convolution of a block inside one
  base face with a wide kernel sampled on geodesic distances and azimuths from
  the block centre (predefined families in metres, kilometres, degrees or
  cells, or any callable `k(rho, phi)`), normalized convolution for missing
  data as a ratio of two FFTs. The kernel window is sized from the local
  lattice geometry, which is a sheared parallelogram with unequal sides in the
  polar caps, and widened where that geometry drifts across a large window;
  treating the face lattice as a square grid is measured to be off by
  5-30 % on Sentinel-2 tiles at level 20. The kernel `k(rho, phi)` is
  evaluated from the output cell to the input cell, as in
  `directional_filter`.
- `HealPixDown(mode="mean")`: unweighted mean of the 4 NESTED children. It
  conserves the global mean of a NaN-free full-sphere map, which
  `mode="smooth"` does not (its Gaussian weights are normalised per output
  cell only). On a partial sky, `coverage` gives the fraction of children
  present per output cell.
- `skipna=True` (with `mode="mean"`): NaN-skipping mean;
  `HealPixDown.valid_fraction(x)` returns the fraction of children used for
  that input, so a weighted mean of the output stays conservative.
- `HealPixDown.sparse_matrix()`: the `smooth` or `mean` operator as a sparse
  matrix. `HealPixUp(paired_down=...)` accepts a `mean` downsampler.
- `down_mode` keyword (`"smooth"` default, or `"mean"`) on
  `HealPixResampler`, `resample_healpix` and `HealPixDecomp`. Defaults and
  reprs are unchanged.
- `projection="conservative"` for `LocalFFT` and `HealPixFFTConv`: the
  projection to the local grid is not divided by the accumulated weight and
  the grid is divided by it just before the back-projection, so a convolution
  with a normalised kernel keeps the total (a probability map stays
  normalised; mass leaving the domain is lost, not reflected). The default
  `"average"` is unchanged and keeps constants but not totals (response of one
  cell: 0.79 to 1.06 inside an 8125-cell domain at level 10). `HealPixFFTConv.set_gaussian` sets a
  normalised Gaussian kernel on the channel pairs `c -> c` and warns when the
  window is under 3 sigma wide.
- `LocalFFT.blur_floor_px()`, `PROJECTION_BLUR_FLOOR_PX` and
  `check_kernel_width`: the blur of one projection and back-projection
  (about 0.58 pixel, 0.23 to 0.69 per cell on the benchmark domain, the same
  for both conventions) is documented and exposed, and `set_gaussian` warns
  when the requested width is below its median.
- `benchmarks/benchmark_fft_total.py`: totals, constants and effective width of
  the local FFT convolution.

### Fixed
- `HealPixKernelPyramid` fitting accepts operators that return torch tensors
  on a GPU or with gradients.

## 2026.11.0 (2026-11-15)

### Changed
- `healpix-geo` 0.5 or later is required: it is the first release with the
  batched `healpix_geo.nested.cone_coverage`.
- Connected-component topology now uses the direction-preserving
  `healpix_geo.nested.neighbours` backend. A reproducible benchmark records
  correctness checks, input dtype, threading mode and reference timings.
- Cone candidates for the metric neighbourhood helpers and for
  `HealPixDown` (`mode="smooth"`) come from one batched
  `healpix_geo.nested.cone_coverage` call instead of one call per cell.
  Outputs are unchanged.

### Fixed
- The `dino` sampling helpers no longer raise `OverflowError` under NumPy 2
  when masking missing bilinear stencil corners.

### Added
- `radial_filter` and `gaussian_filter` keep process-wide LRU caches of the
  filter geometry (up to 192 MiB by default) and of the Gaussian weights (up
  to 96 MiB). `configure_radial_filter_cache` changes or disables the limits
  (`0` disables a cache), and `radial_filter_cache_info` reports limits and
  current usage.

## 2026.10.2 and earlier

### Changed
- HEALPix-facing public APIs now take the Grid4Earth `level` directly and
  derive `nside = 2**level` internally. This applies to `HealPixConv`,
  `LargeConv`, `HealPixDown`, `HealPixUp`, `HEALPixSHT`, localized ALM
  transforms, and `build_healpix_adjacency`.

### Fixed
- `HealPixConv` geometry cache keys retain the input `cell_ids` order, so a
  permutation of the same partial domain cannot reuse incompatible sorting
  buffers.

### Added
- `HealPixResampler` and `resample_healpix`: reusable and one-shot local
  resampling between full or partial NESTED HEALPix levels, with NaN support.
- `HealPixDivCurl` and `HealPixMultiScaleDivCurl`: fixed gauge-aware
  derivative kernels for divergence and curl at every decomposition scale.
- `HealPixDecomp` and `HealPixPyramid`: exactly reconstructing local
  Laplacian pyramids with cell identifiers retained at every scale.
- `HealPixFFTConv`: differentiable, zero-padded FFT convolution for very large
  learned kernels on local pole-safe gnomonic HEALPix patches.
- `HEALPixSHT`: ring-based full-sky spherical harmonic transform with spin support (spin-0, spin-1, spin-2)
- `alm_latlon`: SHT for arbitrary iso-latitude grids (ERA5, regular lat/lon, HEALPix)
- `HealPixConv`: gauge-equivariant spherical convolution on HEALPix maps
- `HealPixDown` / `HealPixUp`: multi-resolution operators (smooth and max-pool modes)
- `powerspectra` / `powerspectra_lonlat`: isotropic 1D power spectrum estimation
- `LocalizedFlatSkyAlm`: flat-sky approximation for localized SHT on large patches
