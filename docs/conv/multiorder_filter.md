# Multi-order (mixed-level) filtering

`multiorder_filter_operator(levels, cell_ids, sigma_m=...)` builds the same kind
of operator on a set of *leaves* of different refinement levels, such as a
river refined to level 15 that opens into a sea held at level 11. `levels` and
`cell_ids` are two integer arrays (the level of each leaf and its NESTED id at
that level); the result is a `FilterOperator` over the leaves in input order, to
be applied with `apply_filter_operator`; to apply it at many time steps, build
`filter_operator_csr(op)` once (see {doc}`/conv/filter_operators`). **Land is a place without a leaf**,
and leaves listed in the optional boolean `blocked` are land inside the set.

`zuniq=` (the `healpix_geo` ZUNIQ codes, a one-dimensional unsigned array of
unique values) can be given instead of `levels` and `cell_ids`, to
`multiorder_filter_operator`, `multiorder_obstacle_distances` and the tools
below; give exactly one of the two forms. The operator is the same and follows
the order of the input.

```{include} ../_generated/glance/multiorder_filter.md
```

```python
op = multiorder_filter_operator(
    levels,
    cell_ids,
    sigma_m=5_000.0,
    normalization="source",
)
state = apply_filter_operator(state, *op)  # probability per leaf, conserved
```

- **Graph.** Two leaves are neighbours when they share an edge or a corner,
  at any levels: the eight neighbours of a leaf at its own level come from
  healpix-geo, and each is looked up in the set (the cell itself, or its
  parent).
  The input must be **2:1 balanced** (touching leaves differ by at most one
  level) and must not overlap; a clear `ValueError` is raised otherwise. A
  contact through a corner only is usable when the two leaves have a common
  neighbouring leaf that is not blocked, in both `correction` modes, so a
  diagonal chain of land does not leak (the rule of the one-level barrier).
- **Distance.** Edge lengths are geodesic distances between leaf centres, and
  the kernel sees the length of the shortest path (a heap Dijkstra).
  With `correction="none"` (default) the path is used as it is: it is longer
  than the straight distance by the usual lattice metrication, up to 10 %
  within 30 degrees of the equator and up to 40 % elsewhere, and the width of
  the kernel is smaller by that factor.
  With `correction="lattice"` the correction of `blocked_cells` is applied,
  `d = straight * D / D0`, where `D0` is the path over the same graph with the
  blocked leaves passable (the corner rule applies to `D0` too). In open water
  `d` is exactly the straight distance, at any mix of levels. A place without
  a leaf adds nothing to `D` or `D0`, so the ratio ignores it and it does not
  lengthen `d`, across an edge or a corner contact alike: in this mode **only
  blocked leaves are land**; supply the dry leaves of a full tessellation as
  `blocked`. A hole in the set is **not** a barrier with
  `correction="lattice"` as long as the detour around it stays within the
  limits below: the distance across it is then the straight distance.
  The search is sized with `D0 / straight <= 1.5`, which holds without holes:
  on a mixed set at levels 11 to 15 along a wavy coast (22765 leaves, 400
  sources, 2.6 million pairs, no hole) the largest ratio measured was 1.38.
  Paths around a hole are longer, in `D` and in `D0`, so a source that has a
  hole or the edge of the set within reach of that search is searched again up
  to `3 * radius`; a pair whose `D` or `D0` is beyond the limit is dropped, so
  a hole that forces a detour longer than three radii acts as a barrier. On
  the 22765-leaf coast (3175 blocked leaves, sigma 1.2 km, same operator) the
  repeat costs 8 % (SciPy, 12.0 to 12.9 s) and 12 % (built-in, 44 to 50 s);
  searching every source up to `3 * radius` would cost 2.2 and 2.7 times. For
  land made of absent leaves use `correction="none"`. With one level,
  `correction="lattice"` gives the operator of
  `gaussian_filter_operator(..., blocked_cells=...)` to rounding (tested at
  `rtol=1e-12`) without holes, and with holes whose detours stay within both
  limits: the one-level operator limits the search by the candidate disc of
  1.5 radii around the source, this one by a path length of three radii, so
  for a long hole (a detour of about two to three radii or more) they can
  differ, and each acts as a barrier beyond its own limit.
- **SciPy is optional.** `shortest_path="scipy"` runs
  `scipy.sparse.csgraph.dijkstra` on the same graph (install the `scipy`
  extra); it is only imported then, and the default `"builtin"` needs no
  SciPy. `shortest_path="auto"` takes SciPy when it can be imported and the
  built-in search otherwise; it is the default of
  `multiorder_obstacle_distances`, while `multiorder_filter_operator` keeps
  `"builtin"` so that nothing depends on an optional package unless asked. The
  two give the same pairs and distances equal to rounding (relative `1e-12` in
  the tests), not always to the last bit; SciPy was 4 to 5 times faster on the
  leaf sets measured below.
- **Weights.** A leaf of level `l` has the area `4**-l`, and `open_fraction`
  (optional, per leaf, in `(0, 1]`) multiplies it for leaves that are mostly
  land. `normalization="source"` makes the weights that leave one leaf sum to
  one, so the total of a signal of masses (one value per leaf) is conserved
  exactly; the weight to a target is proportional to the target's area, so a
  coarse leaf receives more than a fine one at the same distance.
  `normalization="present"` makes the weights that reach a leaf sum to one, with
  the source areas as weights: it averages a signal of densities over area. With
  `area_weights=False` every leaf counts the same.
- **Leaves larger than the open area.** Two leaves may touch while the open
  areas they hold do not meet (a river a few hundred metres wide in leaves of 200 m,
  with an embankment between two meanders). The leaf graph alone cannot know,
  and it shortens the path across such a spot. `passages=(first, second)`
  restricts the graph to pairs that the caller knows to be joined through the
  open area.
- Tested against a brute-force reference that expands every leaf to its finest
  descendants and runs an unbounded Dijkstra: strait, island, closed bay,
  diagonal chain, a diagonal hole, conservation with `"source"`, and the
  one-level case. The cost is a Python heap search per leaf, fine for
  thousands of leaves and not meant for millions.
- Not done: a width rule below one leaf (the Gaussian is evaluated as it is, so
  a `sigma_m` below the distance to the nearest neighbour leaves each leaf
  nearly alone), a `domain` argument, and a proof of the
  `D0 / straight <= 1.5` bound across level steps for `correction="lattice"`
  (it is measured on sets without holes, see above, not proved).

## Several widths on one leaf set

A maximum-likelihood fit of the movement width (the `sigma` of a hidden Markov
model on a leaf set) tries many values of `sigma_m` on the same leaves, and its
backward pass needs the transposed operator. The search through water is the
cost of `multiorder_filter_operator`, and it depends on `sigma_m` only through
the radius `truncate * sigma_m`. So do it once, at the largest radius, and make
the operator of each width from the result:

```python
from healpix_analyse import (
    apply_filter_operator,
    multiorder_filter_operator_from_distances,
    multiorder_obstacle_distances,
    transpose_filter_operator,
)

distances = multiorder_obstacle_distances(
    levels,
    cell_ids,
    max_distance_m=4.0 * sigma_max,  # truncate * the largest sigma_m
    correction="lattice",
    blocked=dry,  # the options of the operator
)
distances.save("distances.npz")  # numpy.savez, no pickle
# distances = MultiorderDistances.load("distances.npz")

for sigma in sigmas:  # each at most sigma_max
    op = multiorder_filter_operator_from_distances(distances, sigma_m=sigma)
    forward = apply_filter_operator(state, *op)
    backward = apply_filter_operator(weights_in, *transpose_filter_operator(op))  # A.T @ values
```

- **What is fixed and what is free.** The leaves, `correction`, `blocked`,
  `area_weights`, `open_fraction`, `passages`, `ellipsoid` and
  `shortest_path` are given to `multiorder_obstacle_distances`; `sigma_m`,
  `truncate` and `normalization` are given per operator, with
  `truncate * sigma_m <= max_distance_m` (otherwise a `ValueError`). The cost
  and the size of the distances grow with `max_distance_m` squared, so do not
  take it much larger than the widest operator needs. `multiorder_filter_operator`
  is these two functions called one after the other, so there is one code path.
- **Same operator as a direct build.** The operator has the same pairs in the
  same order and bit-identical weights as `multiorder_filter_operator` for the
  same arguments (tested for both corrections, both normalizations, with
  `blocked`, `open_fraction` and `passages`, on WGS84 and on the sphere).
  The reason is that the weights are computed from the same distances with the
  same operations. With `shortest_path="scipy"` against `"builtin"` the two
  routes agree to rounding, as before.
- **Holes with `correction="lattice"`.** A direct build searches up to
  `1.5 * radius`, and up to `3 * radius` for a source that has a hole or the
  edge of the set within reach, and drops a pair whose `D` or `D0` is longer
  (see above). If an operator for a small `sigma_m` were cut from the pairs of
  a large radius by distance alone, it would keep pairs across a hole whose
  detour is longer than three small radii (the hole acts as a barrier at the
  small width, not at the large one), and it would depend on `max_distance_m`.
  The distances therefore keep, per pair, the path through water `D` and the
  free path `D0`, and, per leaf, the distance to the nearest hole or edge
  (`rim_reach`); the operator applies the limits of its own radius to them.
  The result is exactly the direct build, including around holes (tested with
  random holes and with a wall of absent leaves whose detour lies between three
  small and three large radii). The cost is two more arrays of pairs (`D` and
  `D0`) and one per leaf (`rim_reach`) with `"lattice"`, and the stored search
  reaches up to `3 * max_distance_m` around holes. The equality rests on two
  facts: the shortest-path distance of a node within the limit does not depend
  on the limit (the same floating-point sums), and both back ends compare the
  limit with `<=`.
- **What the object records.** The leaves (`levels`, `cell_ids`), the settings
  (`correction`, `ellipsoid`, `max_distance_m`, `area_weights`), the search that
  was actually used (`shortest_path`, `"builtin"` or `"scipy"`, never `"auto"`)
  and the package `version`; `save` writes them all and `load` raises
  `ValueError` for a file that is not such an object or lacks an array. It is a
  frozen dataclass with read-only arrays. **An operator made from it follows the
  order of its leaves**: `distances.matches(levels, cell_ids)` tells whether
  two arrays are that leaf set in that order.
- **Distance from one leaf.** `distances.distances_from(i)` returns the leaves
  within `max_distance_m` of leaf `i` and the distance through water to each, in
  metres (the distance the kernel sees), for instance to interpolate a river
  temperature or a tide along the water. The first array is sorted and includes
  `i` itself. With `correction="lattice"` the value across an absent hole is
  the corrected straight distance, not a path through water; use
  `correction="none"` for the path.
- **Transpose.** `transpose_filter_operator(op)` returns the `FilterOperator`
  of the transposed matrix (also for the operators of `gaussian_filter_operator`
  and `radial_filter_operator`), so that
  `apply_filter_operator(v, *transpose_filter_operator(op))` is `A.T @ v`.
  `renormalize_missing=True` on a transposed operator is meaningful for
  `normalization="source"` (the rows of the transpose sum to one) and a
  different operation for `"present"`.
- **Costs measured on a user's leaf set** (not benchmarks of the library; one
  machine, one thread). On 15789 wet leaves, `sigma = 20 km` per day at hourly
  steps, `truncate=4`, `multiorder_filter_operator` took 71 s with the built-in
  search and 17 s with SciPy, and 4.7 GB (the user's figure; how the memory was
  read was not recorded). With the land kept as blocked leaves
  and `correction="lattice"` (19028 leaves) it took 109 s with SciPy and 517 s
  with the built-in search, and 14 GB. Every new `sigma_m` paid this again
  before; with the distances, only the cut and the weights are repeated (under a
  second on the synthetic set below).
- **A synthetic check** (not the user's set): a mixed set of levels 8 and 9
  with 9638 leaves, a hole and a blocked strip near 45 degrees north, three
  widths of 2, 3 and 4 cells, `truncate=4`, one thread, one machine. "Direct"
  is three calls of `multiorder_filter_operator`; "reuse" is one
  `multiorder_obstacle_distances` at the widest radius (4 x 4 cells) and three
  operators from it. Times are wall-clock seconds; memory is the peak resident
  set of the whole process in MiB (`getrusage`, scene setup included).

  | correction, search | direct, 3 builds | reuse: distances | reuse: distances + 3 operators | peak MiB, direct / reuse |
  |---|---|---|---|---|
  | `"none"`, SciPy | 10.1 s | 4.9 s | 5.5 s | 2523 / 1945 |
  | `"none"`, built-in | 42.0 s | 22.4 s | 22.9 s | 2624 / 2036 |
  | `"lattice"`, SciPy | 92.3 s | 46.4 s | 47.2 s | 9920 / 9541 |

  The saving is the two smaller radii, so it grows with the number of widths,
  and the distances at the widest radius cost about what the widest direct
  build costs. The built-in search is 4.6 times slower than SciPy for the
  distances with `"none"` (22.4 s against 4.9 s). Measured with a separate script
  that only makes the three direct builds, the peak was 3340 MiB (`"none"`,
  SciPy) and 10101 MiB (`"lattice"`, SciPy) for release 2026.11.1, and 2474
  and 9468 MiB for the code of this page.

## Leaf-set tools

The checks and queries that the operator relies on are public, for sets given
as `(levels, cell_ids)` or as `zuniq=`; lengths are in metres and areas in
square metres on `ellipsoid` (default `"WGS84"`).

```python
from healpix_analyse import (
    balance_leaves,
    leaf_adjacency,
    leaf_area,
    leaf_spacing,
    leaves_containing,
    validate_leaves,
)

validate_leaves(levels, cell_ids)  # None, or ValueError naming the leaves
levels, cell_ids = balance_leaves(levels, cell_ids)  # split until 2:1 balanced
first, second, edge = leaf_adjacency(levels, cell_ids)
index = leaves_containing(lon, lat, levels, cell_ids)  # -1: no leaf
spacing = leaf_spacing(levels, cell_ids)  # m to the nearest adjacent centre
area = leaf_area(levels)  # m2 per leaf
```

- `validate_leaves` raises on a duplicate, on a leaf inside another leaf, and on
  a 2:1 imbalance, in this order, naming the first leaves at fault. The
  neighbourhood is that of the operator: for a leaf of level `l`, the eight
  cells of level `l` around it (edge or corner) are looked up, and the leaf is
  too fine if one of them lies in a leaf two or more levels coarser.
- `balance_leaves` splits such coarse leaves into their four children until none
  is left. It never merges, covers the same area and returns a balanced set
  unchanged, so it is idempotent. The result is sorted by ZUNIQ code (and is a
  ZUNIQ array when `zuniq=` was given). `connectivity="edge"` balances edge
  contacts only, and the result may still fail `validate_leaves`.
- `leaves_containing` makes one `lonlat_to_healpix` call and one binary search
  per level present: `O(K * P * log N)` for `K` levels, `P` points and `N`
  leaves. The leaves must not overlap (not checked there).
- `leaf_spacing` is the geodesic distance from each leaf centre to the nearest
  adjacent leaf centre (`inf` for a leaf with no neighbour); its minimum,
  `leaf_spacing(...).min()`, is the number to compare `sigma_m` with. On a
  uniform set it equals the smallest `healpix_geo` distance to the eight
  neighbouring cells, which is within about 30 % of the cell size
  `sqrt(area)`. **Caveat:** the spacing is measured on `ellipsoid`, but the
  filter always measures the lengths between leaf centres on WGS84, even with
  `ellipsoid="sphere"` (the centres themselves follow `ellipsoid`). The
  comparison with `sigma_m` is therefore exact on WGS84 only; on the sphere the
  two differ by up to about 0.5 %. Making the filter follow `ellipsoid` is a
  follow-up, not part of these tools.
- `leaf_area` is the surface of the ellipsoid divided by `12 * 4**level`
  (`healpix_cell_area`), so the areas of a full set add up to the ellipsoid
  area.

## Building a leaf set

Three builders make a set of leaves for a region; they use no geometry, so the
caller's `cost` or `split` function is where positions (with the ellipsoid of
the grid, `"WGS84"`) and metres come in.

```python
from healpix_analyse import force_cells, optimal_leaves, refine_leaves

# the tree that minimises sum(cost) + penalty * number_of_leaves
levels, cell_ids = optimal_leaves(
    cost,  # cost(levels, cell_ids) -> array >= 0, EXTENSIVE (sums over area):
    # SSE = variance * number of sub-cells, not the variance itself
    region=cells_at_level_8,
    min_level=8,
    max_level=15,
    penalty=15.0,
    can_split=None,  # optional: False stops the descent in a cell
)

# a rule: split(levels, cell_ids) -> bool array, applied until nothing splits
levels, cell_ids = refine_leaves(levels, cell_ids, split=near_coast, max_level=15)

# keep the leaves that overlap known-water cells (level 12) at level 12 or finer
levels, cell_ids = force_cells(levels, cell_ids, cells=water12, cell_level=12, level=12)
```

- `cost` must be extensive: it adds up over area, like a sum of squared errors
  (the variance of a field in a cell times the number of its sub-cells). With
  the variance itself the children rarely cost less than the parent and the tree
  splits far too little (on the test field, not at all for the same penalty). Values within `1e-9 * max|cost|` below zero (rounding of
  variance formulas) are taken as 0.
- `optimal_leaves`: a cell with `cost <= 3 * penalty` cannot be split with
  profit (a split has at least four leaves of `penalty` each), so it is a leaf
  and its descendants are not evaluated (exact, up to the rounding of
  `3 * penalty`): `cost` is called once for every cell of the *candidate
  tree*, not for the `n_region * (4**(L + 1) - 1) / 3` cells of the full tree
  (`L = max_level - min_level`). Memory is about 35 bytes per candidate cell.
  On a region of 119 level-8 cells (3 degrees by 2.5) with `max_level=15` and a
  synthetic depth field, 3.7 thousand to 31 thousand of 2.6 million cells were
  evaluated for `penalty` from 1500 to 15. The full tree (a cost that never
  prunes, 247 level-8 cells down to level 15, 5.4 million cells) took 0.2 s
  for the dynamic programme and about 200 MB. With `balance=True` the
  balancing dominates time and memory beyond about 1e5 leaves (a noise cost on
  247 level-8 cells down to level 15: 0.4 s for the DP, 11 s for the whole call);
  speeding it up is a follow-up.
  The number of leaves does not increase with `penalty`; a tie keeps the
  coarser cell. Balancing then splits some leaves, so the balanced set is not
  the optimum any more (`balance=False` returns the optimum).
- `refine_leaves` evaluates the rule once for each leaf created, in one call
  per level (as `cost` and `can_split`), so a rule written for one level at a
  time works on a mixed-level start set; it must depend on the cell only. The
  start leaves are checked with `validate_leaves(..., balanced=False)`.
- `region` is given as NESTED ids of level `min_level` or as `region_zuniq`; the
  start leaves of `refine_leaves` and `force_cells` as `(levels, cell_ids)` or
  `zuniq=`. The output has the form of the input, sorted by ZUNIQ code.

## Values onto leaves

Generic helpers (`healpix_analyse.leaf_values`) that put gridded values on a
leaf set, for example the bathymetry of a level-14 map per leaf, or an ocean
model at level 10 read at each leaf:

```python
from healpix_analyse import (
    aggregate_to_leaves,
    field_to_leaves,
    raster_to_leaves,
    source_ids_for_leaves,
)

stats = aggregate_to_leaves(
    depth, 14, depth_ids, levels, cell_ids, thresholds={"deeper_20": 20.0}, valid=is_water
)
# stats["mean"], ["min"], ["max"], ["std"], ["count"], ["deeper_20"], ["valid_fraction"]
stats = raster_to_leaves(raster, lon, lat, levels, cell_ids, valid=is_water, fallback="nearest")
# parent cell, else the nearest cell centre that is valid at that time
res = field_to_leaves(
    temperature, 10, field_ids, levels, cell_ids, fallback="nearest", max_distance_m=20e3
)
res.values  # (time, n_leaves); res.distance_m, res.source_index: same shape
needed = source_ids_for_leaves(10, levels, cell_ids)  # subset a lazy field first
```

Leaves at or above the source level aggregate the source cells inside them;
finer leaves take the cell that contains them (count 1, std 0). Means are
unweighted means over cells (equal area) or over raster pixel centres (not
area means for a raster that is not equal-area).

`raster_to_leaves` tests pixel centres, so a leaf smaller than a pixel may get
none (`pixels == 0`). `fallback="nearest"` applies only to those leaves, and only
within `max_distance_m` of a pixel centre (default: one pixel diagonal, so leaves
outside the raster get nothing; `None` removes the bound): they take the
pixel whose centre is nearest to the leaf centre *whatever its validity*, then
`valid` applies, so a land leaf whose pixels are all invalid never gets a value.

`field_to_leaves` decides usable cells per leading index (valid and finite
there), so a `(time, depth, cells)` model that is NaN below the seabed is
searched among the cells usable at that depth. `"nearest"` means the nearest
cell *centre*, not the containing cell; `distance_m` lets the caller refuse far
matches (`max_distance_m` does it). The nearest search uses SciPy's
k-d tree when SciPy is installed (`pip install healpix-analyse[scipy]`), else
an exact NumPy index that is much slower on large sets (with a warning).

For a source at several levels, call `aggregate_to_leaves` per group of leaves
with the coarsest source level not coarser than the leaves; only the mean can
come from a coarser level (min, max, std, shares and `valid_fraction` are exact
only from the finest). Timings: see the changelog.

## Obstacles on leaves

An *obstacle* is a place that cannot be crossed: land for a marine animal,
water for a land animal, a mountain range for a vehicle. The rest is *open*.
`open_fraction` and `passages` come from polygons of the open area
(`open_polygons=`) or of the obstacles (`obstacle_polygons=`, the open area is
then their complement), in longitude and latitude degrees within
`[-180, 180]` (`shapely`; install the `obstacles` extra), or from a fine
HEALPix mask (`fine_is_open=` or `fine_is_obstacle=`). Everything is on
`ellipsoid` (default `"WGS84"`), in metres. The functions are in
`healpix_analyse.obstacles`. The example below follows a fish: water is open,
land is the obstacle.

```python
from healpix_analyse import (
    interpolate_around_obstacles,
    multiorder_obstacle_distances,
    renumber_passages,
    reachable_leaves,
    passages_from_polygons,
    open_fraction_from_cells,
    open_fraction_from_polygons,
)

wet = open_fraction_from_polygons(levels, cell_ids, open_polygons=polygons, refine=4)
# or: open_fraction_from_cells(levels, cell_ids, fine_ids, fine_level, fine_is_open)
contacts = passages_from_polygons(levels, cell_ids, open_polygons=polygons)
network = reachable_leaves(
    levels, cell_ids, open_fraction=wet, passages=contacts, containing=(lon, lat)
)  # the water body that holds the point; lakes and other basins drop out
contacts, new = renumber_passages(contacts, network)  # numbering of levels[network]
d = multiorder_obstacle_distances(
    levels[network],
    cell_ids[network],
    max_distance_m=2e5,
    open_fraction=wet[network],
    passages=contacts,
)
values = interpolate_around_obstacles(
    levels[network],
    cell_ids[network],
    passages=contacts,
    known_leaves=new[gauge_leaves],
    known_values=gauge_values,
    open_fraction=wet[network],
)
```

- `wet` is in `[0, 1]` and is `0` only where no water meets the leaf, so
  `wet[network]` is in `(0, 1]` as the distance functions need. The share is
  sampled with `4**refine` equal-area sub-cells per leaf (a deterministic
  midpoint rule: the share of the *area* on the ellipsoid, with an error of
  about `2**-refine` for each boundary crossing a leaf). A leaf that the water
  meets but whose samples all miss it (a river much narrower than a sub-cell)
  gets a floor of half a sub-cell, `0.5 / 4**refine`: it stays wet, and the
  mass can flow through it. The floor is not an estimate of the true share.
- Two leaves are joined when they share an edge (not a corner), the polygons meet
  the shared stretch of it, and water enters both leaves. Two leaves touching on
  land are not joined, and two water bodies that touch at a land vertex stay
  apart: an end of the edge is shortened by `end_margin` unless it lies strictly
  inside the water, so a river that covers a vertex is not cut. The result is the
  `passages` of the distance functions (positions, `first < second`); the
  positions refer to the leaves given, so renumber them with
  `renumber_passages` when you keep a subset, and the gauges with `new`.
- Polygon edges are straight in longitude and latitude: densify long edges
  (`shapely.segmentize`) so that they follow the parallel or geodesic that they
  stand for. Leaves across the antimeridian meet the water on the other side;
  give a polygon that crosses it as two polygons. Leaves that touch a pole are
  not handled reliably (opposite leaves at a pole meet only at a corner, so a
  meridional channel through the pole splits into two components).
- `interpolate_around_obstacles` solves the graph Laplacian on the contacts with
  conductance `width / length` (finite volumes: `length` is the centre-to-centre
  geodesic in metres, `width` the edge that the two leaves share, cut to the
  wet width `open_fraction * side` of a river narrower than the edge) and the
  gauges fixed. The result does not depend on the sizes of the leaves (a
  straight channel is linear in distance across a level change), only on the
  water graph, the centres and the sampled `open_fraction`. Linear in length on a
  chain of leaves, the gauge value beyond the last
  gauge, smooth (a maximum principle, no jump between neighbours) on water wider
  than a leaf, at junctions and around islands; `nan` where no gauge is
  connected. It needs only the leaves and the contacts, not the distances. Complex
  values are interpolated as amplitude and phase, the phase unwrapped from gauge
  to neighbouring gauge by the shorter arc: a phase that changes by half a turn
  or more between neighbouring gauges (M4, M6, long rivers) needs more gauges.
