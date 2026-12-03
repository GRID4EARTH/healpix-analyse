# Graph layers — GCN and GAT on the HEALPix neighbour graph

Two graph layers on the true HEALPix neighbourhood, on the full sphere or on
a regional domain:

- `HealPixGCN`: isotropic graph convolution (Kipf & Welling),
  `Y = W (D^-1/2 (A + I) D^-1/2 X) + b`;
- `HealPixGAT`: graph attention (Veličković et al.), multi-head, attention
  from the node features; optionally *oriented*, where the attention also
  sees the direction of each neighbour.

Both take `[B, C_in, N]` tensors (batch, channels, cells in the order of
`cell_ids`, NESTED on the full sphere) and return `[B, C_out, N]`.

```{include} ../_generated/glance/graph_layers.md
```

## The graph

The neighbourhood of a cell is the cell itself and its immediate NESTED
neighbours, as returned by `healpix_geo.nested.neighbours`: 8 neighbours,
or 7 for the 24 cells that touch one of the 8 vertices where only three base
cells meet. The layers read the cells themselves, with no stencil and no
interpolation. This is the difference with {doc}`convol` and with
`HealPixNeighbourhoodAttention` ({doc}`attention`), which read a square
stencil of taps in the tangent plane by bilinear interpolation: a GCN on
those taps would be a square-stencil convolution with tied weights, not a
graph convolution.

On a regional domain the neighbours outside the domain are dropped, and the
degrees are those of the domain graph. The relation is symmetrised, so the
operator `D^-1/2 (A + I) D^-1/2` of the GCN is symmetric.

Internally the graph is a dense `[N, 9]` table: slot 0 is the cell itself,
and a missing neighbour points to the cell with a weight of 0 (GCN) or a
`-inf` logit (GAT).

## HealPixGCN

```python
from healpix_analyse import HealPixGCN

gcn = HealPixGCN(level=5, in_channels=8, out_channels=16)  # full sphere
y = gcn(x)  # x [B, 8, 12 * 4**5] -> y [B, 16, 12 * 4**5]
```

One weight matrix `[C_out, C_in]` and a bias: the same weight for every
neighbour. The propagation runs on the side with fewer channels (before the
channel mixing when `C_in <= C_out`, after it otherwise). `gcn.propagate(x)`
applies `D^-1/2 (A + I) D^-1/2` alone.

## HealPixGAT

```python
from healpix_analyse import HealPixGAT

gat = HealPixGAT(level=5, in_channels=8, out_channels=16)  # 4 heads of 4
y = gat(x)
```

For each cell `p` and each cell `q` of its neighbourhood (itself included):

```text
Wh     = x W                                    W [heads, C_in, head_dim]
e_pq   = LeakyReLU_0.2(a_src . Wh_q + a_dst . Wh_p)
out_p  = sum_q softmax_q(e_p)_q Wh_q + bias      heads concatenated
```

`heads` defaults to the largest divisor of `out_channels` that is at most 4.

With `oriented=True`, a learned function of the direction `theta_pq` of the
neighbour is added to the logit: `theta_pq` is the angle from the local east
(the direction of increasing longitude) towards north, and
`f_h(theta) = sum_m c_hm cos(m theta) + s_hm sin(m theta)` for
`m = 1..n_harmonics` (2 by default), with one more learned logit for the
self loop. The coefficients start at zero, so an oriented layer starts as the
plain GAT.

## Backends

`backend="auto"` (the default) picks:

- on CUDA, for float32, float16 and bfloat16 data (and under
  `torch.autocast`), fused Triton kernels with fp32 accumulation:
  - GCN: one kernel gathers the 9 cells and sums them with their weights.
    The operator is symmetric, so the backward is the same kernel.
  - GAT forward: one kernel computes the 9 logits, an online softmax and the
    weighted sum for each cell and all heads at once. It stores the output
    and the log-sum-exp per cell and head.
  - GAT backward: one kernel, with no atomics and no per-edge tensor. Each
    cell visits its 9 slots once and handles each edge in both directions,
    since the graph is symmetric.
- elsewhere, PyTorch:
  - GCN: on CPU, one sparse CSR product (`torch.sparse.mm`, multithreaded);
  - GAT: the attention matrix is block-diagonal over batch and heads, a CSR
    matrix with 9 entries per row. The forward is one sparse product; the
    backward is one sampled product (`torch.sparse.sampled_addmm`) and one
    sparse product.
  - These paths run in float32 (float64 for float64 data), outside autocast,
    and serve as the reference for float64.

## Performance

`benchmarks/benchmark_graph.py` compares the layers with two plain
PyTorch versions of the same operators on the same graph (`gather`: the
`[B, C, N, 9]` gather materialised, as in the layers of the SST forecasting
experiments; `edges`: an edge list with `index_add_` and a scatter softmax).
It reports the time of a training step (forward and backward) and, on CUDA,
its peak memory. Level 5 (12 288 cells), batch 16,
`in_channels = out_channels = C`, float32.

On an NVIDIA L4 (Triton kernels; median of 50 steps, in milliseconds). The
GPU was shared with another job during the measurement: absolute times varied
by up to a factor of 2 between runs, while the ratios between the variants
held.

| C | GCN | GCN gather | GCN edges | GAT | GAT oriented | GAT gather | GAT edges |
|---|---|---|---|---|---|---|---|
| 8 | 2.8 | 20 | 21 | 3.6 | 4.1 | 35 | 40 |
| 16 | 3.5 | 41 | 42 | 4.5 | 7.4 | 55 | 49 |
| 32 | 7.7 | 79 | 79 | 13 | 13 | 98 | 68 |
| 64 | 16 | 161 | 164 | 24 | 24 | 191 | 109 |
| 128 | 35 | 326 | 325 | 24 | 52 | 371 | 194 |

Peak memory of the step on the L4 (MiB):

| C | GCN | GCN gather | GCN edges | GAT | GAT oriented | GAT gather | GAT edges |
|---|---|---|---|---|---|---|---|
| 8 | 36 | 125 | 120 | 57 | 89 | 270 | 402 |
| 16 | 72 | 245 | 240 | 105 | 124 | 456 | 636 |
| 32 | 144 | 485 | 480 | 201 | 206 | 828 | 1104 |
| 64 | 288 | 965 | 960 | 393 | 397 | 1572 | 2040 |
| 128 | 576 | 1925 | 1920 | 777 | 782 | 3057 | 3912 |

On CPU (Intel i7-13800H, 10 threads; median of 3 steps, in milliseconds):

| C | GCN | GCN gather | GCN edges | GAT | GAT gather | GAT edges |
|---|---|---|---|---|---|---|
| 8 | 17 | 45 | 52 | 119 | 112 | 337 |
| 16 | 31 | 88 | 113 | 146 | 172 | 494 |
| 32 | 78 | 174 | 234 | 177 | 291 | 642 |
| 64 | 183 | 383 | 484 | 332 | 550 | 1057 |
| 128 | 425 | 769 | 1083 | 478 | 1133 | 2269 |

## Notes

- The layers are the operators only: add the norm, the activation and the
  residual around them.
- NaN is not handled: fill the missing cells (for example with zeros and a
  validity channel) before the layer.
- The GAT backward does not support a second derivative (`create_graph=True`);
  the GCN does.
