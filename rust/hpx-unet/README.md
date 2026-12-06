# hpx-unet: a standalone GPU trainer for the HEALPix U-Nets

`hpx-unet` trains, on one NVIDIA GPU and without Python, the U-Nets used to
compare HEALPix gauge convolutions, graph networks and planar CNNs at equal
parameter count (the EGU spatial reconstruction task: monthly SST anomaly at
nside 32 from the wind of the same month). It runs the forward pass, the
backward pass, Adam with weight decay and the learning-rate schedule
(linear warm-up, then cosine decay). Each run is driven by one JSON file and
writes a results JSON and the test predictions.

Four families share one U-Net skeleton (encoder of double blocks and
down-sampling, decoder of up-sampling, concatenation with the skip and double
blocks, 1x1 head):

| family | double block (x2)                                                                                                                                                                                                                                   | between levels                                                | PyTorch reference                                             |
| ------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- | ------------------------------------------------------------- |
| `heal` | gauge convolution with G gauges sharing **one** kernel (HealPixConv geometry, `gauge_conv`) -> GroupNorm -> ReLU                                                                                                                                    | `HealPixDown` (smooth or maxpool, l1/l2 weights), `HealPixUp` | `UNetHA` (`python/reference_models.py`)                       |
| `gcn`  | `HealPixGCN` -> GroupNorm(4) -> ReLU                                                                                                                                                                                                                | same                                                          | `UNetHA(family="gcn")`                                        |
| `gat`  | `HealPixGAT` (heads <= 4) -> GroupNorm(4) -> ReLU                                                                                                                                                                                                   | same                                                          | `UNetHA(family="gat")`                                        |
| `flat` | periodic-longitude Conv2d -> GroupNorm -> ReLU on the `(4 nside - 1) x 8 nside` ring grid                                                                                                                                                           | MaxPool2d(2), bilinear upsampling                             | `UNetSST_FlatRect` of Healpix_UNET inside `Recon`             |
| `hgnn` | healpix-ai `HealPixGraphConv`: `(lin_self(x) + max over the 1st- and 2nd-order neighbours of lin_neigh(x) * edge weight) / (deg + 1)`, edge weight `1/(1+d) * sigmoid(orientation bin) * sigmoid(hop)`, -> GroupNorm -> GELU, residual 1x1 shortcut | HealPixDown (smooth), HealPixUp; **additive** skips           | healpix-ai `HealPixGNNAutoEncoder(latent_dim=-1)` (EGU26 GNN) |

The GCN and GAT layers use the true HEALPix neighbour graph (each cell and
its 8, or 7, NESTED neighbours), as in healpix-analyse, not the HealPixConv
taps.

## Build

```sh
cd rust/hpx-unet
cargo build --release          # no CUDA toolkit needed at build time
target/release/hpx-unet info   # GPU found, kernels compiled, cuBLAS loaded
```

At run time it needs the NVIDIA driver, NVRTC (`libnvrtc.so`) and cuBLAS
(`libcublas.so`) on the library path. A PyTorch or conda CUDA environment
provides both: `export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH`, or
the `nvidia/*/lib` directories of a pip PyTorch. `HPX_CUBLAS` can point to
the library file. The kernels are compiled by NVRTC for the GPU of the
machine when the program starts (about 1 s). If the CUDA version of the
build machine is unknown to `cudarc`, set `CUDARC_CUDA_VERSION` (for example
`13040`).

## Geometry (once per configuration)

The HEALPix operators are exported from healpix-analyse, so that hpx-unet
runs exactly the operators of the PyTorch layers: the HealPixConv tap
stencils, the HealPixDown/HealPixUp matrices, the neighbour graph and the
HEALPix <-> grid transforms of the flat family. The grid operators (flat
stencils, pooling, bilinear upsampling) are built in Rust.

```sh
python python/export_geometry.py --out geom --nside 32 --levels 5 --kernel 3 5 \
    --gauges 1 2 4 --gauge-type phi projected_ref --weight-norm l1 l2 --graph --flat
```

This takes 30 s on a laptop and writes 305 MB for nside 32. The flat transforms
need healpy. Training itself reads only these `.npy` files: there is no
Python at run time.

## Running

```sh
hpx-unet train run.json
```

### JSON schema

```jsonc
{
  "model": {
    "family": "heal", // "heal" | "gcn" | "gat" | "flat"
    "nside": 32,
    "levels": 5, // resolution levels (5: nside 32 -> 2)
    "features": 16, // N at every level, or one width per level: [8, 16, 16, 32, 32]
    "in_channels": 7, // default 7
    "out_channels": 1, // default 1 (the masked MSE handles one output map)
    "gauges": 1, // G (heal): G gauges share one kernel, G*N channels per level
    "kernel": 3, // 3 or 5 (heal, flat)
    "down": "smooth", // "smooth" | "maxpool" (HEALPix families)
    "weight_norm": "l2", // "l1" | "l2" (HealPixDown / HealPixUp)
    "gauge_type": "phi", // "phi" | "projected_ref"
    "gat_heads": null, // default: largest divisor of the width <= 4
    "flat_identity_channel": 5, // flat only: the Recon wrapper of egu_recon.py (null: plain output)
    "gnn": {
      // hgnn only (defaults shown); geometry from python/export_hgnn.py
      "operator": "gcn", // "gcn" (divide by degree + 1) | "sage"
      "aggregation": "max", // max only
      "second_order": true, // 1st + 2nd-order neighbours, hop embedding
      "orientation": "discrete", // "discrete" (embedding per orientation bin) | "none"
      "orientation_bins": 8,
      "edge_distance": true, // weight 1 / (1 + angular distance)
    },
  },
  "data": {
    "geometry": "geom", // export_geometry.py output
    "train": { "x": "x_train.npy", "y": "y_train.npy" }, // [n, C, K] and [n, 1, K], float32/64
    "valid": { "x": "x_valid.npy", "y": "y_valid.npy", "range": [0, 120] }, // optional sample slice
    "test": { "x": "x_test.npy", "y": "y_test.npy" }, // optional
    "mask": "ocean.npy", // [K] bool / 0-1: cells of the loss (optional: all)
  },
  "train": {
    "epochs": 150, // length of the LR schedule
    "max_epochs": null, // stop earlier (timing runs), schedule unchanged
    "batch": 16,
    "eval_batch": null, // default: batch
    "lr": 5e-4,
    "weight_decay": 1e-6, // torch.optim.Adam (L2 added to the gradient)
    "warmup_epochs": 3, // linear warm-up, then cosine to 0 at the last step
    "seed": 0,
    "tf32": false, // TF32 tensor cores in the GEMMs (faster, ~1e-3 relative error)
    "schedule": "warmup_cosine", // | "constant"
    "clip_grad_norm": null, // e.g. 1.0: torch.nn.utils.clip_grad_norm_ before each step
    "select": "best", // weights kept at the end: "best" (validation) | "last" epoch
  },
  "init_weights": null, // directory of <state_dict key>.npy (PyTorch layout)
  "output": {
    "results": "run.result.json",
    "pred_test": "pred_test.npy", // [n_test, 1, K] float32, best-validation weights
    "weights": null, // directory: best weights as <state_dict key>.npy
    "pred_valid": null, // [n_valid, 1, K] predictions with the kept weights
  },
}
```

Relative paths are resolved from the directory of the JSON file. NaNs in the
inputs and targets are replaced by 0, as in `egu_recon.py`.

The results JSON holds `params`, `history.train` and `history.valid` (loss per
epoch), `best_epoch` and `valid_mse` (the best validation epoch's weights are
kept), `test_mse`, `test_rmse`, `clim_mse` and `test_r2`
(`1 - mse / mean(y^2)` on the mask), `sec_per_epoch` (median over the epochs
after the first, training plus validation), `epoch_seconds`, `peak_mem_mib`
and `peak_mem_mib_without_data`, and the GPU name.

The weights are saved and loaded under the `state_dict` names of the PyTorch
models, in their layouts, so a model can move between the two
implementations.

## Equivalence with PyTorch

```sh
python python/make_reference.py --double --out cases --geometry geom
hpx-unet verify cases/*/case.json
# or both steps and the geometry: bash python/run_equivalence.sh WORKDIR
cargo test --release   # host-side unit tests (layouts, sparse transposes, npy); no GPU
```

`make_reference.py` builds each reference model with its default
initialisation, a random batch and a random cell mask. It then computes the
prediction, the masked-MSE loss, the gradient of every trainable parameter
and one Adam step, in float64, from the float32 weights and data. `hpx-unet
verify` loads the same weights and batch and compares, for every array,
`max |diff| / max |ref|`. For gradients, `max |ref|` is floored at 1e-3 of the
model's largest gradient, because a gradient that is zero analytically is
float noise on both sides. The same metric is printed for PyTorch float32
against the float64 answer.

The 16 cases cover single blocks (1 level), two levels (Down, Up,
concatenation) and full 5-level U-Nets: heal with G = 1, 2, 4, kernels 3 and
5, smooth and maxpool, l1 and l2, phi and projected_ref, unequal widths; GCN;
GAT with 2, 3 and 4 heads; flat with kernels 3 and 5.

Results on an NVIDIA A10 (nside 32, batch 2, healpix-analyse 1d20405,
PyTorch 2.13): `ALL PASSED`. The largest relative error per case:

| case                                       | prediction |  gradients | PyTorch fp32, gradients | Adam update |
| ------------------------------------------ | ---------: | ---------: | ----------------------: | ----------: |
| heal, 1 level (417 params)                 |     2.2e-7 |     3.3e-7 |                  2.9e-6 |      3.0e-5 |
| heal G2, 2 levels                          |     7.4e-7 |     1.3e-6 |                  3.1e-6 |      1.2e-4 |
| heal G1 N8 (5 levels)                      |     1.6e-6 |     3.5e-6 |                  4.3e-6 |      3.0e-5 |
| heal G1, widths [4, 8, 8, 12, 16]          |     2.6e-6 |     1.6e-5 |                  6.0e-6 |      6.0e-5 |
| heal G4 N4                                 |     8.2e-7 |     4.3e-6 |                  5.7e-6 |      1.2e-4 |
| heal G2 N4, k5, maxpool, l1, projected_ref |     2.6e-6 |     7.7e-6 |              **1.4e-3** |      3.0e-5 |
| gcn, 1 level / N8 / widths                 |  <= 1.2e-6 |  <= 2.4e-4 |               <= 2.5e-4 |      3.0e-5 |
| gat, 1 level / N8 / N12 with 3 heads       |  <= 9.2e-7 |  <= 1.7e-5 |               <= 1.5e-4 |   <= 1.2e-4 |
| flat, 1 level / 2 levels / N4 k5           |  <= 2.7e-6 |  <= 1.3e-5 |               <= 3.7e-5 |   <= 3.6e-5 |
| flat N8                                    |     3.9e-6 | **2.9e-3** |                  1.2e-5 |      3.0e-5 |

hpx-unet is as close to the exact answer as PyTorch float32 is. Two entries
reach 1e-3, one on each side. Both come from max pooling, where a gradient
changes discontinuously when the argmax of a pool switches. A relative change
of 1e-7 of the input moves the exact float64 gradients of the flat N8 model by
up to 8e-4 (the MaxPool2d windows on the very smooth polar rows of the ring
grid hold near-ties). The `flat_N8` case is therefore checked at 5e-3. The
Adam update is checked from the reference gradients, so the optimiser is
tested alone. hpx-unet's own first step `~ lr * sign(g)` would flip wherever a
gradient is at the noise level.

The CUDA-graph training loop (below) gives bit-identical loss histories to the
step-by-step loop (`HPX_NO_GRAPH=1`).

## Benchmark

`python/bench.py` times one epoch with the shape of the EGU runs: 781
training and 120 validation samples, 7 input maps, nside 32, batch 8,
validation after every epoch, with the same optimiser and schedule on both
sides. The PyTorch loop is the one of `egu_recon.py` with the reference
models of `python/reference_models.py`: healpix-analyse `gauge_conv` (Triton,
IEEE fp32), `HealPixDown`/`HealPixUp`, the fused `HealPixGCN`/`HealPixGAT`,
and the Healpix_UNET flat U-Net (cuDNN). Each figure is the median over epochs
2 to 4. Both implementations ran on the same NVIDIA A10 (24 GB) in the same
session, with nothing else on the GPU. Peak memory excludes the dataset
(`torch.cuda.max_memory_allocated` minus the data; `peak_mem_mib_without_data`).

| model        |    params | PyTorch s/epoch | hpx-unet s/epoch | speed-up | hpx-unet TF32 s/epoch | speed-up | peak MiB PyTorch / hpx-unet |
| ------------ | --------: | --------------: | ---------------: | -------: | --------------------: | -------: | --------------------------: |
| heal G1 N8   |    12,897 |            1.93 |             0.50 |     3.9x |                  0.47 |     4.1x |                   336 / 129 |
| heal G1 N32  |   196,737 |            1.93 |             1.42 |     1.4x |                  1.37 |     1.4x |                   475 / 387 |
| heal G1 N128 | 3,109,377 |           11.80 |             8.90 |     1.3x |                  5.80 |     2.0x |                 1082 / 1462 |
| heal G4 N8   |    50,073 |            3.08 |             1.02 |     3.0x |                  0.99 |     3.1x |                   550 / 405 |
| heal G4 N32  |   780,897 |           12.26 |             4.01 |     3.1x |                  3.11 |     3.9x |                 1129 / 1194 |
| gcn N8       |     1,841 |            1.59 |             0.25 |     6.4x |                  0.23 |     6.9x |                    314 / 86 |
| gcn N32      |    23,489 |            1.77 |             0.63 |     2.8x |                  0.61 |     2.9x |                   406 / 305 |
| gcn N128     |   352,001 |            4.01 |             2.37 |     1.7x |                  2.10 |     1.9x |                  975 / 1186 |
| gat N8       |     2,129 |            2.80 |             0.61 |     4.6x |                  0.60 |     4.7x |                   344 / 192 |
| gat N32      |    24,641 |            3.18 |             1.36 |     2.3x |                  1.34 |     2.4x |                   498 / 423 |
| gat N128     |   356,609 |            5.38 |             3.82 |     1.4x |                  3.55 |     1.5x |                 1506 / 1351 |
| flat N8      |    12,897 |            4.61 |             1.32 |     3.5x |                  1.28 |     3.6x |                   191 / 389 |
| flat N32     |   196,737 |            7.28 |             3.83 |     1.9x |                  3.49 |     2.1x |                  702 / 1066 |
| flat N128    | 3,109,377 |           17.95 |            23.78 | **0.8x** |                 14.25 |     1.3x |                 2768 / 3818 |

The TF32 column (`"tf32": true`) uses the tensor cores in the GEMMs. That is
also what PyTorch does by default for the cuDNN convolutions of the flat
family, so for `flat` it is the like-for-like column. For `heal`, the
reference runs the Triton kernel in IEEE fp32 (`allow_tf32` is off by default
for matmuls).

What is faster, and why:

- **Small and medium models (N <= 32), all families: 1.4x to 6.9x.** In
  PyTorch these models are bound by the Python and launch overhead of hundreds of
  small operations per step, plus a `loss.item()` synchronisation per step.
  hpx-unet launches fused kernels from Rust and keeps the data, batches and
  loss accumulators on the GPU. It reads the losses once per epoch and
  allocates every buffer once.
- **G = 4: 3x to 3.9x.** The G gauges share one kernel, so the channel mixing
  is done once (one GEMM) for all gauges, and only the stencil gather is per
  gauge. The Triton gather-GEMM does G times more multiply-adds.
- **Graph networks: 1.4x to 6.9x.** The GCN propagation is a fixed fan-in
  (9-slot ELL) gather. The GAT runs its softmax and its attention gradients in
  dedicated kernels, with one warp per (cell, head) for wide heads.

What is not faster, and why:

- **Large models, IEEE fp32 (heal N128 1.3x, gcn/gat N128 1.4-1.7x).** Here
  the time goes to the dense channel mixing (cuBLAS SGEMM, about 57 % of a
  heal N128 step at about 11 TFLOPS) and to memory traffic. TF32 helps most
  here (heal N128 2.0x).
- **flat N128: 0.8x in IEEE, 1.3x with TF32.** The tap convolution runs as a
  GEMM followed by a stencil gather. It materialises the `P * Cout` products
  of every input cell (`Y`, 1.2 GB for flat N128), which is memory-bound. On a
  regular grid, cuDNN's implicit-GEMM convolutions avoid that traffic.
- **Peak memory** is higher than PyTorch's for the flat family at every N
  (up to 2x) and for heal / gcn at N128 (up to 35 %). hpx-unet keeps a
  gradient buffer for every activation, plus the `Y` scratch buffer, and frees
  nothing during a run.

CUDA graphs (one per batch size, captured on its second use) cut the step time
by only ~5 % (heal G1 N8: 0.525 -> 0.500 s/epoch). Even the smallest models
are bound by GPU work, not by launches, once the Python loop is gone.

## The hgnn family (EGU26 oriented GNN)

`hgnn` is the healpix-ai `HealPixGNNAutoEncoder` in U-Net mode
(`latent_dim=-1`), the GNN of the EGU26 SST experiments: widths
[16, 32, 64, 128, 256], GCN normalisation, max aggregation over the first- and
second-order neighbours, 8 discrete orientation bins, edge distance
weights, smooth l1 Down (502,401 parameters). Its graphs and Down/Up matrices
are read off the PyTorch model (`python/export_hgnn.py`). The neighbour
message `lin_neigh(x)` is linear in the source node, so hpx-unet computes it
once per node (one GEMM) instead of once per edge, then takes the weighted
maximum in one kernel that stores the argmax (u8) for the backward pass.

**Equivalence** (`make_reference.py --double --cases hgnn_L1 hgnn_L2
hgnn_L2_plain hgnn_small hgnn_egu`, healpix-ai fdff5a5): `ALL PASSED`.
Predictions agree to <= 1.3e-6 in every case. Gradients agree to 1e-5 to
1.7e-4 for one and two levels. The 5-level models reach 3.9e-3 (small) and
5.4e-3 (EGU configuration), where PyTorch float32 itself reaches 2e-3
against float64. As with max pooling, the cause is the max aggregation: a
handful of cells whose two best messages differ by less than 1e-6 switch
argmax under float32 rounding (there are no exact ties, and both sides pick
the first index on a tie). A relative change of 1e-7 of the input moves the
exact float64 gradients of the EGU model by 2e-3. These two cases are checked
at 1e-2.

**EGU protocol, full run.** Same data (`load_egu`: 624 training and 156
validation months), seed 42, the PyTorch initial weights for that seed, Adam
lr 1e-3 with weight decay 1e-3 (L2, as `torch.optim.Adam`), constant LR,
batch 8, `clip_grad_norm` 1.0, 100 epochs, weights of the last epoch, scored
with `mse_pred` (per calendar month, after the inverse anamorphosis) on the
validation set. The batch order cannot follow `torch.randperm`, so the two
runs are statistically, not bitwise, comparable.

|                            | PyTorch (healpix-ai) | hpx-unet |
| -------------------------- | -------------------: | -------: |
| train loss, epoch 99       |               0.7491 |   0.7522 |
| validation loss, epoch 99  |               0.7934 |   0.7927 |
| validation `mse_pred` (K²) |               0.2368 |   0.2328 |
| s/epoch (NVIDIA A10)       |                 29.2 |     1.77 |
| 100 epochs                 |               2917 s |    179 s |

hpx-unet reproduces the PyTorch score and trains 16.5x faster (peak GPU
memory 1.4 GB). The PyTorch time is the one logged by its own 100-epoch run;
the hpx-unet time was measured with nothing else on the GPU and confirmed by a
separate 3-epoch run (1.77 s/epoch). Most of the PyTorch time goes to the
per-edge message computation and the scatter-max over ~20 edges per node.

## Design

- **GPU stack: cudarc (driver API, NVRTC) + cuBLAS SGEMM + ~40 hand-written
  CUDA kernels** (`src/kernels.cu`, compiled by NVRTC for the device at start
  up; cuBLAS loaded at run time). The cost of these networks lies in sparse
  gathers specific to HEALPix: stencil taps, Down/Up resampling, the 9-slot
  graph. No framework provides those fused. With burn or candle they would
  still be custom kernels, and candle's custom-kernel path is itself cudarc.
  Plain cudarc keeps one stream, no allocator and no runtime between the loop
  and the kernels. burn and candle were **not** benchmarked: this choice rests
  on that argument and on the measured result above, not on a comparison.
- **Channel-last activations** `[B * K, C]`: every gather is coalesced along
  the channels, and every channel mixing is one GEMM over all the rows of the
  batch.
- **Tap convolution** (heal and flat): `Y = X W` (one GEMM, shared by the G
  gauges), then `out[k, g] = sum_p sum_j w[p, j, g, k] Y[idx[p, j, g, k], p]`
  (`tap_gather4`). Its adjoint is a gather on the transposed stencil, stored
  in CSR form (`tap_scatter4`): no atomics, deterministic.
- **Down / Up / graph propagation / grid transforms**: fixed fan-in ELL
  gathers, with their adjoints stored as ELL too.
- **GroupNorm + ReLU** fused (chunked channel statistics, float64
  finalisation). Its backward is computed in place in the gradient buffer.
- **Adam** as one kernel over all parameters, which live in one flat buffer.
  The learning-rate table and the step counter are on the GPU, so a whole
  training step (batch gather, forward, loss, backward, Adam) replays as one
  CUDA graph.
- `HPX_PROFILE=1` prints the synchronised time of every kernel and GEMM
  shape. `HPX_GPU_SYNC=1` synchronises after every launch (errors name their
  kernel). `HPX_NO_GRAPH=1` turns the CUDA graphs off.

## Limits and next steps

- **Fused implicit-GEMM tap convolution** (forward, input gradient and weight
  gradient without materialising `Y`). This is the next step for N >= 32 and
  for the flat family. From the profiles, the gather and scatter of `Y` and
  of its gradient alone take about 30 % of a heal N32 step.
- The geometry is exported from healpix-analyse by Python (once per
  configuration). Porting the HealPixConv stencil and the HealPixDown smooth
  kernel to Rust would remove that step. The export was kept so that the
  operators stay those of the PyTorch layers.
- One output map (the masked MSE). Full-sphere domains only. No oriented GAT.
  No `missing="local_mean"` convolution.
- hgnn: max aggregation and discrete orientation only (no sum/mean
  aggregation, no continuous orientation), U-Net mode only (no latent
  bottleneck).
- Sweeps: a small model does not fill an A10 (heal G1 N8 takes about 5 ms per
  step). Several `hpx-unet train` processes on one GPU raise the sweep
  throughput.
- The initialisation follows torch's distributions but not torch's random
  stream, so a run is not bit-identical to a PyTorch run with the same seed.
