"""Export the geometry of the HEALPix layers for hpx-unet (run once per configuration).

hpx-unet reads the operators of healpix-analyse instead of recomputing them,
so that its layers are those of the PyTorch layers:

* ``conv_L{level}_k{k}_G{G}_{gauge}_{idx,w}.npy``: the tap stencil of
  ``HealPixConv(level, kernel_sz=k, n_gauges=G, gauge_type=gauge)``
  (``_tap_idx`` int32 and ``_tap_w`` float32, ``[P, 4, G, K]``);
* ``down_L{level}_{norm}_{rows,cols,vals}.npy``: ``HealPixDown(level,
  mode="smooth", weight_norm=norm)`` as a COO matrix ``[N_out, N_in]``;
* ``up_L{level}_{norm}_*``: ``HealPixUp(level, weight_norm=norm)`` (its
  ``up_norm`` normalisation folded into the matrix);
* ``graph_L{level}_{idx,rev}.npy``: the 9-slot neighbourhood of HealPixGCN /
  HealPixGAT;
* ``flat_ns{nside}_{togrid,tonest}_*``: the HEALPix <-> ring-grid transforms
  of the flat family (needs healpy).

The linear operators are read off by applying the PyTorch modules to the
unit vectors (in float64), so whatever backend or normalisation the module
uses is what is exported.

    python export_geometry.py --out geom --nside 32 --levels 5 --kernel 3 5 \
        --gauges 1 2 4 --gauge-type phi projected_ref --weight-norm l1 l2 --graph --flat
"""

import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def save(out, name, **arrays):
    for k, v in arrays.items():
        np.save(os.path.join(out, f"{name}_{k}.npy"), v)


def operator_coo(apply, n_in, n_out, chunk=1024, tol=0.0):
    """COO of the linear map ``apply([n, n_in]) -> [n, n_out]`` (float64)."""
    rows, cols, vals = [], [], []
    for s in range(0, n_in, chunk):
        e = min(n_in, s + chunk)
        eye = torch.zeros(e - s, n_in, dtype=torch.float64)
        eye[torch.arange(e - s), torch.arange(s, e)] = 1.0
        with torch.no_grad():
            y = apply(eye).reshape(e - s, n_out).numpy()  # y[j, i] = M[i, s + j]
        j, i = np.nonzero(np.abs(y) > tol)
        rows.append(i.astype(np.int32))
        cols.append((j + s).astype(np.int32))
        vals.append(y[j, i])
    r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    o = np.lexsort((c, r))
    return r[o], c[o], v[o].astype(np.float32)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", required=True)
    p.add_argument("--nside", type=int, default=32)
    p.add_argument("--levels", type=int, default=5)
    p.add_argument("--kernel", type=int, nargs="+", default=[3])
    p.add_argument("--gauges", type=int, nargs="+", default=[1])
    p.add_argument("--gauge-type", nargs="+", default=["phi"])
    p.add_argument("--weight-norm", nargs="+", default=["l2"])
    p.add_argument("--no-conv", action="store_true", help="skip the HealPixConv stencils")
    p.add_argument("--graph", action="store_true", help="GCN / GAT neighbourhoods")
    p.add_argument("--flat", action="store_true", help="HEALPix <-> grid transforms (healpy)")
    a = p.parse_args()

    from healpix_analyse import HealPixConv, HealPixDown, HealPixGCN, HealPixUp

    os.makedirs(a.out, exist_ok=True)
    L0 = int(round(np.log2(a.nside)))
    levels = [L0 - i for i in range(a.levels)]
    torch.set_grad_enabled(False)
    for L in levels:
        if not a.no_conv:
            for k in a.kernel:
                for G in a.gauges:
                    for gt in a.gauge_type:
                        conv = HealPixConv(
                            L, 1, 1, kernel_sz=k, n_gauges=G, gauge_type=gt, device="cpu"
                        )
                        save(
                            a.out,
                            f"conv_L{L}_k{k}_G{G}_{gt}",
                            idx=conv._tap_idx.cpu().numpy().astype(np.int32),
                            w=conv._tap_w.cpu().numpy().astype(np.float32),
                        )
                        print("conv", L, k, G, gt, tuple(conv._tap_idx.shape), flush=True)
        n = 12 * 4**L
        for wn in a.weight_norm:
            if L != levels[-1]:
                down = HealPixDown(
                    L, mode="smooth", weight_norm=wn, device="cpu", dtype=torch.float64
                )
                r, c, v = operator_coo(lambda x: down(x)[0], n, n // 4)
                save(a.out, f"down_L{L}_{wn}", rows=r, cols=c, vals=v)
                print("down", L, wn, len(v), flush=True)
            if L != levels[0]:
                up = HealPixUp(L, weight_norm=wn, device="cpu", dtype=torch.float64)
                r, c, v = operator_coo(lambda x: up(x)[0], n, 4 * n)
                save(a.out, f"up_L{L}_{wn}", rows=r, cols=c, vals=v)
                print("up", L, wn, len(v), flush=True)
        if a.graph:
            g = HealPixGCN(L, 1, 1).graph
            np.save(os.path.join(a.out, f"graph_L{L}_idx.npy"), g.idx.astype(np.int32))
            np.save(os.path.join(a.out, f"graph_L{L}_rev.npy"), g.rev.astype(np.int32))
            print("graph", L, flush=True)
    if a.flat:
        sys.path.insert(0, HERE)
        from reference_models import HealpixNestToRingGrid, RingGridToHealpixNest

        ns = a.nside
        K, H, W = 12 * ns * ns, 4 * ns - 1, 8 * ns
        tg = HealpixNestToRingGrid(ns, W=W, flip_lon=True)
        tn = RingGridToHealpixNest(ns, W=W, flip_lon=True)
        r, c, v = operator_coo(lambda x: tg(x), K, H * W, tol=1e-12)
        save(a.out, f"flat_ns{ns}_togrid", rows=r, cols=c, vals=v)
        r, c, v = operator_coo(lambda x: tn(x.reshape(-1, H, W)), H * W, K, tol=1e-12)
        save(a.out, f"flat_ns{ns}_tonest", rows=r, cols=c, vals=v)
        print("flat", ns, flush=True)


if __name__ == "__main__":
    main()
