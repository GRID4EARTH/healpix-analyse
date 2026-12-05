"""Export the geometry of the "hgnn" family (healpix-ai HealPixGNNAutoEncoder) for hpx-unet.

The graphs and the resampling matrices are read off the PyTorch model itself,
so that hpx-unet runs exactly its operators:

* ``hgnn_L{level}_s{order}_b{bins}_{idx,hop,dist,bin}.npy``: the neighbourhood
  of HealPixGraphConv (``neigh_index`` with -1 padding, ``hop``, ``dist``,
  ``orient_bin``), ``[N, M]``;
* ``hdown_L{level}_{norm}_{rows,cols,vals}.npy``: the model's HealPixDown
  (level -> level - 1) as a COO matrix, read by applying it to unit vectors;
* ``hup_L{level}_{rows,cols,vals}.npy``: its HealPixUp (level -> level + 1).

healpix-ai is imported from ``$HEALPIX_AI`` (default ``~/healpix-ai``); it needs the
healpix-analyse version it was written for (``PYTHONPATH=~/ha_hai`` on Pangeo)::

    PYTHONPATH=~/ha_hai python export_hgnn.py --out geom --nside 32 --levels 5 \
        --weight-norm l1 --second-order --bins 8
"""

import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def operator_coo(apply, n_in, n_out, chunk=1024):
    rows, cols, vals = [], [], []
    for s in range(0, n_in, chunk):
        e = min(n_in, s + chunk)
        eye = torch.zeros(e - s, n_in)
        eye[torch.arange(e - s), torch.arange(s, e)] = 1.0
        with torch.no_grad():
            y = apply(eye).reshape(e - s, n_out).double().numpy()
        j, i = np.nonzero(y)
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
    p.add_argument("--weight-norm", default="l1")
    p.add_argument("--second-order", action="store_true")
    p.add_argument("--bins", type=int, default=8)
    a = p.parse_args()
    sys.path.insert(0, HERE)
    from reference_models import build

    os.makedirs(a.out, exist_ok=True)
    cfg = dict(
        family="hgnn",
        nside=a.nside,
        levels=a.levels,
        features=[2] * a.levels,
        weight_norm=a.weight_norm,
        gnn=dict(second_order=a.second_order, orientation_bins=a.bins),
    )
    m = build(cfg)
    L0 = int(round(np.log2(a.nside)))
    order = 2 if a.second_order else 1
    for i, blk in enumerate(m.enc_convs):
        L = L0 - i
        c = blk.conv1
        stem = os.path.join(a.out, f"hgnn_L{L}_s{order}_b{a.bins}")
        np.save(stem + "_idx.npy", c.neigh_index.cpu().numpy().astype(np.int32))
        np.save(stem + "_hop.npy", c.hop.cpu().numpy().astype(np.int32))
        np.save(stem + "_dist.npy", c.dist.cpu().numpy().astype(np.float32))
        np.save(stem + "_bin.npy", c.orient_bin.cpu().numpy().astype(np.int32))
        print("graph", L, tuple(c.neigh_index.shape), flush=True)
    for i, d in enumerate(m.down_ops):
        L = L0 - i
        n = 12 * 4**L
        r, c_, v = operator_coo(lambda x: d(x)[0], n, n // 4)
        for k, arr in (("rows", r), ("cols", c_), ("vals", v)):
            np.save(os.path.join(a.out, f"hdown_L{L}_{a.weight_norm}_{k}.npy"), arr)
        print("down", L, len(v), flush=True)
    for j, u in enumerate(m.up_ops):
        L = L0 - (len(m.up_ops) - j)  # up_ops[0] starts from the coarsest level
        n = 12 * 4**L
        r, c_, v = operator_coo(lambda x: u(x)[0], n, 4 * n)
        for k, arr in (("rows", r), ("cols", c_), ("vals", v)):
            np.save(os.path.join(a.out, f"hup_L{L}_{k}.npy"), arr)
        print("up", L, len(v), flush=True)


if __name__ == "__main__":
    main()
