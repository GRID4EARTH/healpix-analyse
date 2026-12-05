"""Write PyTorch reference dumps for ``hpx-unet verify`` (equivalence tests).

For each case: the reference model (reference_models.py, healpix-analyse
layers) with its default initialisation, a random batch, a random cell mask;
it dumps the weights, the prediction, the masked-MSE loss, the gradient of
every trainable parameter and the parameters after one ``torch.optim.Adam``
step, plus a ``case.json`` for the Rust binary.

    python make_reference.py --out cases --geometry geom            # the default cases
    hpx-unet verify cases/*/case.json
"""

import argparse
import copy
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reference_models import build  # noqa: E402

CASES = {
    # healpix-ai HealPixGNNAutoEncoder (U-Net mode), run with PYTHONPATH=<its healpix-analyse>
    # and --geometry <export_hgnn.py output>: 1 level, 2 levels, small, the EGU26 configuration
    "hgnn_L1": dict(family="hgnn", features=4, levels=1, weight_norm="l1"),
    "hgnn_L2": dict(family="hgnn", features=[4, 8], levels=2, weight_norm="l1"),
    "hgnn_L2_plain": dict(
        family="hgnn",
        features=[4, 8],
        levels=2,
        weight_norm="l1",
        gnn=dict(operator="sage", orientation="none", edge_distance=False),
    ),
    # 5 levels: the max over ~20 neighbours has a few near-ties (5 rows of hgnn_small whose two
    # best messages differ by < 1e-6), which float32 rounding can flip; a flip reroutes the
    # gradient of everything upstream, so the gradients are compared at 1e-2
    "hgnn_small": dict(family="hgnn", features=[4, 8, 8, 12, 16], weight_norm="l1", tol_grad=1e-2),
    "hgnn_egu": dict(
        family="hgnn", features=[16, 32, 64, 128, 256], weight_norm="l1", tol_grad=1e-2
    ),
    # one level (double block + head), then two (adds Down, Up, concatenation)
    "heal_L1": dict(family="heal", features=4, levels=1),
    "heal_G2_L2": dict(family="heal", features=4, gauges=2, levels=2),
    "gcn_L1": dict(family="gcn", features=4, levels=1),
    "gat_L1": dict(family="gat", features=4, levels=1),
    "flat_L1": dict(family="flat", features=4, levels=1, flat_identity_channel=5),
    "flat_L2": dict(family="flat", features=4, levels=2),
    # full U-Nets (5 levels)
    "heal_G1_N8": dict(family="heal", features=8),
    "heal_G1_widths": dict(family="heal", features=[4, 8, 8, 12, 16]),
    "heal_G4_N4": dict(family="heal", features=4, gauges=4),
    "heal_G2_N4_k5_maxpool_l1_projref": dict(
        family="heal",
        features=4,
        gauges=2,
        kernel=5,
        down="maxpool",
        weight_norm="l1",
        gauge_type="projected_ref",
    ),
    "gcn_N8": dict(family="gcn", features=8),
    "gcn_widths": dict(family="gcn", features=[4, 8, 8, 12, 16]),
    "gat_N8": dict(family="gat", features=8),
    "gat_N12_heads3": dict(family="gat", features=12, gat_heads=3),
    # MaxPool2d on the smooth polar rows of the ring grid: a 1e-7 relative change of
    # the input moves the exact (float64) gradients of this model by up to 8e-4
    # (argmax switches), so its gradients are compared at 5e-3
    "flat_N8": dict(family="flat", features=8, flat_identity_channel=5, tol_grad=5e-3),
    "flat_N4_k5": dict(family="flat", features=4, kernel=5, flat_identity_channel=5),
}


class _CastOp(torch.nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, x):
        y, ids = self.op(x.float())
        return y.to(x.dtype), ids


def masked_mse(pred, y, mask):
    return (pred - y)[..., mask].pow(2).mean()


def run_case(name, spec, a):
    cfg = dict(
        nside=a.nside, levels=a.levels, in_channels=7, out_channels=1
    )  # spec may override levels
    spec = dict(spec)
    tol = {k: spec.pop(k) for k in ("tol_grad", "tol_forward") if k in spec}
    cfg.update(spec)
    out = os.path.join(a.out, name)
    os.makedirs(os.path.join(out, "weights"), exist_ok=True)
    os.makedirs(os.path.join(out, "expect"), exist_ok=True)
    torch.manual_seed(a.seed)
    model32 = build(cfg)
    K = 12 * a.nside**2
    g = torch.Generator().manual_seed(a.seed + 1)
    x = torch.randn(a.batch, 7, K, generator=g)
    y = torch.randn(a.batch, 1, K, generator=g)
    mask = torch.rand(K, generator=g) < 0.7
    for n, p in model32.named_parameters():
        if p.requires_grad:
            np.save(os.path.join(out, "weights", n + ".npy"), p.detach().numpy())
    if a.double:
        # the float64 copy of the same float32 weights and data: the exact
        # answer, against which both PyTorch float32 and hpx-unet are measured
        model = copy.deepcopy(model32).double()
        if cfg["family"] == "hgnn":
            # the old HealPixDown / HealPixUp of healpix-ai compute in float32 (their
            # weights are float32, as exported to hpx-unet): cast around them
            for ops in (model.down_ops, model.up_ops):
                for i, op in enumerate(ops):
                    ops[i] = _CastOp(op)
        x, y = x.double(), y.double()
        p32 = [(n, p) for n, p in model32.named_parameters() if p.requires_grad]
        pred32 = model32(x.float())
        masked_mse(pred32, y.float(), mask).backward()
    else:
        model = model32
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    pred = model(x)
    loss = masked_mse(pred, y, mask)
    loss.backward()
    if a.double:
        gmax = max(p.grad.abs().max().item() for _, p in params)

        def rel(got, want, floor=0.0):
            return float(
                (got.double() - want).abs().max() / max(want.abs().max().item(), floor, 1e-30)
            )

        err = {"prediction": rel(pred32.detach(), pred.detach())}
        err.update(
            {"grad " + n: rel(q.grad, p.grad, 1e-3 * gmax) for (n, p), (_, q) in zip(params, p32)}
        )
        with open(os.path.join(out, "torch_fp32_error.json"), "w") as fh:
            json.dump(err, fh, indent=1)
    np.save(os.path.join(out, "x.npy"), x.float().numpy())
    np.save(os.path.join(out, "y.npy"), y.float().numpy())
    np.save(os.path.join(out, "mask.npy"), mask.numpy())
    e = os.path.join(out, "expect")
    np.save(os.path.join(e, "pred.npy"), pred.detach().float().numpy())
    np.save(os.path.join(e, "loss.npy"), np.array([loss.item()], np.float32))
    for n, p in params:
        np.save(os.path.join(e, n + ".grad.npy"), p.grad.float().numpy())
    opt = torch.optim.Adam([p for _, p in params], lr=a.lr, weight_decay=a.weight_decay)
    opt.step()
    for n, p in params:
        np.save(os.path.join(e, n + ".step.npy"), p.detach().float().numpy())
    case = dict(
        model=cfg,
        geometry=os.path.relpath(a.geometry, out),
        weights="weights",
        x="x.npy",
        y="y.npy",
        mask="mask.npy",
        expect="expect",
        adam=dict(lr=a.lr, weight_decay=a.weight_decay),
        **tol,
    )
    with open(os.path.join(out, "case.json"), "w") as fh:
        json.dump(case, fh, indent=1)
    n_par = sum(p.numel() for _, p in params)
    print(f"{name}: {n_par} params, loss {loss.item():.6f}", flush=True)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", required=True)
    p.add_argument("--geometry", required=True, help="directory written by export_geometry.py")
    p.add_argument("--cases", nargs="+", default=[c for c in CASES if not c.startswith("hgnn")])
    p.add_argument("--nside", type=int, default=32)
    p.add_argument("--levels", type=int, default=5)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument(
        "--double", action="store_true", help="float64 reference (then rounded to float32)"
    )
    a = p.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    for c in a.cases:
        run_case(c, CASES[c], a)


if __name__ == "__main__":
    main()
