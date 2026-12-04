"""Benchmark hpx-unet against the PyTorch models (same task shape, same loop).

The task has the shape of the EGU reconstruction runs: nside 32 (12288
cells), 7 input maps, 1 output map, an ocean-like mask, 781 training and 120
validation samples, batch 8.  The data are synthetic (timings do not depend
on the values).

    python bench.py data --out D                    # synthetic .npy files + mask
    python bench.py configs --data D --geometry G --out C [--epochs 4]
    python bench.py torch --data D --family heal --N 8 --G 1 [--epochs 4]   # one PyTorch timing (JSON line)
    hpx-unet train C/heal_G1_N8.json                                       # one Rust timing

The PyTorch loop is the one of egu_recon.py: Adam with weight decay,
LambdaLR warm-up + cosine, ``loss.item()`` every step, the validation loss
after every epoch; seconds per epoch = median over the epochs after the first.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NSIDE, K, CIN = 32, 12 * 32**2, 7
SETS = {"train": 781, "valid": 120, "test": 120}

GRID = (
    [("heal", 1, n) for n in (8, 32, 128)]
    + [("heal", 4, n) for n in (8, 32)]
    + [("gcn", 1, n) for n in (8, 32, 128)]
    + [("gat", 1, n) for n in (8, 32, 128)]
    + [("flat", 1, n) for n in (8, 32, 128)]
)


def name_of(fam, G, N):
    return f"{fam}_G{G}_N{N}" if fam == "heal" else f"{fam}_N{N}"


def cmd_data(a):
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    for s, n in SETS.items():
        x = rng.standard_normal((n, CIN, K), dtype=np.float32)
        y = rng.standard_normal((n, 1, K), dtype=np.float32) * 0.5 + 0.3 * x[:, :1]
        np.save(os.path.join(a.out, f"x_{s}.npy"), x)
        np.save(os.path.join(a.out, f"y_{s}.npy"), y.astype(np.float32))
    np.save(os.path.join(a.out, "mask.npy"), rng.random(K) < 0.7)
    print("data in", a.out)


def model_cfg(fam, G, N):
    m = dict(family=fam, nside=NSIDE, levels=5, features=N, in_channels=CIN, out_channels=1)
    if fam == "heal":
        m["gauges"] = G
    if fam == "flat":
        m["flat_identity_channel"] = 5
    return m


def cmd_configs(a):
    os.makedirs(a.out, exist_ok=True)
    d = os.path.abspath(a.data)
    for fam, G, N in GRID:
        nm = name_of(fam, G, N)
        cfg = dict(
            model=model_cfg(fam, G, N),
            data=dict(
                geometry=os.path.abspath(a.geometry),
                mask=os.path.join(d, "mask.npy"),
                **{
                    s: dict(x=os.path.join(d, f"x_{s}.npy"), y=os.path.join(d, f"y_{s}.npy"))
                    for s in ("train", "valid")
                },
            ),
            train=dict(
                epochs=150,
                max_epochs=a.epochs,
                batch=8,
                lr=5e-4,
                weight_decay=1e-6,
                seed=0,
                warmup_epochs=3,
            ),
            output=dict(results=os.path.join(os.path.abspath(a.out), nm + ".result.json")),
        )
        with open(os.path.join(a.out, nm + ".json"), "w") as fh:
            json.dump(cfg, fh, indent=1)
    print(len(GRID), "configs in", a.out)


def cmd_torch(a):
    import torch

    sys.path.insert(0, HERE)
    from reference_models import build

    dev = torch.device("cuda")
    torch.manual_seed(0)
    xt = torch.as_tensor(np.load(os.path.join(a.data, "x_train.npy")), device=dev)
    yt = torch.as_tensor(np.load(os.path.join(a.data, "y_train.npy")), device=dev)
    xv = torch.as_tensor(np.load(os.path.join(a.data, "x_valid.npy")), device=dev)
    yv = torch.as_tensor(np.load(os.path.join(a.data, "y_valid.npy")), device=dev)
    ocean = torch.as_tensor(np.load(os.path.join(a.data, "mask.npy")), device=dev)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    model = build(model_cfg(a.family, a.G, a.N), device=dev)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=5e-4, weight_decay=1e-6
    )
    bs, Ntr = 8, xt.shape[0]
    spe = math.ceil(Ntr / bs)
    steps, warm = 150 * spe, 3 * spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s / steps, 1.0))),
    )

    def mse(p, y):
        return (p - y)[..., ocean].pow(2).mean()

    times = []
    for ep in range(a.epochs):
        te = time.time()
        model.train()
        perm = torch.randperm(Ntr, device=dev)
        tl = 0.0
        for i in range(0, Ntr, bs):
            idx = perm[i : i + bs]
            loss = mse(model(xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item()
        model.eval()
        with torch.no_grad():
            p = torch.cat([model(xv[i : i + bs]) for i in range(0, xv.shape[0], bs)])
            vl = mse(p, yv).item()
        torch.cuda.synchronize()
        times.append(time.time() - te)
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    rec = dict(
        impl="pytorch",
        family=a.family,
        G=a.G,
        N=a.N,
        params=n_par,
        sec_per_epoch=float(np.median(times[1:])),
        epoch_seconds=times,
        peak_mem_mib=peak,
        train_loss=tl / spe,
        valid_loss=vl,
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
    )
    print("BENCH", json.dumps(rec), flush=True)


def cmd_table(a):
    """Markdown table from <dir>/<name>.rust.json, <name>.rust_tf32.json and torch.jsonl."""
    torch_rows = {}
    with open(os.path.join(a.dir, "torch.jsonl")) as fh:
        for line in fh:
            r = json.loads(line.split("BENCH", 1)[-1])
            torch_rows[name_of(r["family"], r["G"], r["N"])] = r
    print(
        "| model | params | PyTorch s/epoch | hpx-unet s/epoch | speed-up | hpx-unet TF32 s/epoch | speed-up | peak MiB PyTorch / hpx-unet |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for fam, G, N in GRID:
        nm = name_of(fam, G, N)
        try:
            r = json.load(open(os.path.join(a.dir, nm + ".rust.json")))
        except OSError:
            continue
        t = torch_rows.get(nm)
        r32 = None
        try:
            r32 = json.load(open(os.path.join(a.dir, nm + ".rust_tf32.json")))
        except OSError:
            pass
        ts = t["sec_per_epoch"] if t else float("nan")
        rs = r["sec_per_epoch"]
        cells = [nm, f"{r['params']:,}", f"{ts:.2f}", f"{rs:.2f}", f"{ts / rs:.1f}x"]
        if r32:
            cells += [f"{r32['sec_per_epoch']:.2f}", f"{ts / r32['sec_per_epoch']:.1f}x"]
        else:
            cells += ["", ""]
        cells.append(f"{t['peak_mem_mib']:.0f} / {r['peak_mem_mib_without_data']:.0f}" if t else "")
        print("| " + " | ".join(cells) + " |")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--out", required=True)
    c = sub.add_parser("configs")
    c.add_argument("--data", required=True)
    c.add_argument("--geometry", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--epochs", type=int, default=4)
    t = sub.add_parser("torch")
    t.add_argument("--data", required=True)
    t.add_argument("--family", required=True)
    t.add_argument("--N", type=int, required=True)
    t.add_argument("--G", type=int, default=1)
    t.add_argument("--epochs", type=int, default=4)
    tb = sub.add_parser("table")
    tb.add_argument("--dir", required=True)
    a = p.parse_args()
    {"data": cmd_data, "configs": cmd_configs, "torch": cmd_torch, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
