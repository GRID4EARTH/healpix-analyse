"""Benchmark the graph layers of healpix_analyse.graph (HealPixGCN, HealPixGAT).

Each layer against plain PyTorch versions of the same operator on the same
9-cell HEALPix neighbourhood:

``fused``   the layer, ``backend="auto"`` (Triton on CUDA; on CPU the sparse
            CSR product for the GCN, the slot loop for the GAT);
``torch``   the layer, ``backend="torch"`` (CUDA only: the PyTorch path);
``gather``  the dense ``[N, 9]`` gather materialised (``x[:, :, idx]``:
            ``[B, C, N, 9]``), autograd backward: the layers of the SST
            forecasting experiments;
``edges``   an edge list with ``index_add`` / scatter softmax (PyG-like),
            autograd backward;
``oriented`` (GAT only) the layer with ``oriented=True``.

``in_channels = out_channels = C``.  Times are medians over ``--reps`` runs
after warm-up: ``fwd`` without gradients, ``step`` forward + backward of
``y.square().mean()`` (gradients for the input and the parameters).
``peak_MiB`` is the CUDA memory allocated during the step above what was
allocated before it (input and parameters included in the latter).

    python benchmarks/benchmark_graph.py --device cuda > graph.jsonl
    python benchmarks/benchmark_graph.py table graph.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

import torch
import torch.nn.functional as F

from healpix_analyse import HealPixGAT, HealPixGCN
from healpix_analyse._graph_backend import edge_list, gat_reference, gcn_reference

OOM = getattr(torch, "OutOfMemoryError", RuntimeError)


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _time(fn, dev, reps, warmup=2):
    for _ in range(warmup):
        fn()
    _sync(dev)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        _sync(dev)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


# ---------------------------------------------------------------------------
# Plain versions
# ---------------------------------------------------------------------------


def _gcn_gather(layer):
    idx = layer.idx.long()
    w = torch.as_tensor(layer.graph.gcn_weights(), device=idx.device)

    def f(x):
        agg = (x[:, :, idx] * w.to(x.dtype)).sum(-1)
        return torch.matmul(layer.weight, agg) + layer.bias[:, None]

    return f


def _gcn_edges(layer):
    dst, src, N = (torch.as_tensor(a, device=layer.idx.device) for a in edge_list(layer.level))
    N = int(N)
    return lambda x: gcn_reference(x, dst, src, N, layer.weight, layer.bias)


def _gat_gather(layer):
    idx = layer.idx.long()
    valid = torch.as_tensor(layer.graph.valid, device=idx.device)
    H, D = layer.heads, layer.head_dim

    def f(x):
        B, _, N = x.shape
        wflat = layer.weight.permute(1, 0, 2).reshape(layer.in_channels, H * D)
        h = torch.matmul(x.transpose(1, 2), wflat).transpose(1, 2).reshape(B, H, D, N)
        s_dst = torch.einsum("bhdn,hd->bhn", h, layer.a_dst)
        s_src = torch.einsum("bhdn,hd->bhn", h, layer.a_src)
        e = F.leaky_relu(s_dst[..., None] + s_src[:, :, idx], layer.negative_slope)
        a = torch.softmax(e.masked_fill(~valid, float("-inf")), dim=-1)
        out = (h[:, :, :, idx] * a[:, :, None]).sum(-1)
        return out.reshape(B, H * D, N) + layer.bias[:, None]

    return f


def _gat_edges(layer):
    dst, src, N = (torch.as_tensor(a, device=layer.idx.device) for a in edge_list(layer.level))
    N = int(N)
    return lambda x: gat_reference(
        x, dst, src, N, layer.weight, layer.a_src, layer.a_dst, layer.bias, layer.negative_slope
    )


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def _variants(kind, level, C, dev, dtype):
    if kind == "gcn":
        layer = HealPixGCN(level, C, C, device=dev, dtype=dtype)
        out = {"fused": layer}
        if dev.type == "cuda":
            out["torch"] = HealPixGCN(level, C, C, backend="torch", device=dev, dtype=dtype)
        out["gather"] = _gcn_gather(layer)
        out["edges"] = _gcn_edges(layer)
        return layer, out
    layer = HealPixGAT(level, C, C, device=dev, dtype=dtype)
    out = {"fused": layer}
    if dev.type == "cuda":
        t = HealPixGAT(level, C, C, backend="torch", device=dev, dtype=dtype)
        t.load_state_dict(layer.state_dict())
        out["torch"] = t
    out["oriented"] = HealPixGAT(level, C, C, oriented=True, device=dev, dtype=dtype)
    out["gather"] = _gat_gather(layer)
    out["edges"] = _gat_edges(layer)
    return layer, out


def run(args):
    dev = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(0)
    for kind in args.layers:
        for C in args.channels:
            _, variants = _variants(kind, args.level, C, dev, dtype)
            for name, f in variants.items():
                if args.variants and name not in args.variants:
                    continue
                params = list(f.parameters()) if isinstance(f, torch.nn.Module) else []
                N = 12 * 4**args.level
                x = torch.randn(args.batch, C, N, device=dev, dtype=dtype, requires_grad=True)
                res = {
                    "layer": kind,
                    "variant": name,
                    "level": args.level,
                    "B": args.batch,
                    "C": C,
                    "device": dev.type,
                    "dtype": args.dtype,
                    "label": args.label,
                }

                def step():
                    y = f(x)
                    y.square().mean().backward()
                    x.grad = None
                    for p in params:
                        p.grad = None

                try:
                    with torch.no_grad():
                        res["fwd_ms"] = 1e3 * _time(lambda: f(x), dev, args.reps)
                    res["step_ms"] = 1e3 * _time(step, dev, args.reps)
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(dev)
                        base = torch.cuda.memory_allocated(dev)
                        step()
                        _sync(dev)
                        res["peak_MiB"] = (torch.cuda.max_memory_allocated(dev) - base) / 2**20
                except OOM:
                    res["error"] = "OOM"
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                print(json.dumps(res), flush=True)


def table(files):
    rows = [json.loads(line) for fn in files for line in open(fn) if line.strip()]
    keys = sorted({(r["layer"], r["device"], r["dtype"], r["level"], r["B"]) for r in rows})
    for layer, devname, dt, level, B in keys:
        sel = [
            r
            for r in rows
            if (r["layer"], r["device"], r["dtype"], r["level"], r["B"])
            == (layer, devname, dt, level, B)
        ]
        variants = list(dict.fromkeys(r["variant"] for r in sel))
        chans = sorted({r["C"] for r in sel})
        print(f"\n### {layer.upper()}, {devname}, {dt}, level {level}, B = {B}\n")
        mem = devname == "cuda"
        head = ["C"] + [f"{v} step ms" for v in variants]
        if mem:
            head += [f"{v} peak MiB" for v in variants]
        print("| " + " | ".join(head) + " |")
        print("|" + "---|" * len(head))
        for C in chans:
            by = {r["variant"]: r for r in sel if r["C"] == C}
            cells = [str(C)]
            for v in variants:
                r = by.get(v, {})
                cells.append(r.get("error") or (f"{r['step_ms']:.2f}" if "step_ms" in r else ""))
            if mem:
                for v in variants:
                    r = by.get(v, {})
                    cells.append(f"{r['peak_MiB']:.0f}" if "peak_MiB" in r else r.get("error", ""))
            print("| " + " | ".join(cells) + " |")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "table":
        return table(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--level", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--channels", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    ap.add_argument("--layers", nargs="+", default=["gcn", "gat"], choices=("gcn", "gat"))
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--label", default="")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
