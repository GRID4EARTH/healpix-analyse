"""Benchmark the "cuda" backend of gauge_conv against the Triton backend.

For each configuration (level, gauges G, width C = Co, batch B, kernel 3x3):

``wall_ms``  median wall time of one call (CUDA events around ``--reps``
             back-to-back calls), launch overhead included;
``gpu_ms``   time of the CUDA kernels alone, per call (``torch.profiler``):
             the GEMMs, gathers, transposes and reductions the call launches.

Operations: ``fwd`` (S), ``step`` (S, then the backward of ``(y * gy).sum()``
for x and W), and the three operators alone (``S``, ``ST`` the input
gradient, ``Gw`` the weight gradient).  ``kernel`` is ``gauge`` (one kernel
per gauge, ``W [G, C, Co, P]``, the HealPixConv layout) or ``shared`` (one
kernel for the G gauges, ``W [1, C, Co, P]``, the hpx-unet models; Triton
runs it expanded).  ``peak_MiB``: CUDA memory allocated during a step above
what was allocated before it.

    python benchmarks/benchmark_conv_cuda.py > conv_cuda.jsonl
    python benchmarks/benchmark_conv_cuda.py table conv_cuda.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys

import torch

from healpix_analyse import _conv_backend as cb
from healpix_analyse.convol import HealPixConv


def _wall(fn, reps, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) / reps)
    return statistics.median(ts)


def _gpu(fn, reps):
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    tot = 0.0
    for e in prof.key_averages():
        t = getattr(e, "self_device_time_total", None)
        if t is None:
            t = getattr(e, "self_cuda_time_total", 0.0)
        tot += t
    return tot / 1000.0 / reps


def _peak(fn):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


def run_config(level, G, C, B, kernel, backend, reps):
    dev = torch.device("cuda")
    conv = HealPixConv(level, C, C, kernel_sz=3, n_gauges=G, device=dev, cache_dir=None)
    idx, w = conv._tap_idx, conv._tap_w
    K, P = conv.K, conv.P
    Gw = 1 if kernel == "shared" else G
    torch.manual_seed(0)
    x = torch.randn(B, C, K, device=dev)
    W = torch.randn(Gw, C, C, P, device=dev) / (C * P) ** 0.5
    gy = torch.randn(B, G * C, K, device=dev)
    kw = dict(backend=backend, cuda_map=conv._cuda_map, transposed=conv._transposed_map)
    xg = x.clone().requires_grad_()
    Wg = W.clone().requires_grad_()

    def fwd():
        with torch.no_grad():
            return cb.gauge_conv(x, W, None, idx, w, **kw)

    def step():
        y = cb.gauge_conv(xg, Wg, None, idx, w, **kw)
        gx, gW = torch.autograd.grad(y, (xg, Wg), gy)
        return gx, gW

    # the operators alone (shared kernels: the per-gauge copy, as Triton runs them)
    kind = cb._select(x, backend)
    Wop = W if kind == "cuda" else W.expand(G, -1, -1, -1).contiguous()
    opts = cb._Options(
        kind == "triton",
        True,
        conv._transposed_map,
        K,
        None,
        None,
        use_cuda=kind == "cuda",
        cuda_map=conv._cuda_map,
        shared=kind == "cuda" and Gw == 1 and G > 1,
    )
    ops = {
        "S": lambda: cb._op_s(x, Wop, None, idx, w, opts),
        "ST": lambda: cb._op_st(gy, Wop, None, idx, w, opts),
        "Gw": lambda: cb._op_gw(x, gy, idx, w, opts),
        "fwd": fwd,
        "step": step,
    }
    rec = dict(level=level, G=G, C=C, B=B, kernel=kernel, backend=backend)
    try:
        for name, fn in ops.items():
            rec[f"{name}_wall_ms"] = round(_wall(fn, reps), 4)
            rec[f"{name}_gpu_ms"] = round(_gpu(fn, reps), 4)
        rec["peak_MiB"] = round(_peak(step), 1)
    except torch.cuda.OutOfMemoryError:
        rec["oom"] = True
    torch.cuda.empty_cache()
    return rec


def main_run(args):
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__}))
    for level in args.levels:
        for G in args.gauges:
            for C in args.widths:
                for kernel in ("gauge", "shared"):
                    for backend in args.backends:
                        rec = run_config(level, G, C, args.batch, kernel, backend, args.reps)
                        print(json.dumps(rec), flush=True)


def main_table(args):
    rows = [json.loads(line) for line in open(args.file) if line.strip()]
    head = rows[0] if "gpu" in rows[0] else {}
    rows = [r for r in rows if "level" in r]
    print(f"GPU: {head.get('gpu', '?')}, torch {head.get('torch', '?')}\n")
    key = lambda r: (r["kernel"], r["G"], r["C"], r["level"])  # noqa: E731
    by = {}
    for r in rows:
        by.setdefault(key(r), {})[r["backend"]] = r
    ops = ["fwd", "step", "S", "ST", "Gw"]
    print(
        "| kernel | G | C | level | "
        + " | ".join(f"{o} triton / cuda (ms)" for o in ops)
        + " | step speed-up | peak MiB triton / cuda |"
    )
    print("|" + "---|" * (4 + len(ops) + 2))
    for k in sorted(by):
        t, c = by[k].get("triton"), by[k].get("cuda")
        if not t or not c:
            continue

        def cell(o, field="wall"):
            a, b = t.get(f"{o}_{field}_ms"), c.get(f"{o}_{field}_ms")
            return "OOM" if a is None or b is None else f"{a:.3g} / {b:.3g}"

        sp = (
            f"{t['step_wall_ms'] / c['step_wall_ms']:.2f}x"
            if "step_wall_ms" in t and "step_wall_ms" in c
            else "-"
        )
        print(
            f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | "
            + " | ".join(cell(o) for o in ops)
            + f" | {sp} | {t.get('peak_MiB', '-')} / {c.get('peak_MiB', '-')} |"
        )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "table":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("file")
        main_table(ap.parse_args())
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("--levels", type=int, nargs="+", default=[3, 4, 5])
        ap.add_argument("--gauges", type=int, nargs="+", default=[1, 4])
        ap.add_argument("--widths", type=int, nargs="+", default=[8, 32, 128])
        ap.add_argument("--batch", type=int, default=8)
        ap.add_argument("--reps", type=int, default=20)
        ap.add_argument("--backends", nargs="+", default=["triton", "cuda"])
        main_run(ap.parse_args())
