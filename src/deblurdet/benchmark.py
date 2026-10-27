"""Latency, peak VRAM, parameters and model size of each trained model."""
from __future__ import annotations

import time

import numpy as np

from . import config
from .methods import available_runs, run_dir


def add_args(p):
    p.add_argument("--methods", nargs="+", default=["auto"])
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--tile", type=int, nargs="+", default=[0, 512], help="0 = whole image")
    p.add_argument("--cpu", action="store_true", help="also measure CPU latency (slow)")


def _time(fn, n, sync):
    for _ in range(3):
        fn()
    sync()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.mean(ts)), float(np.std(ts))


def run(args):
    import pandas as pd
    import torch
    from .methods import load_checkpoint
    from .models import count_params
    from .restore import restore_tensor

    methods = available_runs() if args.methods == ["auto"] else args.methods
    rows = []
    cuda = torch.cuda.is_available()
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    for m in methods:
        path = run_dir(m) / "best.pt"
        for dev_name in (["cuda"] if cuda else []) + (["cpu"] if args.cpu or not cuda else []):
            device = torch.device(dev_name)
            model, _ = load_checkpoint(path, device)
            x = torch.rand(1, 3, args.height, args.width, device=device)
            for tile in args.tile:
                if dev_name == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                try:
                    f = lambda: restore_tensor(model, x, tile, 32, amp=(dev_name == "cuda"))  # noqa: E731
                    mean, std = _time(f, args.runs if dev_name == "cuda" else 3, sync if dev_name == "cuda" else (lambda: None))
                    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if dev_name == "cuda" else float("nan")
                except torch.cuda.OutOfMemoryError:
                    mean = std = peak = float("nan")
                rows.append({"method": m, "device": dev_name, "input": f"{args.width}x{args.height}",
                             "tile": tile or "full", "latency_ms": round(mean, 1), "std_ms": round(std, 1),
                             "peak_vram_mb": round(peak, 0), "params_M": round(count_params(model) / 1e6, 3),
                             "size_mb_fp32": round(count_params(model) * 4 / 2 ** 20, 2)})
                print(rows[-1])
            del model
    df = pd.DataFrame(rows)
    out = config.results_dir()
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "benchmark.csv", index=False)
    print(df.to_string(index=False))
    print(f"saved {out / 'benchmark.csv'}")
