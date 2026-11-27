"""Latency, peak VRAM, parameters and model size of each trained model."""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import time  # Import time for high-resolution latency measurement

import numpy as np  # Import NumPy for mean and standard deviation calculations

from . import config  # Import config to locate results directory
from .methods import available_runs, run_dir  # Import run discovery helpers


def add_args(p):  # Register CLI flags for latency/VRAM benchmarking
    p.add_argument("--methods", nargs="+", default=["auto"])  # Model names to benchmark ('auto' = all trained runs)
    p.add_argument("--height", type=int, default=720)  # Synthetic benchmark image height
    p.add_argument("--width", type=int, default=1280)  # Synthetic benchmark image width
    p.add_argument("--runs", type=int, default=20)  # Number of timed GPU iterations per configuration
    p.add_argument("--tile", type=int, nargs="+", default=[0, 512], help="0 = whole image")  # Tile sizes to compare
    p.add_argument("--cpu", action="store_true", help="also measure CPU latency (slow)")  # Include CPU timing


def _time(fn, n, sync):  # Warm up fn, then measure mean and std latency (ms) over n synchronized calls
    for _ in range(3):  # Run 3 warmup passes to stabilize caches and cuDNN kernels
        fn()  # Execute callable
    sync()  # Synchronize device after warmup
    ts = []  # Store per-run durations in milliseconds
    for _ in range(n):  # Repeat timed execution n times
        t = time.perf_counter()  # Start high-resolution timer
        fn()  # Run target inference function
        sync()  # Wait for GPU completion before reading clock
        ts.append((time.perf_counter() - t) * 1000)  # Record elapsed time in ms
    return float(np.mean(ts)), float(np.std(ts))  # Return mean and std latency


def run(args):  # Benchmark latency, peak VRAM, parameter count, and FP32 size across models and tile sizes
    import pandas as pd  # Import pandas lazily for tabular CSV output
    import torch  # Import PyTorch lazily
    from .methods import load_model_any  # Import unified model loader
    from .models import count_params  # Import parameter counter
    from .restore import restore_tensor  # Import tiled tensor restoration runner

    methods = available_runs() if args.methods == ["auto"] else args.methods  # Resolve target method list
    rows = []  # Collect benchmark result rows
    cuda = torch.cuda.is_available()  # Check whether CUDA GPU is available
    sync = torch.cuda.synchronize if cuda else (lambda: None)  # Define device sync function
    for m in methods:  # Benchmark each model name
        for dev_name in (["cuda"] if cuda else []) + (["cpu"] if args.cpu or not cuda else []):  # Select devices to test
            device = torch.device(dev_name)  # Construct PyTorch device
            model, _ = load_model_any(m, device)  # Load model onto device
            x = torch.rand(1, 3, args.height, args.width, device=device)  # Allocate synthetic input image tensor
            for tile in args.tile:  # Benchmark each requested tile setting
                if dev_name == "cuda":  # Reset GPU memory stats before each measurement
                    torch.cuda.empty_cache()  # Clear unused cached CUDA memory
                    torch.cuda.reset_peak_memory_stats()  # Reset peak allocated VRAM counter
                try:  # Catch CUDA OOM errors gracefully (e.g. full-image mode on large models)
                    f = lambda: restore_tensor(model, x, tile, 32, amp=(dev_name == "cuda"))  # noqa: E731 - benchmark closure
                    mean, std = _time(f, args.runs if dev_name == "cuda" else 3, sync if dev_name == "cuda" else (lambda: None))  # Measure latency
                    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if dev_name == "cuda" else float("nan")  # Peak VRAM in MiB
                except torch.cuda.OutOfMemoryError:  # Record NaNs if configuration runs out of VRAM
                    mean = std = peak = float("nan")  # Mark latency and VRAM as NaN
                rows.append({"method": m, "device": dev_name, "input": f"{args.width}x{args.height}",  # Append row metadata
                             "tile": tile or "full", "latency_ms": round(mean, 1), "std_ms": round(std, 1),  # Append latency stats
                             "peak_vram_mb": round(peak, 0), "params_M": round(count_params(model) / 1e6, 3),  # Append VRAM & params
                             "size_mb_fp32": round(count_params(model) * 4 / 2 ** 20, 2)})  # Compute FP32 model size in MiB
                print(rows[-1])  # Print benchmark row immediately
            del model  # Release model before loading next one
    df = pd.DataFrame(rows)  # Convert benchmark rows to DataFrame
    out = config.results_dir()  # Resolve results directory
    out.mkdir(parents=True, exist_ok=True)  # Ensure results directory exists
    df.to_csv(out / "benchmark.csv", index=False)  # Write benchmark.csv
    print(df.to_string(index=False))  # Print formatted summary table
    print(f"saved {out / 'benchmark.csv'}")  # Print saved file path
