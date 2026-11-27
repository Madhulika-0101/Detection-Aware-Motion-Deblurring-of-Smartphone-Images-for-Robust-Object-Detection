"""Train the whole model set (skips runs that already finished)."""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import shlex  # Import shlex to split quoted extra CLI arguments safely
import subprocess  # Import subprocess to launch individual training runs
import sys  # Import sys to invoke the current Python interpreter

from . import config  # Import config to resolve runs_dir and ROOT

# name -> extra train args. {D} = chosen main lambda_d.
def _table(d: float):  # Build mapping from run name to architecture and loss CLI flags
    return {  # Return dictionary of experiment configurations
        # core
        "unet_l1": ["--arch", "unet"],  # U-Net baseline trained with L1 loss only
        "nafnet16_l1": ["--arch", "nafnet", "--width", "16"],  # NAFNet-16 baseline with L1 loss only
        "deblurdet": ["--arch", "nafnet", "--width", "16", "--lambda-f", "0.1", "--lambda-d", str(d)],  # Full DeblurDet (L1+FFT+det)
        # ablations
        "abl_no_det": ["--arch", "nafnet", "--width", "16", "--lambda-f", "0.1"],  # Ablation without detection feature loss
        "abl_no_freq": ["--arch", "nafnet", "--width", "16", "--lambda-d", str(d)],  # Ablation without FFT amplitude loss
        "abl_ld001": ["--arch", "nafnet", "--width", "16", "--lambda-f", "0.1", "--lambda-d", "0.01"],  # Ablation with lambda_d=0.01
        "abl_ld010": ["--arch", "nafnet", "--width", "16", "--lambda-f", "0.1", "--lambda-d", "0.1"],  # Ablation with lambda_d=0.1
        "abl_w24": ["--arch", "nafnet", "--width", "24", "--lambda-f", "0.1", "--lambda-d", str(d)],  # Wider NAFNet-24 capacity ablation
        "abl_det_s8": ["--arch", "nafnet", "--width", "16", "--lambda-f", "0.1", "--lambda-d", str(d),  # Single stride-8 YOLO layer ablation
                       "--det-layers", "4"],  # Tap only YOLO layer 4 (stride 8)
    }  # End configuration table


GROUPS = {  # Named subsets of runs to execute together
    "core": ["unet_l1", "nafnet16_l1", "deblurdet"],  # Main comparison models
    "lambda": ["deblurdet", "abl_ld001", "abl_ld010"],  # Detection loss weight sweep
    "ablation": ["abl_no_det", "abl_no_freq", "abl_ld001", "abl_ld010", "abl_w24"],  # All standard ablations
    "optional": ["abl_det_s8"],  # Optional stride-8 ablation
    "all": ["unet_l1", "nafnet16_l1", "deblurdet", "abl_no_det", "abl_no_freq", "abl_ld001", "abl_ld010", "abl_w24"],  # Full suite
}  # End GROUPS dictionary


def add_args(p):  # Register CLI arguments for batch experiment orchestration
    p.add_argument("--group", choices=list(GROUPS), default="core")  # Select which group of runs to train
    p.add_argument("--lambda-d-main", type=float, default=0.05, help="lambda_d used by DeblurDet / ablations")  # Main det loss weight
    p.add_argument("--suffix", default="", help="appended to run names, e.g. _seed43")  # Optional suffix for multi-seed runs
    p.add_argument("--seed", type=int, default=42)  # Random seed forwarded to each train invocation
    p.add_argument("--epochs", type=int, default=30)  # Epoch count forwarded to each train invocation
    p.add_argument("--batch-size", type=int, default=4)  # Micro-batch crop count
    p.add_argument("--accum", type=int, default=4)  # Gradient accumulation steps
    p.add_argument("--workers", type=int, default=2)  # DataLoader worker count
    p.add_argument("--extra", default="",  # Additional raw CLI flags forwarded to train
                   help='quoted extra args for every `train` call, e.g. --extra "--crops-per-image 4"')  # Help text for extra flags
    p.add_argument("--dry-run", action="store_true")  # Print commands without executing training


def run(args):  # Sequentially launch all unfinished runs in the selected group
    table = _table(args.lambda_d_main)  # Build per-run CLI option dictionary
    for name in GROUPS[args.group]:  # Iterate over run names in chosen group
        full = name + args.suffix  # Construct final run directory name with optional suffix
        rd = config.runs_dir() / full  # Resolve run folder path
        if (rd / "DONE").exists():  # Skip runs that already completed
            print(f"[skip] {full} already finished")  # Notify user that run was skipped
            continue  # Move to next experiment
        cmd = [sys.executable, "-m", "deblurdet", "--root", str(config.ROOT), "train", "--name", full,  # Build train subprocess command
               "--epochs", str(args.epochs), "--batch-size", str(args.batch_size), "--accum", str(args.accum),  # Forward batch/epoch flags
               "--workers", str(args.workers), "--seed", str(args.seed), *table[name], *shlex.split(args.extra)]  # Append model/extra flags
        if (rd / "last.pt").exists():  # Auto-resume if an incomplete checkpoint exists
            cmd.append("--resume")  # Append --resume flag
        print("\n>>>", " ".join(cmd))  # Echo full command line before running
        if not args.dry_run:  # Execute subprocess unless dry-run mode is enabled
            rc = subprocess.call(cmd)  # Run training command synchronously and capture exit code
            if rc != 0:  # Stop immediately if any training run fails
                print(f"[error] {full} failed with code {rc}; stopping")  # Log failure code
                return rc  # Propagate non-zero exit status
