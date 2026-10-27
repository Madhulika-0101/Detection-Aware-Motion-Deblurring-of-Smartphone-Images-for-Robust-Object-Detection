"""Train the whole model set (skips runs that already finished)."""
from __future__ import annotations

import shlex
import subprocess
import sys

from . import config

# name -> extra train args. {D} = chosen main lambda_d.
def _table(d: float):
    return {
        # core
        "unet_l1": ["--arch", "unet"],
        "nafnet16_l1": ["--arch", "nafnet", "--width", "16"],
        "deblurdet": ["--arch", "nafnet", "--width", "16", "--lambda-f", "0.1", "--lambda-d", str(d)],
        # ablations
        "abl_no_det": ["--arch", "nafnet", "--width", "16", "--lambda-f", "0.1"],
        "abl_no_freq": ["--arch", "nafnet", "--width", "16", "--lambda-d", str(d)],
        "abl_ld001": ["--arch", "nafnet", "--width", "16", "--lambda-f", "0.1", "--lambda-d", "0.01"],
        "abl_ld010": ["--arch", "nafnet", "--width", "16", "--lambda-f", "0.1", "--lambda-d", "0.1"],
        "abl_w24": ["--arch", "nafnet", "--width", "24", "--lambda-f", "0.1", "--lambda-d", str(d)],
        "abl_det_s8": ["--arch", "nafnet", "--width", "16", "--lambda-f", "0.1", "--lambda-d", str(d),
                       "--det-layers", "4"],
    }


GROUPS = {
    "core": ["unet_l1", "nafnet16_l1", "deblurdet"],
    "lambda": ["deblurdet", "abl_ld001", "abl_ld010"],
    "ablation": ["abl_no_det", "abl_no_freq", "abl_ld001", "abl_ld010", "abl_w24"],
    "optional": ["abl_det_s8"],
    "all": ["unet_l1", "nafnet16_l1", "deblurdet", "abl_no_det", "abl_no_freq", "abl_ld001", "abl_ld010", "abl_w24"],
}


def add_args(p):
    p.add_argument("--group", choices=list(GROUPS), default="core")
    p.add_argument("--lambda-d-main", type=float, default=0.05, help="lambda_d used by DeblurDet / ablations")
    p.add_argument("--suffix", default="", help="appended to run names, e.g. _seed43")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--extra", default="",
                   help='quoted extra args for every `train` call, e.g. --extra "--crops-per-image 4"')
    p.add_argument("--dry-run", action="store_true")


def run(args):
    table = _table(args.lambda_d_main)
    for name in GROUPS[args.group]:
        full = name + args.suffix
        rd = config.runs_dir() / full
        if (rd / "DONE").exists():
            print(f"[skip] {full} already finished")
            continue
        cmd = [sys.executable, "-m", "deblurdet", "--root", str(config.ROOT), "train", "--name", full,
               "--epochs", str(args.epochs), "--batch-size", str(args.batch_size), "--accum", str(args.accum),
               "--workers", str(args.workers), "--seed", str(args.seed), *table[name], *shlex.split(args.extra)]
        if (rd / "last.pt").exists():
            cmd.append("--resume")
        print("\n>>>", " ".join(cmd))
        if not args.dry_run:
            rc = subprocess.call(cmd)
            if rc != 0:
                print(f"[error] {full} failed with code {rc}; stopping")
                return rc
