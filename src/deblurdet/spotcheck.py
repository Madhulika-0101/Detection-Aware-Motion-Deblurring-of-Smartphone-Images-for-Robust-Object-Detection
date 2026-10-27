"""Manual check of ~50 pseudo-labelled images to estimate pseudo-label accuracy.

Step 1:  spotcheck --split test --n 50      -> results/spotcheck/*.jpg + spotcheck.csv
Step 2:  open the CSV, fill  n_correct, n_wrong, n_missed  per image, save
Step 3:  spotcheck --summarize              -> precision / recall of the pseudo-labels
"""
from __future__ import annotations

import numpy as np

from . import config
from .utils import eval_items, load_pseudo_gt, read_rgb, write_rgb


def add_args(p):
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--summarize", action="store_true")


def run(args):
    import pandas as pd
    out = config.results_dir() / "spotcheck"
    csv = out / "spotcheck.csv"
    if args.summarize:
        df = pd.read_csv(csv)
        df = df.dropna(subset=["n_correct", "n_wrong", "n_missed"])
        if df.empty:
            raise SystemExit("fill n_correct / n_wrong / n_missed in the CSV first")
        c, w, m = df.n_correct.sum(), df.n_wrong.sum(), df.n_missed.sum()
        print(f"images checked: {len(df)}\npseudo-label precision: {c / max(c + w, 1):.3f}\n"
              f"pseudo-label recall:    {c / max(c + m, 1):.3f}")
        return
    from .detect import draw_boxes, load_yolo
    items = eval_items(args.split)
    rng = np.random.default_rng(args.seed)
    pick = [items[i] for i in rng.choice(len(items), size=min(args.n, len(items)), replace=False)]
    names = load_yolo("yolov8m.pt").names
    gts = load_pseudo_gt(args.split, [it["id"] for it in pick])
    rows = []
    for it in pick:
        g = gts[int(it["id"])]
        dets = np.concatenate([g[:, 1:5], np.ones((len(g), 1)), g[:, :1]], 1) if len(g) else np.zeros((0, 6))
        write_rgb(out / f"{int(it['id']):06d}.jpg", draw_boxes(read_rgb(it["sharp"]), dets, names, 0.0))
        rows.append(dict(id=int(it["id"]), n_boxes=len(g), n_correct="", n_wrong="", n_missed=""))
    pd.DataFrame(rows).to_csv(csv, index=False)
    print(f"wrote {len(rows)} annotated images + sheet to {out}")
