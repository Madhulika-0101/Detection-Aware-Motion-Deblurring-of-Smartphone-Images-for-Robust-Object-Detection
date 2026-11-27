"""Manual check of ~50 pseudo-labelled images to estimate pseudo-label accuracy.

Step 1:  spotcheck --split test --n 50      -> results/spotcheck/*.jpg + spotcheck.csv
Step 2:  open the CSV, fill  n_correct, n_wrong, n_missed  per image, save
Step 3:  spotcheck --summarize              -> precision / recall of the pseudo-labels
"""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import numpy as np  # Import NumPy for random sampling and box array formatting

from . import config  # Import config to locate results/spotcheck folder
from .utils import eval_items, load_pseudo_gt, read_rgb, write_rgb  # Import dataset and image I/O helpers


def add_args(p):  # Register CLI flags for pseudo-label spot-checking
    p.add_argument("--split", default="test")  # Split to sample spot-check images from
    p.add_argument("--n", type=int, default=50)  # Number of images to export for manual review
    p.add_argument("--seed", type=int, default=0)  # Random seed for reproducible sampling
    p.add_argument("--summarize", action="store_true")  # Summarize manually filled CSV instead of exporting


def run(args):  # Export annotated images + CSV sheet, or summarize completed annotations
    import pandas as pd  # Import pandas lazily for CSV reading/writing
    out = config.results_dir() / "spotcheck"  # Resolve spotcheck output folder
    csv = out / "spotcheck.csv"  # Path to manual annotation spreadsheet
    if args.summarize:  # Compute precision/recall if --summarize was requested
        df = pd.read_csv(csv)  # Load annotated spotcheck CSV
        df = df.dropna(subset=["n_correct", "n_wrong", "n_missed"])  # Keep only rows filled by user
        if df.empty:  # Abort if no rows have been annotated yet
            raise SystemExit("fill n_correct / n_wrong / n_missed in the CSV first")  # Instruct user
        c, w, m = df.n_correct.sum(), df.n_wrong.sum(), df.n_missed.sum()  # Sum correct, wrong, and missed counts
        print(f"images checked: {len(df)}\npseudo-label precision: {c / max(c + w, 1):.3f}\n"  # Print precision = TP/(TP+FP)
              f"pseudo-label recall:    {c / max(c + m, 1):.3f}")  # Print recall = TP/(TP+FN)
        return  # Exit after printing summary
    from .detect import draw_boxes, load_yolo  # Import visualization and YOLO label-name loader
    items = eval_items(args.split)  # Load split items that have >=1 pseudo-label box
    rng = np.random.default_rng(args.seed)  # Initialize seeded random generator
    pick = [items[i] for i in rng.choice(len(items), size=min(args.n, len(items)), replace=False)]  # Sample n unique items
    names = load_yolo("yolov8m.pt").names  # Load COCO class names from YOLOv8m
    gts = load_pseudo_gt(args.split, [it["id"] for it in pick])  # Load pseudo-GT boxes for sampled IDs
    rows = []  # Initialize rows for spotcheck.csv
    for it in pick:  # Render annotated sharp image and record row for each sampled item
        g = gts[int(it["id"])]  # Fetch [G,5] ground-truth array (cls, x1, y1, x2, y2)
        dets = np.concatenate([g[:, 1:5], np.ones((len(g), 1)), g[:, :1]], 1) if len(g) else np.zeros((0, 6))  # Format as [x1,y1,x2,y2,1,cls]
        write_rgb(out / f"{int(it['id']):06d}.jpg", draw_boxes(read_rgb(it["sharp"]), dets, names, 0.0))  # Save annotated JPEG
        rows.append(dict(id=int(it["id"]), n_boxes=len(g), n_correct="", n_wrong="", n_missed=""))  # Append blank audit row
    pd.DataFrame(rows).to_csv(csv, index=False)  # Write spotcheck.csv template
    print(f"wrote {len(rows)} annotated images + sheet to {out}")  # Print output location
