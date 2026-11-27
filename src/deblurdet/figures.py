"""Figures for the report: qualitative grid, failure cases, training curves, severity plot."""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import numpy as np  # Import NumPy for sampling indices, arrays, and bar positions

from . import config  # Import config to locate runs and results directories
from .utils import eval_items, load_json, load_pseudo_gt, read_rgb  # Import dataset and JSON helpers


def add_args(p):  # Register CLI flags for figure generation
    p.add_argument("--kind", choices=["qualitative", "failures", "curves", "severity"], default="qualitative")  # Plot type
    p.add_argument("--split", default="test")  # Evaluation split to visualize
    p.add_argument("--methods", nargs="+", default=["blurred", "unsharp", "nafnet16_l1", "deblurdet", "sharp"])  # Methods to compare
    p.add_argument("--method", default="deblurdet", help="failures: the model to analyse")  # Target method for failure grid
    p.add_argument("--n", type=int, default=6)  # Number of sample images/rows to plot
    p.add_argument("--ids", type=int, nargs="+", default=None)  # Explicit image IDs for qualitative grid
    p.add_argument("--conf", type=float, default=0.25)  # Detection confidence threshold
    p.add_argument("--det-weights", default="yolov8s.pt")  # Detector weights for drawing boxes
    p.add_argument("--tile", type=int, default=512)  # Inference tile size
    p.add_argument("--perturb", default="none")  # Perturbation tag for failures/severity plots


def _grid(ids, methods, split, args, title, fname):  # Render and save an image comparison grid with detection boxes
    import matplotlib  # Import matplotlib lazily
    matplotlib.use("Agg")  # Use non-interactive Agg backend
    import cv2  # Import OpenCV for resizing display panels
    import matplotlib.pyplot as plt  # Import pyplot interface
    from .detect import draw_boxes, load_yolo, predict_boxes  # Import detector helpers
    from .methods import build_processor  # Import restoration method builder
    from .utils import get_device  # Import device selector

    device = get_device()  # Select CUDA GPU if available else CPU
    det = load_yolo(args.det_weights)  # Load evaluation YOLO detector
    procs = {m: build_processor(m, device, args.tile, 32) for m in methods}  # Build processor for each column method
    by_id = {int(it["id"]): it for it in eval_items(split)}  # Index evaluation items by ID
    fig, axes = plt.subplots(len(ids), len(methods), figsize=(3.6 * len(methods), 2.3 * len(ids)), squeeze=False)  # Create grid
    for r, i in enumerate(ids):  # Populate each image row
        blur, sharp = read_rgb(by_id[i]["blur"]), read_rgb(by_id[i]["sharp"])  # Read blurred and sharp image pair
        for c, m in enumerate(methods):  # Process and detect for each method column
            img = procs[m].fn(sharp if m == "sharp" else blur)  # Restore blurred image (or pass sharp reference)
            d = predict_boxes(det, [img], conf=args.conf, iou=0.7)[0]  # Predict bounding boxes on resulting image
            shown = draw_boxes(img, d, det.names, args.conf)  # Draw boxes onto image
            shown = cv2.resize(shown, (640, int(640 * shown.shape[0] / shown.shape[1])), interpolation=cv2.INTER_AREA)  # Resize to 640px wide
            ax = axes[r][c]  # Select subplot axis
            ax.imshow(shown)  # Display annotated panel
            ax.axis("off")  # Hide axis ticks and borders
            ax.set_title(f"{m}  ({int((d[:, 4] >= args.conf).sum())} det)" if r == 0 else  # Show method name + count on row 0
                         f"{int((d[:, 4] >= args.conf).sum())} det", fontsize=9)  # Show detection count on later rows
    fig.suptitle(title, fontsize=11)  # Set overall figure title
    fig.tight_layout()  # Adjust spacing between panels
    out = config.results_dir() / "figures"  # Resolve figures output directory
    out.mkdir(parents=True, exist_ok=True)  # Create figures directory if missing
    fig.savefig(out / fname, dpi=130)  # Save figure PNG
    print(f"saved {out / fname}")  # Print saved path


def run(args):  # Dispatch to the requested report figure generator
    out = config.results_dir() / "figures"  # Resolve figures output folder
    out.mkdir(parents=True, exist_ok=True)  # Ensure figures folder exists
    if args.kind == "qualitative":  # Render evenly spaced or user-specified qualitative comparison grid
        items = eval_items(args.split)  # Load evaluation split items
        ids = args.ids or [int(items[i]["id"]) for i in np.linspace(0, len(items) - 1, args.n).astype(int)]  # Pick image IDs
        _grid(ids, args.methods, args.split, args, "Qualitative comparison (detections at conf >= %.2f)" % args.conf,  # Render grid
              "qualitative.png")  # Save as qualitative.png
    elif args.kind == "failures":  # Find images where restoration lost the most true-positive detections vs blurred
        from .detect import match_image  # Import COCO greedy matcher
        from .evaluate import results_subdir  # Import results folder resolver
        rdir = results_subdir(args.split, args.perturb)  # Locate cached evaluation JSONs
        ids_all = [int(it["id"]) for it in eval_items(args.split)]  # Collect all evaluation image IDs
        gts = load_pseudo_gt(args.split, ids_all)  # Load reference pseudo-GT boxes

        def tp_counts(m):  # Compute (true-positive count, PSNR) per image ID for method m
            res = {r["id"]: r for r in load_json(rdir / f"{m}.json")["images"]}  # Load cached image predictions
            o = {}  # Map image ID -> (tp_count, psnr)
            for i, r in res.items():  # Match predictions against GT for each image
                p = np.array(r["preds"], np.float32).reshape(-1, 6)  # Reshape predictions to [P, 6]
                tp = match_image(p, gts[i])[:, 0] & (p[:, 4] >= args.conf) if len(p) else np.zeros(0, bool)  # TP at IoU>=0.5 & conf
                o[i] = (int(tp.sum()), r.get("psnr", 0.0))  # Store TP count and PSNR
            return o  # Return per-image TP/PSNR map
        a, b = tp_counts("blurred"), tp_counts(args.method)  # Compare blurred baseline vs target method
        loss = sorted(a, key=lambda i: (b[i][0] - a[i][0], b[i][1]))[: args.n]  # Pick worst delta-TP images
        _grid(loss, ["blurred", args.method, "sharp"], args.split, args,  # Render 3-column failure case grid
              f"Failure cases: images where {args.method} finds the fewest correct objects vs. blurred", "failures.png")  # Save failures.png
    elif args.kind == "curves":  # Plot train L1 loss and validation PSNR curves across all runs
        import matplotlib  # Import matplotlib lazily
        matplotlib.use("Agg")  # Use non-interactive Agg backend
        import matplotlib.pyplot as plt  # Import pyplot
        import pandas as pd  # Import pandas to read log.csv files
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))  # Create side-by-side loss & PSNR subplots
        for d in sorted(config.runs_dir().glob("*/log.csv")):  # Iterate over all training logs
            df = pd.read_csv(d)  # Load epoch log CSV
            ax[0].plot(df.epoch, df.l1, label=d.parent.name)  # Plot training L1 vs epoch
            ax[1].plot(df.epoch, df.val_psnr, label=d.parent.name)  # Plot validation PSNR vs epoch
        ax[0].set(title="train L1 loss", xlabel="epoch")  # Label left subplot
        ax[1].set(title="validation PSNR (dB)", xlabel="epoch")  # Label right subplot
        ax[1].legend(fontsize=7)  # Add run legend to right subplot
        fig.tight_layout()  # Adjust subplot layout
        fig.savefig(out / "curves.png", dpi=130)  # Save curves.png
        print(f"saved {out / 'curves.png'}")  # Print output path
    else:  # Render grouped bar chart of mAP@0.5 across heavy / medium / light blur terciles
        import matplotlib  # Import matplotlib lazily
        matplotlib.use("Agg")  # Use non-interactive Agg backend
        import matplotlib.pyplot as plt  # Import pyplot
        import pandas as pd  # Import pandas to read summary.csv
        from .evaluate import results_subdir  # Import results directory resolver
        df = pd.read_csv(results_subdir(args.split, args.perturb) / "summary.csv")  # Load aggregated summary CSV
        subs = ["heavy blur (lowest PSNR third)", "medium blur", "light blur (highest PSNR third)"]  # Tercile subset names
        meths = [m for m in args.methods if m in set(df.method)]  # Filter requested methods present in summary.csv
        w = 0.8 / len(meths)  # Compute bar width for grouped bars
        fig, ax = plt.subplots(figsize=(9, 4))  # Create figure
        for k, m in enumerate(meths):  # Plot one bar series per method
            v = [float(df[(df.subset == s) & (df.method == m)]["mAP50"].iloc[0]) for s in subs]  # Extract mAP50 per tercile
            ax.bar(np.arange(3) + k * w, v, w, label=m)  # Draw grouped bars
        ax.set_xticks(np.arange(3) + 0.4 - w / 2)  # Center x-tick labels under bar groups
        ax.set_xticklabels(["heavy", "medium", "light"])  # Set tercile tick labels
        ax.set(ylabel="mAP@0.5 vs pseudo-GT", title="Detection by blur severity")  # Set y-axis label and title
        ax.legend(fontsize=8)  # Show method legend
        fig.tight_layout()  # Adjust layout
        fig.savefig(out / "severity.png", dpi=130)  # Save severity.png
        print(f"saved {out / 'severity.png'}")  # Print output path
