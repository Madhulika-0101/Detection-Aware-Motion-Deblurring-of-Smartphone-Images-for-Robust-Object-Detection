"""Aggregate per-image results into tables: overall and per blur-severity tercile."""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import numpy as np  # Import NumPy for quantiles, means, and boolean masks

from .utils import eval_items, load_json, load_pseudo_gt  # Import evaluation dataset and JSON helpers

LABELS = {  # Human-readable display names and canonical ordering for methods
    "sharp": "Sharp image (upper reference)",  # Sharp reference frame
    "blurred": "No restoration (blurred)",  # Unprocessed blurred input
    "unsharp": "Classical: unsharp mask",  # Classical unsharp mask baseline
    "wiener": "Classical: Wiener (fixed kernel)",  # Classical Wiener baseline
    "unet_l1": "Small U-Net (L1)",  # U-Net L1 baseline
    "nafnet16_l1": "NAFNet-16 (L1 only)",  # NAFNet L1 baseline
    "deblurdet": "DeblurDet (full)",  # Full DeblurDet method
    "abl_no_det": "- without detection loss",  # Ablation without detection loss
    "abl_no_freq": "- without frequency loss",  # Ablation without frequency loss
    "abl_ld001": "- lambda_d = 0.01",  # Ablation with lambda_d=0.01
    "abl_ld010": "- lambda_d = 0.1",  # Ablation with lambda_d=0.1
    "abl_w24": "- width 24",  # Ablation with width 24
    "abl_det_s8": "- detector features: stride 8 only",  # Ablation with stride-8 YOLO layer
    "gopro_w32": "NAFNet pretrained on GoPro, w32 (zero-shot)",  # Pretrained GoPro width-32
    "gopro_w64": "NAFNet pretrained on GoPro, w64 (zero-shot)",  # Pretrained GoPro width-64
    "reds_w64": "NAFNet pretrained on REDS, w64 (zero-shot)",  # Pretrained REDS width-64
}  # End LABELS dictionary
ORDER = list(LABELS)  # Preserve preferred row ordering from LABELS keys


def add_args(p):  # Register CLI flags for report generation
    p.add_argument("--split", choices=["val", "test"], default="test")  # Split whose results to summarize
    p.add_argument("--perturb", default="none")  # Perturbation subfolder suffix
    p.add_argument("--conf-recall", type=float, default=0.25)  # Confidence threshold for recall/precision/FP


def run(args):  # Invoke make_report with parsed CLI arguments
    make_report(args.split, args.perturb, args.conf_recall)  # Generate summary CSV and Markdown tables


def _label(n):  # Format method name (and optional @tag suffix) into a readable table label
    base, _, tag = n.partition("@")  # Split method name and detector tag if present
    lab = LABELS.get(base, base)  # Look up pretty label or fall back to raw name
    return f"{lab} [detector fine-tuned: {tag}]" if tag else lab  # Annotate fine-tuned detector tag


def _fmt(x, nd=3):  # Format numeric metric to fixed decimals, or '-' if missing/non-finite
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"  # Safe float formatter


def _md(rows, cols):  # Render a list of row dicts as a GitHub-flavored Markdown table
    head = "| " + " | ".join(cols) + " |"  # Build header row
    sep = "|" + "|".join(["---"] * len(cols)) + "|"  # Build Markdown separator row
    return "\n".join([head, sep] + ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows])  # Join header and rows


def make_report(split="test", perturb="none", conf_recall=0.25):  # Compute overall & tercile metrics and write CSV/MD
    import pandas as pd  # Import pandas lazily for CSV output
    from .detect import detection_metrics  # Import COCO mAP/recall evaluator
    from .evaluate import results_subdir  # Import results directory resolver

    rdir = results_subdir(split, perturb)  # Locate folder containing per-method evaluation JSONs
    files = sorted(rdir.glob("*.json"))  # Find all method JSON result files
    if not files:  # Abort if evaluation has not been run yet
        raise SystemExit(f"no results in {rdir}; run `evaluate` first")  # Exit with guidance
    data = {f.stem: load_json(f) for f in files}  # Load all per-method result JSONs keyed by filename stem
    def _key(n):  # Sort key ordering known methods first, untagged before tagged, then alphabetically
        base, _, tag = n.partition("@")  # Split base method name and tag
        return (ORDER.index(base) if base in ORDER else len(ORDER), tag != "", n)  # Return sort tuple
    names = sorted(data, key=_key)  # Sort method names for consistent table ordering

    items = {int(it["id"]): it for it in eval_items(split)}  # Index evaluation items by integer ID
    ids = sorted(set.intersection(*[set(r["id"] for r in d["images"]) for d in data.values()]))  # Use common evaluated IDs
    gts = load_pseudo_gt(split, ids)  # Load sharp-frame pseudo-GT boxes for all common IDs
    bp = np.array([items[i]["blur_psnr"] for i in ids])  # Collect blur severity (blurred-vs-sharp PSNR) per image
    q1, q2 = np.quantile(bp, [1 / 3, 2 / 3])  # Compute 33rd and 67th percentiles to split into blur terciles
    subsets = {  # Define overall and three blur-severity boolean masks
        "all": np.ones(len(ids), bool),  # Entire evaluation set
        "heavy blur (lowest PSNR third)": bp <= q1,  # Bottom third by blur PSNR
        "medium blur": (bp > q1) & (bp <= q2),  # Middle third by blur PSNR
        "light blur (highest PSNR third)": bp > q2,  # Top third by blur PSNR
    }  # End subsets mapping

    rows = []  # Collect summary records across all subsets and methods
    for subset, mask in subsets.items():  # Evaluate every method on each blur-severity subset
        sel = [i for i, k in zip(ids, mask) if k]  # Select image IDs belonging to current subset
        for n in names:  # Compute aggregated metrics for method n
            by_id = {r["id"]: r for r in data[n]["images"]}  # Index method records by image ID
            preds = [np.array(by_id[i]["preds"], np.float32).reshape(-1, 6) for i in sel]  # Gather [P,6] predictions
            met = detection_metrics(preds, [gts[i] for i in sel], conf_recall)  # Compute mAP, recall, precision, FP/img
            g = lambda key: [by_id[i][key] for i in sel if key in by_id[i]]  # noqa: E731 - helper to extract scalar metric list
            rows.append({  # Append aggregated row dictionary
                "subset": subset, "method": n, "label": _label(n), "n_img": len(sel),  # Subset and method metadata
                "mAP50": met["map50"], "mAP50_95": met["map"], "recall": met["recall"],  # Detection AP and recall
                "precision": met["precision"], "fp_per_img": met["fp_per_img"],  # Precision and false positives per image
                "psnr": float(np.mean(g("psnr"))) if g("psnr") else None,  # Mean PSNR if present
                "ssim": float(np.mean(g("ssim"))) if g("ssim") else None,  # Mean SSIM if present
                "lpips": float(np.mean(g("lpips"))) if g("lpips") else None,  # Mean LPIPS if present
                "latency_ms": float(np.mean(g("lat_ms"))), "params_m": data[n].get("params_m", 0.0),  # Mean latency & params
            })  # End row dictionary
    df = pd.DataFrame(rows)  # Convert summary rows to DataFrame
    out_csv = rdir / "summary.csv"  # Output CSV path
    df.to_csv(out_csv, index=False)  # Save summary.csv

    cols = ["Method", "mAP@0.5", "mAP@0.5:0.95", "Recall", "Precision", "FP/img", "PSNR", "SSIM", "LPIPS", "ms/img", "dmAP50 vs blurred"]  # Markdown columns
    md = [f"# Results - split `{split}`, perturbation `{perturb}`",  # Markdown report title
          f"Evaluation images: {len(ids)} (test images with >=1 pseudo-label). Default detector: "  # Summary context line 1
          f"{data[names[0]]['det_weights']}; recall/precision/FP at conf >= {conf_recall}. "  # Summary context line 2
          f"Blur terciles from PSNR(blurred, sharp): heavy <= {q1:.2f} dB, light > {q2:.2f} dB.\n"]  # Tercile cutoff note
    for subset in subsets:  # Render one Markdown table per subset
        sub = df[df.subset == subset]  # Filter rows for current subset
        base = sub[sub.method == "blurred"]["mAP50"]  # Look up un-restored blurred baseline mAP50
        base = float(base.iloc[0]) if len(base) else None  # Extract scalar baseline mAP50 if available
        trs = []  # Build formatted table rows for Markdown
        for _, r in sub.iterrows():  # Format each method row
            d = (r.mAP50 - base) if base is not None else None  # Compute mAP50 delta relative to blurred baseline
            trs.append({"Method": r.label, "mAP@0.5": _fmt(r.mAP50), "mAP@0.5:0.95": _fmt(r.mAP50_95),  # Format AP columns
                        "Recall": _fmt(r.recall), "Precision": _fmt(r.precision), "FP/img": _fmt(r.fp_per_img, 2),  # Format R/P/FP
                        "PSNR": _fmt(r.psnr, 2), "SSIM": _fmt(r.ssim), "LPIPS": _fmt(r.lpips),  # Format image quality metrics
                        "ms/img": _fmt(r.latency_ms, 1), "dmAP50 vs blurred": _fmt(d) if d is not None else "-"})  # Format delta
        md.append(f"## {subset} (n={int(sub.n_img.iloc[0])})\n")  # Append subset section heading
        md.append(_md(trs, cols) + "\n")  # Append rendered Markdown table
    (rdir / "summary.md").write_text("\n".join(md), encoding="utf-8")  # Write summary.md to results folder
    print("\n".join(md))  # Print full Markdown report to stdout
    print(f"\nsaved: {out_csv}\n       {rdir / 'summary.md'}")  # Print saved file paths
