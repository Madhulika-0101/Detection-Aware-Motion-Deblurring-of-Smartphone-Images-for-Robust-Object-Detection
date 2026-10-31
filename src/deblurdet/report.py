"""Aggregate per-image results into tables: overall and per blur-severity tercile."""
from __future__ import annotations

import numpy as np

from .utils import eval_items, load_json, load_pseudo_gt

LABELS = {
    "sharp": "Sharp image (upper reference)",
    "blurred": "No restoration (blurred)",
    "unsharp": "Classical: unsharp mask",
    "wiener": "Classical: Wiener (fixed kernel)",
    "unet_l1": "Small U-Net (L1)",
    "nafnet16_l1": "NAFNet-16 (L1 only)",
    "deblurdet": "DeblurDet (full)",
    "abl_no_det": "- without detection loss",
    "abl_no_freq": "- without frequency loss",
    "abl_ld001": "- lambda_d = 0.01",
    "abl_ld010": "- lambda_d = 0.1",
    "abl_w24": "- width 24",
    "abl_det_s8": "- detector features: stride 8 only",
    "gopro_w32": "NAFNet pretrained on GoPro, w32 (zero-shot)",
    "gopro_w64": "NAFNet pretrained on GoPro, w64 (zero-shot)",
    "reds_w64": "NAFNet pretrained on REDS, w64 (zero-shot)",
}
ORDER = list(LABELS)


def add_args(p):
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--perturb", default="none")
    p.add_argument("--conf-recall", type=float, default=0.25)


def run(args):
    make_report(args.split, args.perturb, args.conf_recall)


def _label(n):
    base, _, tag = n.partition("@")
    lab = LABELS.get(base, base)
    return f"{lab} [detector fine-tuned: {tag}]" if tag else lab


def _fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def _md(rows, cols):
    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    return "\n".join([head, sep] + ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows])


def make_report(split="test", perturb="none", conf_recall=0.25):
    import pandas as pd
    from .detect import detection_metrics
    from .evaluate import results_subdir

    rdir = results_subdir(split, perturb)
    files = sorted(rdir.glob("*.json"))
    if not files:
        raise SystemExit(f"no results in {rdir}; run `evaluate` first")
    data = {f.stem: load_json(f) for f in files}
    def _key(n):
        base, _, tag = n.partition("@")
        return (ORDER.index(base) if base in ORDER else len(ORDER), tag != "", n)
    names = sorted(data, key=_key)

    items = {int(it["id"]): it for it in eval_items(split)}
    ids = sorted(set.intersection(*[set(r["id"] for r in d["images"]) for d in data.values()]))
    gts = load_pseudo_gt(split, ids)
    bp = np.array([items[i]["blur_psnr"] for i in ids])
    q1, q2 = np.quantile(bp, [1 / 3, 2 / 3])
    subsets = {
        "all": np.ones(len(ids), bool),
        "heavy blur (lowest PSNR third)": bp <= q1,
        "medium blur": (bp > q1) & (bp <= q2),
        "light blur (highest PSNR third)": bp > q2,
    }

    rows = []
    for subset, mask in subsets.items():
        sel = [i for i, k in zip(ids, mask) if k]
        for n in names:
            by_id = {r["id"]: r for r in data[n]["images"]}
            preds = [np.array(by_id[i]["preds"], np.float32).reshape(-1, 6) for i in sel]
            met = detection_metrics(preds, [gts[i] for i in sel], conf_recall)
            g = lambda key: [by_id[i][key] for i in sel if key in by_id[i]]  # noqa: E731
            rows.append({
                "subset": subset, "method": n, "label": _label(n), "n_img": len(sel),
                "mAP50": met["map50"], "mAP50_95": met["map"], "recall": met["recall"],
                "precision": met["precision"], "fp_per_img": met["fp_per_img"],
                "psnr": float(np.mean(g("psnr"))) if g("psnr") else None,
                "ssim": float(np.mean(g("ssim"))) if g("ssim") else None,
                "lpips": float(np.mean(g("lpips"))) if g("lpips") else None,
                "latency_ms": float(np.mean(g("lat_ms"))), "params_m": data[n].get("params_m", 0.0),
            })
    df = pd.DataFrame(rows)
    out_csv = rdir / "summary.csv"
    df.to_csv(out_csv, index=False)

    cols = ["Method", "mAP@0.5", "mAP@0.5:0.95", "Recall", "Precision", "FP/img", "PSNR", "SSIM", "LPIPS", "ms/img", "dmAP50 vs blurred"]
    md = [f"# Results - split `{split}`, perturbation `{perturb}`",
          f"Evaluation images: {len(ids)} (test images with >=1 pseudo-label). Default detector: "
          f"{data[names[0]]['det_weights']}; recall/precision/FP at conf >= {conf_recall}. "
          f"Blur terciles from PSNR(blurred, sharp): heavy <= {q1:.2f} dB, light > {q2:.2f} dB.\n"]
    for subset in subsets:
        sub = df[df.subset == subset]
        base = sub[sub.method == "blurred"]["mAP50"]
        base = float(base.iloc[0]) if len(base) else None
        trs = []
        for _, r in sub.iterrows():
            d = (r.mAP50 - base) if base is not None else None
            trs.append({"Method": r.label, "mAP@0.5": _fmt(r.mAP50), "mAP@0.5:0.95": _fmt(r.mAP50_95),
                        "Recall": _fmt(r.recall), "Precision": _fmt(r.precision), "FP/img": _fmt(r.fp_per_img, 2),
                        "PSNR": _fmt(r.psnr, 2), "SSIM": _fmt(r.ssim), "LPIPS": _fmt(r.lpips),
                        "ms/img": _fmt(r.latency_ms, 1), "dmAP50 vs blurred": _fmt(d) if d is not None else "-"})
        md.append(f"## {subset} (n={int(sub.n_img.iloc[0])})\n")
        md.append(_md(trs, cols) + "\n")
    (rdir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\nsaved: {out_csv}\n       {rdir / 'summary.md'}")
