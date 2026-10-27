"""Phase 6: run every method on the evaluation set; store per-image metrics + detections.

Evaluation set = images of the split with >=1 pseudo-label box.
Detector = YOLOv8s (different from the YOLOv8n used inside the loss and YOLOv8m used for the labels).
"""
from __future__ import annotations

import time

import numpy as np

from . import config
from .utils import eval_items, load_json, read_rgb, save_json

DEFAULT_STRENGTH = {"noise": 0.03, "dark": 0.5, "bright": 1.5}


def add_args(p):
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--methods", nargs="+", default=["auto"],
                   help="sharp blurred unsharp wiener <run names> ; 'auto' = 4 built-ins + every run with best.pt")
    p.add_argument("--ckpt", default="best.pt", help="checkpoint file inside each run folder")
    p.add_argument("--det-weights", default="yolov8s.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf-recall", type=float, default=0.25, help="confidence for recall/precision/FP numbers")
    p.add_argument("--tile", type=int, default=512, help="inference tile (0 = whole image)")
    p.add_argument("--overlap", type=int, default=32)
    p.add_argument("--perturb", choices=["none", "noise", "dark", "bright"], default="none",
                   help="robustness test: perturb the BLURRED input (reference stays untouched)")
    p.add_argument("--perturb-strength", type=float, default=None,
                   help="noise: sigma in [0,1]; dark/bright: gain")
    p.add_argument("--no-lpips", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="debug: evaluate only first N images")
    p.add_argument("--force", action="store_true", help="recompute cached method results")
    p.add_argument("--tag", default="", help="suffix for result files, e.g. ft_blurred when using fine-tuned --det-weights")
    p.add_argument("--no-report", action="store_true")


def perturb_image(img, kind, strength, seed):
    if kind == "none":
        return img
    x = img.astype(np.float32) / 255.0
    if kind == "noise":
        x = x + np.random.default_rng(seed).normal(0, strength, x.shape).astype(np.float32)
    else:
        x = x * strength
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def results_subdir(split, perturb):
    return config.results_dir() / (split if perturb == "none" else f"{split}__{perturb}")


def run(args):
    import torch
    from skimage.metrics import structural_similarity
    from tqdm import tqdm

    from .detect import load_yolo, predict_boxes
    from .methods import BUILTIN, available_runs, build_processor
    from .utils import get_device, psnr_u8

    device = get_device()
    methods = list(args.methods)
    if methods == ["auto"]:
        methods = list(BUILTIN) + available_runs()
    items = eval_items(args.split)
    if args.limit:
        items = items[: args.limit]
    strength = args.perturb_strength if args.perturb_strength is not None else DEFAULT_STRENGTH.get(args.perturb, 0)
    out_dir = results_subdir(args.split, args.perturb)
    print(f"{len(items)} evaluation images ({args.split}) | perturb={args.perturb} | methods: {methods}")

    det = load_yolo(args.det_weights)
    lp = None
    if not args.no_lpips:
        import lpips
        lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    for m in methods:
        out_path = out_dir / (f"{m}@{args.tag}.json" if args.tag else f"{m}.json")
        if out_path.exists() and not args.force:
            print(f"[cached] {m}")
            continue
        proc = build_processor(m, device, args.tile, args.overlap, True, args.ckpt)
        records, buf, meta = [], [], []

        def flush():
            if not buf:
                return
            dets = predict_boxes(det, buf, imgsz=args.imgsz, conf=0.001, iou=0.7, max_det=100)
            for r, d in zip(meta, dets):
                r["preds"] = np.round(d, 4).tolist()
                records.append(r)
            buf.clear()
            meta.clear()

        for it in tqdm(items, desc=m):
            blur, sharp = read_rgb(it["blur"]), read_rgb(it["sharp"])
            src = sharp if m == "sharp" else perturb_image(blur, args.perturb, strength, int(it["id"]))
            if proc.learned and device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = proc.fn(src)
            if proc.learned and device.type == "cuda":
                torch.cuda.synchronize()
            lat = (time.perf_counter() - t0) * 1000
            rec = {"id": int(it["id"]), "lat_ms": round(lat, 2)}
            if m != "sharp":
                rec["psnr"] = round(psnr_u8(res, sharp), 4)
                rec["ssim"] = round(float(structural_similarity(res, sharp, channel_axis=2, data_range=255)), 5)
                if lp is not None:
                    with torch.no_grad():
                        a = torch.from_numpy(res).to(device).permute(2, 0, 1)[None].float() / 127.5 - 1
                        b = torch.from_numpy(sharp).to(device).permute(2, 0, 1)[None].float() / 127.5 - 1
                        rec["lpips"] = round(float(lp(a, b).item()), 5)
            buf.append(res)
            meta.append(rec)
            if len(buf) >= 8:
                flush()
        flush()
        records.sort(key=lambda r: r["id"])
        save_json({"method": m + (f"@{args.tag}" if args.tag else ""), "split": args.split, "perturb": args.perturb, "strength": strength,
                   "det_weights": args.det_weights, "params_m": proc.params_m, "images": records}, out_path)
    if not args.no_report:
        from . import report
        report.make_report(args.split, args.perturb, args.conf_recall)
