"""Phase 6: run every method on the evaluation set; store per-image metrics + detections.

Evaluation set = images of the split with >=1 pseudo-label box.
Detector = YOLOv8s (different from the YOLOv8n used inside the loss and YOLOv8m used for the labels).
"""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import time  # Import time to measure restoration latency per image

import numpy as np  # Import NumPy for perturbations, rounding, and RNG

from . import config  # Import config to locate results directory
from .utils import eval_items, load_json, read_rgb, save_json  # Import evaluation item loader and I/O helpers

DEFAULT_STRENGTH = {"noise": 0.03, "dark": 0.5, "bright": 1.5}  # Default perturbation intensities per robustness mode


def add_args(p):  # Register evaluation CLI flags
    p.add_argument("--split", choices=["val", "test"], default="test")  # Evaluation split
    p.add_argument("--methods", nargs="+", default=["auto"],  # Methods to evaluate
                   help="sharp blurred unsharp wiener <run names> ; 'auto' = 4 built-ins + every run with best.pt")  # Methods help
    p.add_argument("--ckpt", default="best.pt", help="checkpoint file inside each run folder")  # Checkpoint filename
    p.add_argument("--det-weights", default="yolov8s.pt")  # Evaluation detector weights
    p.add_argument("--imgsz", type=int, default=640)  # Detector inference image size
    p.add_argument("--conf-recall", type=float, default=0.25, help="confidence for recall/precision/FP numbers")  # Operating threshold
    p.add_argument("--tile", type=int, default=512, help="inference tile (0 = whole image)")  # Tiled inference patch size
    p.add_argument("--overlap", type=int, default=32)  # Tile overlap in pixels
    p.add_argument("--perturb", choices=["none", "noise", "dark", "bright"], default="none",  # Optional input corruption
                   help="robustness test: perturb the BLURRED input (reference stays untouched)")  # Perturbation help
    p.add_argument("--perturb-strength", type=float, default=None,  # Override default perturbation strength
                   help="noise: sigma in [0,1]; dark/bright: gain")  # Strength help
    p.add_argument("--no-lpips", action="store_true")  # Skip perceptual LPIPS computation for faster runs
    p.add_argument("--limit", type=int, default=0, help="debug: evaluate only first N images")  # Debug image cap
    p.add_argument("--force", action="store_true", help="recompute cached method results")  # Ignore cached JSON results
    p.add_argument("--tag", default="", help="suffix for result files, e.g. ft_blurred when using fine-tuned --det-weights")  # File tag
    p.add_argument("--no-report", action="store_true")  # Skip generating summary report after evaluation


def perturb_image(img, kind, strength, seed):  # Apply deterministic noise or brightness scaling to uint8 RGB image
    if kind == "none":  # Return image unchanged when perturbation is disabled
        return img  # Unmodified image
    x = img.astype(np.float32) / 255.0  # Convert uint8 image to float32 in [0, 1]
    if kind == "noise":  # Add seeded zero-mean Gaussian noise
        x = x + np.random.default_rng(seed).normal(0, strength, x.shape).astype(np.float32)  # Sample per-pixel noise
    else:  # Scale brightness for 'dark' or 'bright' perturbation
        x = x * strength  # Multiply pixel intensities by gain factor
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)  # Clip, round, and convert back to uint8


def results_subdir(split, perturb):  # Build output directory path for evaluation JSONs and summary tables
    return config.results_dir() / (split if perturb == "none" else f"{split}__{perturb}")  # Append __perturb if active


def run(args):  # Run restoration, quality metrics, and object detection across all requested methods
    import torch  # Import PyTorch lazily
    from skimage.metrics import structural_similarity  # Import SSIM metric
    from tqdm import tqdm  # Import tqdm for progress bars

    from .detect import load_yolo, predict_boxes  # Import detector loader and predictor
    from .methods import BUILTIN, available_runs, build_processor  # Import method registry and processor builder
    from .utils import get_device, psnr_u8  # Import device selector and PSNR metric

    device = get_device()  # Select CUDA GPU if available else CPU
    methods = list(args.methods)  # Copy requested method list
    if methods == ["auto"]:  # Expand 'auto' to built-in baselines plus all trained runs
        methods = list(BUILTIN) + available_runs()  # Combine built-ins and trained run names
    items = eval_items(args.split)  # Load split items that contain >=1 pseudo-label box
    if args.limit:  # Truncate evaluation list when --limit is specified
        items = items[: args.limit]  # Keep first N images
    strength = args.perturb_strength if args.perturb_strength is not None else DEFAULT_STRENGTH.get(args.perturb, 0)  # Resolve strength
    out_dir = results_subdir(args.split, args.perturb)  # Resolve results subdirectory
    print(f"{len(items)} evaluation images ({args.split}) | perturb={args.perturb} | methods: {methods}")  # Print evaluation header

    det = load_yolo(args.det_weights)  # Load evaluation object detector
    lp = None  # Default LPIPS model to None if disabled
    if not args.no_lpips:  # Load AlexNet LPIPS perceptual metric unless --no-lpips is set
        import lpips  # Import lpips package lazily
        lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()  # Initialize frozen LPIPS scorer on device

    for m in methods:  # Evaluate each method one by one
        out_path = out_dir / (f"{m}@{args.tag}.json" if args.tag else f"{m}.json")  # Output JSON path with optional @tag
        if out_path.exists() and not args.force:  # Skip method if cached result exists and --force is off
            print(f"[cached] {m}")  # Notify cached hit
            continue  # Move to next method
        proc = build_processor(m, device, args.tile, args.overlap, True, args.ckpt)  # Build image processor for method m
        records, buf, meta = [], [], []  # Initialize result records and batch buffers for YOLO

        def flush():  # Run batched YOLO detection on buffered restored images and store predictions
            if not buf:  # Do nothing if buffer is empty
                return  # Early exit
            dets = predict_boxes(det, buf, imgsz=args.imgsz, conf=0.001, iou=0.7, max_det=100)  # Predict boxes at low conf for mAP
            for r, d in zip(meta, dets):  # Attach rounded detections to each image's metric record
                r["preds"] = np.round(d, 4).tolist()  # Store rounded [N, 6] detections as JSON-serializable list
                records.append(r)  # Append completed image record
            buf.clear()  # Clear image batch buffer
            meta.clear()  # Clear metadata batch buffer

        for it in tqdm(items, desc=m):  # Iterate over evaluation images
            blur, sharp = read_rgb(it["blur"]), read_rgb(it["sharp"])  # Load blurred and sharp reference frames
            src = sharp if m == "sharp" else perturb_image(blur, args.perturb, strength, int(it["id"]))  # Select/perturb input
            if proc.learned and device.type == "cuda":  # Synchronize GPU before timing learned models
                torch.cuda.synchronize()  # Flush queued CUDA work
            t0 = time.perf_counter()  # Start restoration timer
            res = proc.fn(src)  # Run restoration or baseline function
            if proc.learned and device.type == "cuda":  # Synchronize GPU before stopping timer
                torch.cuda.synchronize()  # Wait for restoration kernels to finish
            lat = (time.perf_counter() - t0) * 1000  # Compute restoration latency in milliseconds
            rec = {"id": int(it["id"]), "lat_ms": round(lat, 2)}  # Start per-image result record
            if m != "sharp":  # Compute PSNR, SSIM, and LPIPS against sharp reference (skip for sharp upper bound)
                rec["psnr"] = round(psnr_u8(res, sharp), 4)  # Compute PSNR in dB
                rec["ssim"] = round(float(structural_similarity(res, sharp, channel_axis=2, data_range=255)), 5)  # Compute RGB SSIM
                if lp is not None:  # Compute LPIPS if enabled
                    with torch.no_grad():  # Disable gradient tracking for LPIPS
                        a = torch.from_numpy(res).to(device).permute(2, 0, 1)[None].float() / 127.5 - 1  # Normalize restored to [-1,1]
                        b = torch.from_numpy(sharp).to(device).permute(2, 0, 1)[None].float() / 127.5 - 1  # Normalize sharp to [-1,1]
                        rec["lpips"] = round(float(lp(a, b).item()), 5)  # Compute scalar LPIPS distance
            buf.append(res)  # Queue restored image for batched YOLO detection
            meta.append(rec)  # Queue matching metric record
            if len(buf) >= 8:  # Flush detector batch every 8 images
                flush()  # Run YOLO on current batch
        flush()  # Process any remaining images in buffer
        records.sort(key=lambda r: r["id"])  # Sort per-image records deterministically by image ID
        save_json({"method": m + (f"@{args.tag}" if args.tag else ""), "split": args.split, "perturb": args.perturb, "strength": strength,  # Save method JSON
                   "det_weights": args.det_weights, "params_m": proc.params_m, "images": records}, out_path)  # Write JSON to out_path
    if not args.no_report:  # Automatically aggregate tables unless --no-report was passed
        from . import report  # Import report module lazily
        report.make_report(args.split, args.perturb, args.conf_recall)  # Build summary CSV and Markdown tables
