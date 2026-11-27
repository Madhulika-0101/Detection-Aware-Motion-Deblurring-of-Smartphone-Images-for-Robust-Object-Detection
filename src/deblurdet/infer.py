"""Deblur your own photos (Phase 8: own-captured blurred phone photos)."""
from __future__ import annotations  # Enable postponed evaluation of type annotations

from pathlib import Path  # Import Path for iterating input files and building output paths

import cv2  # Import OpenCV for resizing large photos
import numpy as np  # Import NumPy for stacking side-by-side comparison images

from .utils import read_rgb, write_rgb  # Import Unicode-safe RGB image I/O helpers

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}  # Supported input photo file extensions


def add_args(p):  # Register CLI flags for standalone photo deblurring inference
    p.add_argument("--ckpt", required=True, help="e.g. runs/deblurdet/best.pt")  # Trained restoration checkpoint
    p.add_argument("--input", required=True, help="image file or folder")  # Input image or folder of images
    p.add_argument("--output", default="outputs")  # Output folder for restored images
    p.add_argument("--max-side", type=int, default=1280, help="resize so the long side <= this (training scale); 0 = keep")  # Resize cap
    p.add_argument("--tile", type=int, default=512)  # Tiled inference patch size
    p.add_argument("--overlap", type=int, default=32)  # Tile overlap in pixels
    p.add_argument("--detect", action="store_true", help="also save side-by-side detections (YOLOv8s)")  # Optional detection comparison
    p.add_argument("--det-weights", default="yolov8s.pt")  # Detector weights when --detect is enabled
    p.add_argument("--conf", type=float, default=0.25)  # Confidence threshold for drawing detections


def load_for_inference(path, max_side):  # Load an RGB image and optionally downscale its longest side to max_side
    img = read_rgb(path)  # Read image from disk as uint8 RGB
    h, w = img.shape[:2]  # Read original height and width
    if max_side and max(h, w) > max_side:  # Downscale proportionally if image exceeds max_side
        s = max_side / max(h, w)  # Compute scale factor
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)  # Resize using area interpolation
    return img  # Return resized RGB image


def run(args):  # Deblur one image or a folder of images, optionally saving YOLO detection comparisons
    from .detect import draw_boxes, load_yolo, predict_boxes  # Import detector helpers lazily
    from .methods import load_checkpoint  # Import restoration checkpoint loader
    from .restore import restore_image  # Import tiled restoration helper
    from .utils import get_device  # Import device selector

    device = get_device()  # Select CUDA GPU if available else CPU
    model, _ = load_checkpoint(args.ckpt, device)  # Load restoration model onto device
    src = Path(args.input)  # Convert input path to Path object
    files = sorted(f for f in src.iterdir() if f.suffix.lower() in EXT) if src.is_dir() else [src]  # Gather input image(s)
    out = Path(args.output)  # Resolve output directory Path
    det = load_yolo(args.det_weights) if args.detect else None  # Load YOLO detector only when --detect is set
    for f in files:  # Process each input photo
        img = load_for_inference(f, args.max_side)  # Load and resize photo
        res = restore_image(model, img, device, args.tile, args.overlap)  # Run tiled restoration inference
        write_rgb(out / f"{f.stem}_deblurred.png", res)  # Save restored image as PNG
        msg = f"{f.name} -> {out / (f.stem + '_deblurred.png')}"  # Start console status line
        if det is not None:  # Run and visualize YOLO detections on blurred vs deblurred pair
            d_in, d_out = predict_boxes(det, [img, res], conf=args.conf, iou=0.7)  # Predict boxes on both images
            n_in, n_out = int((d_in[:, 4] >= args.conf).sum()), int((d_out[:, 4] >= args.conf).sum())  # Count boxes
            side = np.hstack([draw_boxes(img, d_in, det.names, args.conf), draw_boxes(res, d_out, det.names, args.conf)])  # Side-by-side image
            write_rgb(out / f"{f.stem}_compare.jpg", side)  # Save annotated comparison JPEG
            msg += f" | detections: blurred {n_in} -> deblurred {n_out}"  # Append detection counts to message
        print(msg)  # Print summary line for current photo
