"""Deblur your own photos (Phase 8: own-captured blurred phone photos)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .utils import read_rgb, write_rgb

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def add_args(p):
    p.add_argument("--ckpt", required=True, help="e.g. runs/deblurdet/best.pt")
    p.add_argument("--input", required=True, help="image file or folder")
    p.add_argument("--output", default="outputs")
    p.add_argument("--max-side", type=int, default=1280, help="resize so the long side <= this (training scale); 0 = keep")
    p.add_argument("--tile", type=int, default=512)
    p.add_argument("--overlap", type=int, default=32)
    p.add_argument("--detect", action="store_true", help="also save side-by-side detections (YOLOv8s)")
    p.add_argument("--det-weights", default="yolov8s.pt")
    p.add_argument("--conf", type=float, default=0.25)


def load_for_inference(path, max_side):
    img = read_rgb(path)
    h, w = img.shape[:2]
    if max_side and max(h, w) > max_side:
        s = max_side / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


def run(args):
    from .detect import draw_boxes, load_yolo, predict_boxes
    from .methods import load_checkpoint
    from .restore import restore_image
    from .utils import get_device

    device = get_device()
    model, _ = load_checkpoint(args.ckpt, device)
    src = Path(args.input)
    files = sorted(f for f in src.iterdir() if f.suffix.lower() in EXT) if src.is_dir() else [src]
    out = Path(args.output)
    det = load_yolo(args.det_weights) if args.detect else None
    for f in files:
        img = load_for_inference(f, args.max_side)
        res = restore_image(model, img, device, args.tile, args.overlap)
        write_rgb(out / f"{f.stem}_deblurred.png", res)
        msg = f"{f.name} -> {out / (f.stem + '_deblurred.png')}"
        if det is not None:
            d_in, d_out = predict_boxes(det, [img, res], conf=args.conf, iou=0.7)
            n_in, n_out = int((d_in[:, 4] >= args.conf).sum()), int((d_out[:, 4] >= args.conf).sum())
            side = np.hstack([draw_boxes(img, d_in, det.names, args.conf), draw_boxes(res, d_out, det.names, args.conf)])
            write_rgb(out / f"{f.stem}_compare.jpg", side)
            msg += f" | detections: blurred {n_in} -> deblurred {n_out}"
        print(msg)
