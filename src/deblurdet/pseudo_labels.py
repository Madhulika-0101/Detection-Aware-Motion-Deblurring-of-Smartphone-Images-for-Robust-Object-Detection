"""Phase 3: pseudo ground truth = YOLOv8m detections on the SHARP image (conf >= 0.5)."""
from __future__ import annotations

from .utils import load_items, pseudo_dir, read_rgb, save_json


def add_args(p):
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--model", default="yolov8m.pt")
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--min-box-area", type=float, default=0.0, help="drop boxes smaller than this fraction of the image")
    p.add_argument("--batch", type=int, default=8)


def run(args):
    from tqdm import tqdm
    from .detect import load_yolo, predict_boxes

    items = load_items(args.split)
    model = load_yolo(args.model)
    ldir = pseudo_dir(args.split) / "labels"
    ldir.mkdir(parents=True, exist_ok=True)
    counts, per_class = {}, {}
    for s in tqdm(range(0, len(items), args.batch), desc=f"pseudo-labels [{args.split}]"):
        chunk = items[s:s + args.batch]
        imgs = [read_rgb(it["sharp"]) for it in chunk]
        dets = predict_boxes(model, imgs, imgsz=args.imgsz, conf=args.conf, iou=0.7, max_det=100)
        for it, d in zip(chunk, dets):
            lines = []
            for x1, y1, x2, y2, c, k in d:
                w, h = x2 - x1, y2 - y1
                if w * h < args.min_box_area:
                    continue
                lines.append(f"{int(k)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {w:.6f} {h:.6f}")
                per_class[int(k)] = per_class.get(int(k), 0) + 1
            (ldir / f"{int(it['id']):06d}.txt").write_text("\n".join(lines))
            counts[str(int(it["id"]))] = len(lines)
    n_with = sum(1 for v in counts.values() if v > 0)
    names = model.names
    top = sorted(per_class.items(), key=lambda kv: -kv[1])[:8]
    save_json({"model": args.model, "conf": args.conf, "imgsz": args.imgsz, "counts": counts,
               "class_counts": {names[k]: v for k, v in per_class.items()}},
              pseudo_dir(args.split) / "index.json")
    print(f"{n_with}/{len(items)} images have >=1 reference object ({sum(counts.values())} boxes).")
    print("top classes:", ", ".join(f"{names[k]}={v}" for k, v in top))
