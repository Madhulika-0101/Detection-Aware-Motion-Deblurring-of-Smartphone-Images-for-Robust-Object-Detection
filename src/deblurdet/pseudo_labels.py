"""Phase 3: pseudo ground truth = YOLOv8m detections on the SHARP image (conf >= 0.5)."""
from __future__ import annotations  # Enable postponed evaluation of type annotations

from .utils import load_items, pseudo_dir, read_rgb, save_json  # Import manifest, path, image, and JSON helpers


def add_args(p):  # Register CLI flags for pseudo-label generation
    p.add_argument("--split", choices=["train", "val", "test"], default="test")  # Dataset split to annotate
    p.add_argument("--model", default="yolov8m.pt")  # Strong teacher YOLO model weights
    p.add_argument("--conf", type=float, default=0.5)  # Confidence threshold for keeping pseudo-GT boxes
    p.add_argument("--imgsz", type=int, default=640)  # YOLO inference resolution
    p.add_argument("--min-box-area", type=float, default=0.0, help="drop boxes smaller than this fraction of the image")  # Area filter
    p.add_argument("--batch", type=int, default=8)  # Batch size for YOLO inference


def run(args):  # Run teacher detector on sharp images and save YOLO-format pseudo-labels
    from tqdm import tqdm  # Import tqdm for progress bar
    from .detect import load_yolo, predict_boxes  # Import YOLO loader and predictor

    items = load_items(args.split)  # Load dataset items for the chosen split
    model = load_yolo(args.model)  # Load teacher YOLO detector weights
    ldir = pseudo_dir(args.split) / "labels"  # Target directory for per-image YOLO .txt label files
    ldir.mkdir(parents=True, exist_ok=True)  # Ensure labels directory exists
    counts, per_class = {}, {}  # Track box counts per image and per object class
    for s in tqdm(range(0, len(items), args.batch), desc=f"pseudo-labels [{args.split}]"):  # Process items in batches
        chunk = items[s:s + args.batch]  # Slice current batch of items
        imgs = [read_rgb(it["sharp"]) for it in chunk]  # Read sharp reference images for this batch
        dets = predict_boxes(model, imgs, imgsz=args.imgsz, conf=args.conf, iou=0.7, max_det=100)  # Run YOLO on sharp frames
        for it, d in zip(chunk, dets):  # Format and write detections for each image
            lines = []  # Store YOLO label lines for this image
            for x1, y1, x2, y2, c, k in d:  # Iterate over detected [x1,y1,x2,y2,conf,cls] boxes
                w, h = x2 - x1, y2 - y1  # Compute normalized box width and height
                if w * h < args.min_box_area:  # Skip tiny boxes below minimum area threshold
                    continue  # Ignore box
                lines.append(f"{int(k)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {w:.6f} {h:.6f}")  # Format YOLO cx,cy,w,h line
                per_class[int(k)] = per_class.get(int(k), 0) + 1  # Increment class occurrence counter
            (ldir / f"{int(it['id']):06d}.txt").write_text("\n".join(lines))  # Write label file (empty if 0 boxes)
            counts[str(int(it["id"]))] = len(lines)  # Record box count for this image ID
    n_with = sum(1 for v in counts.values() if v > 0)  # Count images with at least one pseudo-label box
    names = model.names  # Map class indices to human-readable class names
    top = sorted(per_class.items(), key=lambda kv: -kv[1])[:8]  # Find top 8 most frequent classes
    save_json({"model": args.model, "conf": args.conf, "imgsz": args.imgsz, "counts": counts,  # Save index metadata and counts
               "class_counts": {names[k]: v for k, v in per_class.items()}},  # Store class histogram by name
              pseudo_dir(args.split) / "index.json")  # Write index.json
    print(f"{n_with}/{len(items)} images have >=1 reference object ({sum(counts.values())} boxes).")  # Print coverage summary
    print("top classes:", ", ".join(f"{names[k]}={v}" for k, v in top))  # Print top detected object classes
