"""Control experiment: can a DETECTOR learn to find the sharp-frame objects directly from the blurred image?

Fine-tunes YOLOv8s on the BLURRED training images, using the pseudo-labels computed on the matching SHARP
frames (YOLOv8m, conf >= 0.5) - exactly the reference used for evaluation. No deblurring is involved.

  * if this detector clearly beats off-the-shelf YOLOv8s on blurred test images, the blurred image does contain
    recoverable information and the problem is that a restoration network does not exploit it;
  * if it also stays near the baseline, the sharp-frame objects are simply not recoverable from the blurred frame.

Prerequisite:  pseudo-labels --split train   (and val / test as before)
Then evaluate with:  evaluate --methods blurred sharp --det-weights <best.pt> --tag ft
"""
from __future__ import annotations

import os
import shutil

from . import config
from .utils import load_items, pseudo_dir


def add_args(p):
    p.add_argument("--source", choices=["blurred", "sharp"], default="blurred",
                   help="which images to train on ('sharp' = upper-bound control: same labels, sharp input)")
    p.add_argument("--weights", default="yolov8s.pt", help="same architecture as the evaluation detector")
    p.add_argument("--name", default=None)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch", type=int, default=8, help="use 4 if you run out of VRAM")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--lr0", type=float, default=0.0003)
    p.add_argument("--freeze", type=int, default=0, help="freeze the first N layers (10 = backbone only)")
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)


def _link(src: str, dst) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)  # hard link: no extra disk space, no admin rights needed on NTFS
    except OSError:
        shutil.copy2(src, dst)


def build_dataset(source: str):
    root = config.data_dir() / "yolo_ft" / source
    for split in ("train", "val"):
        ldir_src = pseudo_dir(split) / "labels"
        if not ldir_src.exists():
            raise SystemExit(f"{ldir_src} missing. Run `pseudo-labels --split {split}` first.")
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        n_img = n_box = 0
        for it in load_items(split):
            stem = f"{int(it['id']):06d}"
            _link(it["blur" if source == "blurred" else "sharp"], root / "images" / split / f"{stem}.png")
            lab = ldir_src / f"{stem}.txt"
            text = lab.read_text() if lab.exists() else ""
            (root / "labels" / split / f"{stem}.txt").write_text(text)
            n_img += 1
            n_box += len([l for l in text.splitlines() if l.strip()])
        print(f"{split}: {n_img} images, {n_box} reference boxes")
    return root


def run(args):
    import torch
    import yaml
    from ultralytics import YOLO

    root = build_dataset(args.source)
    model = YOLO(args.weights)
    names = {int(k): v for k, v in model.names.items()}
    cfg = {"path": root.resolve().as_posix(), "train": "images/train", "val": "images/val", "names": names}
    yaml_path = root / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=True))
    name = args.name or f"ft_{args.source}"
    project = (config.runs_dir() / "yolo_ft").resolve()
    model.train(
        data=str(yaml_path), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=0 if torch.cuda.is_available() else "cpu", workers=args.workers, optimizer="AdamW",
        lr0=args.lr0, cos_lr=True, warmup_epochs=1, freeze=args.freeze if args.freeze > 0 else None, patience=args.patience,
        project=str(project), name=name, exist_ok=True, plots=False, seed=args.seed, verbose=False,
    )
    best = project / name / "weights" / "best.pt"
    print(f"\nbest weights: {best}")
    print("evaluate it on the test set with:")
    print(f"  uv run python -m deblurdet evaluate --split test --methods blurred sharp --det-weights \"{best}\" --tag ft_{args.source} --no-lpips")
