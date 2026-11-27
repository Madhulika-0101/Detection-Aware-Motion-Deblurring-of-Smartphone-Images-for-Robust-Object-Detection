"""Control experiment: can a DETECTOR learn to find the sharp-frame objects directly from the blurred image?

Fine-tunes YOLOv8s on the BLURRED training images, using the pseudo-labels computed on the matching SHARP
frames (YOLOv8m, conf >= 0.5) - exactly the reference used for evaluation. No deblurring is involved.

  * if this detector clearly beats off-the-shelf YOLOv8s on blurred test images, the blurred image does contain
    recoverable information and the problem is that a restoration network does not exploit it;
  * if it also stays near the baseline, the sharp-frame objects are simply not recoverable from the blurred frame.

Prerequisite:  pseudo-labels --split train   (and val / test as before)
Then evaluate with:  evaluate --methods blurred sharp --det-weights <best.pt> --tag ft
"""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import os  # Import os for creating hard links without duplicating image files
import shutil  # Import shutil as fallback file copy when hard-linking fails

from . import config  # Import config to locate data and runs directories
from .utils import load_items, pseudo_dir  # Import manifest loader and pseudo-label path helper


def add_args(p):  # Register CLI flags for detector fine-tuning control experiment
    p.add_argument("--source", choices=["blurred", "sharp"], default="blurred",  # Image domain to train detector on
                   help="which images to train on ('sharp' = upper-bound control: same labels, sharp input)")  # Source help
    p.add_argument("--weights", default="yolov8s.pt", help="same architecture as the evaluation detector")  # Initial YOLO weights
    p.add_argument("--name", default=None)  # Custom run name under runs/yolo_ft/
    p.add_argument("--epochs", type=int, default=25)  # Number of YOLO fine-tuning epochs
    p.add_argument("--batch", type=int, default=8, help="use 4 if you run out of VRAM")  # Training batch size
    p.add_argument("--imgsz", type=int, default=640)  # YOLO training input resolution
    p.add_argument("--lr0", type=float, default=0.0003)  # Initial AdamW learning rate
    p.add_argument("--freeze", type=int, default=0, help="freeze the first N layers (10 = backbone only)")  # Frozen layer count
    p.add_argument("--patience", type=int, default=10)  # Early-stopping patience in epochs
    p.add_argument("--workers", type=int, default=2)  # DataLoader worker threads
    p.add_argument("--seed", type=int, default=0)  # Random seed for YOLO training


def _link(src: str, dst) -> None:  # Link or copy image from src to dst if dst does not yet exist
    if dst.exists():  # Skip if destination file already exists
        return  # Nothing to do
    try:  # Prefer NTFS/POSIX hard link to save disk space
        os.link(src, dst)  # hard link: no extra disk space, no admin rights needed on NTFS
    except OSError:  # Fall back to file copy across different filesystems/drives
        shutil.copy2(src, dst)  # Copy file preserving metadata


def build_dataset(source: str):  # Assemble Ultralytics-compatible images/labels folder for train and val
    root = config.data_dir() / "yolo_ft" / source  # Output dataset root for fine-tuning
    for split in ("train", "val"):  # Build both train and val subdirectories
        ldir_src = pseudo_dir(split) / "labels"  # Locate precomputed sharp-frame pseudo-label folder
        if not ldir_src.exists():  # Ensure pseudo-labels exist before building dataset
            raise SystemExit(f"{ldir_src} missing. Run `pseudo-labels --split {split}` first.")  # Abort with instruction
        (root / "images" / split).mkdir(parents=True, exist_ok=True)  # Create split images directory
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)  # Create split labels directory
        n_img = n_box = 0  # Track total linked images and reference boxes
        for it in load_items(split):  # Iterate over all items in the split
            stem = f"{int(it['id']):06d}"  # Format 6-digit image stem
            _link(it["blur" if source == "blurred" else "sharp"], root / "images" / split / f"{stem}.png")  # Link chosen domain image
            lab = ldir_src / f"{stem}.txt"  # Path to matching sharp-frame pseudo-label file
            text = lab.read_text() if lab.exists() else ""  # Read label text or empty string if no objects
            (root / "labels" / split / f"{stem}.txt").write_text(text)  # Write label file into YOLO dataset folder
            n_img += 1  # Increment image counter
            n_box += len([l for l in text.splitlines() if l.strip()])  # Count non-empty box lines
        print(f"{split}: {n_img} images, {n_box} reference boxes")  # Log split dataset summary
    return root  # Return assembled dataset root Path


def run(args):  # Build YOLO dataset config and fine-tune YOLOv8s
    import torch  # Import PyTorch lazily to check CUDA availability
    import yaml  # Import PyYAML to write Ultralytics data.yaml
    from ultralytics import YOLO  # Import Ultralytics YOLO trainer

    root = build_dataset(args.source)  # Create images/labels directory tree for chosen source domain
    model = YOLO(args.weights)  # Load starting YOLOv8s weights
    names = {int(k): v for k, v in model.names.items()}  # Extract integer-keyed class name dictionary
    cfg = {"path": root.resolve().as_posix(), "train": "images/train", "val": "images/val", "names": names}  # Build data.yaml dict
    yaml_path = root / "data.yaml"  # Destination path for YOLO dataset YAML
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=True))  # Write data.yaml to disk
    name = args.name or f"ft_{args.source}"  # Default run name to ft_<source>
    project = (config.runs_dir() / "yolo_ft").resolve()  # Parent project directory for YOLO training runs
    model.train(  # Launch Ultralytics fine-tuning
        data=str(yaml_path), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,  # Dataset, epochs, size, batch
        device=0 if torch.cuda.is_available() else "cpu", workers=args.workers, optimizer="AdamW",  # Hardware and optimizer
        lr0=args.lr0, cos_lr=True, warmup_epochs=1, freeze=args.freeze if args.freeze > 0 else None, patience=args.patience,  # LR schedule & freezing
        project=str(project), name=name, exist_ok=True, plots=False, seed=args.seed, verbose=False,  # Output path and seed
    )  # End model.train call
    best = project / name / "weights" / "best.pt"  # Path to best validation checkpoint produced by Ultralytics
    print(f"\nbest weights: {best}")  # Print best checkpoint path
    print("evaluate it on the test set with:")  # Print suggested evaluation command header
    print(f"  uv run python -m deblurdet evaluate --split test --methods blurred sharp --det-weights \"{best}\" --tag ft_{args.source} --no-lpips")  # Show eval CLI
