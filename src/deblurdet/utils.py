"""Small shared helpers (I/O that survives Windows unicode paths, metrics, manifest)."""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import json  # Import json for reading and writing JSON files
import os  # Import os for atomic file replacement
import random  # Import random to seed Python's RNG
from pathlib import Path  # Import Path for cross-platform path operations

import cv2  # Import OpenCV for image decoding, encoding, and color conversion
import numpy as np  # Import NumPy for array math and I/O buffers

from . import config  # Import config to locate data directories


def set_seed(seed: int) -> None:  # Seed Python, NumPy, and PyTorch RNGs for reproducibility
    import torch  # Import PyTorch lazily
    random.seed(seed)  # Seed Python standard random module
    np.random.seed(seed)  # Seed NumPy random number generator
    torch.manual_seed(seed)  # Seed PyTorch CPU RNG
    if torch.cuda.is_available():  # Check if CUDA GPUs are available
        torch.cuda.manual_seed_all(seed)  # Seed all CUDA GPU RNGs


def get_device():  # Return the best available PyTorch compute device
    import torch  # Import PyTorch lazily
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")  # Prefer CUDA over CPU


def read_rgb(path) -> np.ndarray:  # Read an image file into an RGB uint8 NumPy array
    """Read an image as uint8 RGB (works with non-ASCII Windows paths)."""
    data = np.fromfile(str(path), dtype=np.uint8)  # Read raw file bytes safely with Unicode paths
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)  # Decode image bytes into BGR array
    if img is None:  # Check if decoding failed
        raise IOError(f"cannot decode image: {path}")  # Raise descriptive I/O error
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert BGR image to RGB and return


def write_rgb(path, rgb: np.ndarray, png_compression: int = 1, jpg_quality: int = 95) -> None:  # Save RGB array to disk
    path = Path(path)  # Convert path to Path object
    path.parent.mkdir(parents=True, exist_ok=True)  # Ensure parent directories exist
    ext = path.suffix.lower()  # Extract lowercase file extension
    if ext == ".png":  # Check if saving as PNG
        params = [cv2.IMWRITE_PNG_COMPRESSION, png_compression]  # Set PNG compression level
    else:  # Otherwise assume JPEG or similar lossy format
        params = [cv2.IMWRITE_JPEG_QUALITY, jpg_quality]  # Set JPEG quality level
    ok, buf = cv2.imencode(ext, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), params)  # Convert RGB to BGR and encode
    if not ok:  # Check if encoding succeeded
        raise IOError(f"cannot encode image: {path}")  # Raise error if encoding failed
    buf.tofile(str(path))  # Write encoded bytes safely to Unicode path


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:  # Compute PSNR in dB between two uint8 images
    diff = a.astype(np.float32) - b.astype(np.float32)  # Compute float32 pixel difference
    mse = float(np.mean(np.square(diff), dtype=np.float64))  # Compute mean squared error in float64
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))  # Return inf or 10*log10(255^2/MSE)


def atomic_torch_save(obj, path) -> None:  # Save a PyTorch checkpoint atomically via a temp file
    import torch  # Import PyTorch lazily
    path = Path(path)  # Normalize target path to Path object
    tmp = path.with_suffix(path.suffix + ".tmp")  # Create temporary sibling file path
    torch.save(obj, tmp)  # Write checkpoint to the temporary file
    os.replace(tmp, path)  # Atomically rename temp file over target path


def save_json(obj, path) -> None:  # Serialize an object to a formatted JSON file
    path = Path(path)  # Normalize target path to Path object
    path.parent.mkdir(parents=True, exist_ok=True)  # Create parent directories if missing
    with open(path, "w", encoding="utf-8") as f:  # Open file for UTF-8 writing
        json.dump(obj, f, indent=2)  # Write JSON with 2-space indentation


def load_json(path):  # Load and parse a UTF-8 JSON file
    with open(path, "r", encoding="utf-8") as f:  # Open file for UTF-8 reading
        return json.load(f)  # Parse JSON content and return


# ---------------------------------------------------------------- manifest
def manifest_path() -> Path:  # Return the path to the dataset manifest CSV
    return config.data_dir() / "manifest.csv"  # Join data directory with manifest.csv


def load_items(split: str) -> list[dict]:  # Load dataset items for a given split from manifest.csv
    """Return [{id, blur, sharp, blur_psnr, scene, ...}] with absolute paths."""
    import pandas as pd  # Import pandas lazily
    mp = manifest_path()  # Locate manifest.csv
    if not mp.exists():  # Ensure manifest exists before reading
        raise SystemExit(f"{mp} not found. Run `prepare` first.")  # Abort with helpful message
    df = pd.read_csv(mp)  # Read manifest CSV into a DataFrame
    df = df[df["split"] == split].sort_values("id")  # Filter rows by split and sort by id
    items = []  # Initialize list of item dictionaries
    for r in df.to_dict("records"):  # Iterate over manifest rows as dicts
        r["blur"] = str(config.data_dir() / r["blur"])  # Resolve blurred image relative path to full path
        r["sharp"] = str(config.data_dir() / r["sharp"])  # Resolve sharp image relative path to full path
        items.append(r)  # Append updated record to items list
    if not items:  # Verify the requested split is non-empty
        raise SystemExit(f"split '{split}' is empty in {mp}")  # Abort if no items exist for split
    return items  # Return list of dataset records


def pseudo_dir(split: str) -> Path:  # Return directory storing pseudo-labels for a split
    return config.data_dir() / "pseudo" / split  # Join data_dir/pseudo/<split>


def load_pseudo_gt(split: str, ids) -> dict:  # Load YOLO pseudo ground-truth boxes in xyxy format
    """id -> ndarray [G,5] = (cls, x1, y1, x2, y2) normalised; from YOLO txt files."""
    out = {}  # Initialize mapping from image id to ground-truth box array
    ldir = pseudo_dir(split) / "labels"  # Locate directory containing YOLO label .txt files
    for i in ids:  # Iterate over requested image ids
        f = ldir / f"{int(i):06d}.txt"  # Build 6-digit zero-padded label filename
        rows = []  # Initialize list of parsed boxes for this image
        if f.exists():  # Check if label file exists
            for line in f.read_text().strip().splitlines():  # Read non-empty lines from label file
                p = line.split()  # Split whitespace-delimited fields
                if len(p) >= 5:  # Ensure line has class and 4 box coordinates
                    c, cx, cy, w, h = int(float(p[0])), *map(float, p[1:5])  # Parse class id and normalized cx,cy,w,h
                    rows.append([c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])  # Convert cx,cy,w,h to x1,y1,x2,y2
        out[int(i)] = np.array(rows, dtype=np.float32).reshape(-1, 5)  # Store float32 [G,5] array under image id
    return out  # Return dictionary of ground-truth box arrays


def eval_items(split: str) -> list[dict]:  # Return split items that contain at least one pseudo-label box
    """Items of a split that have >=1 pseudo-label box (the detection evaluation set)."""
    idx_path = pseudo_dir(split) / "index.json"  # Locate pseudo-label index summary JSON
    if not idx_path.exists():  # Verify pseudo-labels have been generated
        raise SystemExit(f"{idx_path} not found. Run `pseudo-labels --split {split}` first.")  # Abort with instruction
    idx = load_json(idx_path)["counts"]  # Load per-image box counts dictionary
    return [it for it in load_items(split) if idx.get(str(int(it["id"])), 0) >= 1]  # Filter items with >= 1 box
