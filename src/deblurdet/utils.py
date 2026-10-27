"""Small shared helpers (I/O that survives Windows unicode paths, metrics, manifest)."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import cv2
import numpy as np

from . import config


def set_seed(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def read_rgb(path) -> np.ndarray:
    """Read an image as uint8 RGB (works with non-ASCII Windows paths)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot decode image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_rgb(path, rgb: np.ndarray, png_compression: int = 1, jpg_quality: int = 95) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, png_compression]
    else:
        params = [cv2.IMWRITE_JPEG_QUALITY, jpg_quality]
    ok, buf = cv2.imencode(ext, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), params)
    if not ok:
        raise IOError(f"cannot encode image: {path}")
    buf.tofile(str(path))


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float32) - b.astype(np.float32)
    mse = float(np.mean(np.square(diff), dtype=np.float64))
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def atomic_torch_save(obj, path) -> None:
    import torch
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- manifest
def manifest_path() -> Path:
    return config.data_dir() / "manifest.csv"


def load_items(split: str) -> list[dict]:
    """Return [{id, blur, sharp, blur_psnr, scene, ...}] with absolute paths."""
    import pandas as pd
    mp = manifest_path()
    if not mp.exists():
        raise SystemExit(f"{mp} not found. Run `prepare` first.")
    df = pd.read_csv(mp)
    df = df[df["split"] == split].sort_values("id")
    items = []
    for r in df.to_dict("records"):
        r["blur"] = str(config.data_dir() / r["blur"])
        r["sharp"] = str(config.data_dir() / r["sharp"])
        items.append(r)
    if not items:
        raise SystemExit(f"split '{split}' is empty in {mp}")
    return items


def pseudo_dir(split: str) -> Path:
    return config.data_dir() / "pseudo" / split


def load_pseudo_gt(split: str, ids) -> dict:
    """id -> ndarray [G,5] = (cls, x1, y1, x2, y2) normalised; from YOLO txt files."""
    out = {}
    ldir = pseudo_dir(split) / "labels"
    for i in ids:
        f = ldir / f"{int(i):06d}.txt"
        rows = []
        if f.exists():
            for line in f.read_text().strip().splitlines():
                p = line.split()
                if len(p) >= 5:
                    c, cx, cy, w, h = int(float(p[0])), *map(float, p[1:5])
                    rows.append([c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        out[int(i)] = np.array(rows, dtype=np.float32).reshape(-1, 5)
    return out


def eval_items(split: str) -> list[dict]:
    """Items of a split that have >=1 pseudo-label box (the detection evaluation set)."""
    idx_path = pseudo_dir(split) / "index.json"
    if not idx_path.exists():
        raise SystemExit(f"{idx_path} not found. Run `pseudo-labels --split {split}` first.")
    idx = load_json(idx_path)["counts"]
    return [it for it in load_items(split) if idx.get(str(int(it["id"])), 0) >= 1]
