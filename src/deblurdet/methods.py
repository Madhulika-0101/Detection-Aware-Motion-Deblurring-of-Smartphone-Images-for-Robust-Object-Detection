"""Uniform 'method' abstraction: built-in baselines and trained checkpoints."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import config
from .classical import unsharp_mask, wiener_deblur

BUILTIN = ("sharp", "blurred", "unsharp", "wiener")


@dataclass
class Processor:
    name: str
    fn: Callable[[np.ndarray], np.ndarray]
    params_m: float = 0.0
    learned: bool = False
    cfg: dict | None = None


def load_checkpoint(path, device):
    import torch
    from .models import build_model
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ck["cfg"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


def run_dir(name: str) -> Path:
    p = Path(name)
    return p if p.exists() and p.is_dir() else config.runs_dir() / name


def available_runs() -> list[str]:
    rd = config.runs_dir()
    if not rd.exists():
        return []
    return sorted(p.name for p in rd.iterdir() if (p / "best.pt").exists() and not p.name.endswith("_pilot"))


def build_processor(name: str, device, tile=512, overlap=32, amp=True, ckpt="best.pt") -> Processor:
    if name in ("sharp", "blurred"):
        return Processor(name, lambda x: x)
    if name == "unsharp":
        return Processor(name, unsharp_mask)
    if name == "wiener":
        return Processor(name, wiener_deblur)
    from .models import count_params
    from .restore import restore_image
    from . import pretrained
    if name in pretrained.SPECS:
        model, n = pretrained.load_pretrained(name, device)
        fn = lambda img: restore_image(model, img, device, tile, overlap, amp)  # noqa: E731
        return Processor(name, fn, n, True, None)
    path = run_dir(name) / ckpt
    if not path.exists():
        raise SystemExit(f"checkpoint not found: {path}")
    model, ck = load_checkpoint(path, device)
    fn = lambda img: restore_image(model, img, device, tile, overlap, amp)  # noqa: E731
    return Processor(Path(name).name, fn, count_params(model) / 1e6, True, ck["cfg"])


def load_model_any(name: str, device, ckpt: str = "best.pt"):
    """Load a trained run (runs/<name>/best.pt) or an official pretrained NAFNet (gopro_w32 / gopro_w64 / reds_w64).
    Returns (model, params in millions)."""
    from . import pretrained
    from .models import count_params
    if name in pretrained.SPECS:
        return pretrained.load_pretrained(name, device)
    path = run_dir(name) / ckpt
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    model, _ = load_checkpoint(path, device)
    return model, count_params(model) / 1e6
