"""Uniform 'method' abstraction: built-in baselines and trained checkpoints."""
from __future__ import annotations  # Enable postponed evaluation of type annotations

from dataclasses import dataclass  # Import dataclass for Processor descriptor
from pathlib import Path  # Import Path for checkpoint directory resolution
from typing import Callable  # Import Callable type hint

import numpy as np  # Import NumPy for image array typing

from . import config  # Import config to locate runs directory
from .classical import unsharp_mask, wiener_deblur  # Import classical sharpening/deblurring functions

BUILTIN = ("sharp", "blurred", "unsharp", "wiener")  # Built-in non-learned reference/baseline method names


@dataclass  # Generate __init__ and repr for Processor container
class Processor:  # Uniform wrapper around any image restoration or pass-through method
    name: str  # Method identifier string
    fn: Callable[[np.ndarray], np.ndarray]  # Callable mapping uint8 RGB -> uint8 RGB
    params_m: float = 0.0  # Parameter count in millions (0 for non-learned)
    learned: bool = False  # Whether the method runs a neural network
    cfg: dict | None = None  # Model configuration dictionary if loaded from checkpoint


def load_checkpoint(path, device):  # Load a trained model checkpoint from disk onto device
    import torch  # Import PyTorch lazily
    from .models import build_model  # Import model constructor
    ck = torch.load(path, map_location="cpu", weights_only=True)  # Load checkpoint safely on CPU
    model = build_model(ck["cfg"])  # Reconstruct model architecture from saved config
    model.load_state_dict(ck["model"])  # Load trained model state dictionary
    return model.to(device).eval(), ck  # Move model to device in eval mode and return checkpoint dict


def run_dir(name: str) -> Path:  # Resolve a run name or direct path to its folder
    p = Path(name)  # Interpret name as a filesystem path
    return p if p.exists() and p.is_dir() else config.runs_dir() / name  # Use direct path if dir exists else runs_dir/name


def available_runs() -> list[str]:  # List all trained run names that have a best.pt checkpoint
    rd = config.runs_dir()  # Locate project runs directory
    if not rd.exists():  # Return empty list if no runs folder exists yet
        return []  # No runs available
    return sorted(p.name for p in rd.iterdir() if (p / "best.pt").exists() and not p.name.endswith("_pilot"))  # Exclude pilot runs


def build_processor(name: str, device, tile=512, overlap=32, amp=True, ckpt="best.pt") -> Processor:  # Create Processor for any method
    if name in ("sharp", "blurred"):  # Identity pass-through for sharp/blurred references
        return Processor(name, lambda x: x)  # Return no-op processor
    if name == "unsharp":  # Classical unsharp masking baseline
        return Processor(name, unsharp_mask)  # Wrap unsharp_mask function
    if name == "wiener":  # Classical Wiener deconvolution baseline
        return Processor(name, wiener_deblur)  # Wrap wiener_deblur function
    from .models import count_params  # Import parameter counter
    from .restore import restore_image  # Import tiled neural network inference helper
    from . import pretrained  # Import pretrained NAFNet registry
    if name in pretrained.SPECS:  # Load official pretrained NAFNet if name matches registry
        model, n = pretrained.load_pretrained(name, device)  # Load pretrained weights onto device
        fn = lambda img: restore_image(model, img, device, tile, overlap, amp)  # noqa: E731 - bind restoration function
        return Processor(name, fn, n, True, None)  # Return learned Processor for pretrained model
    path = run_dir(name) / ckpt  # Resolve checkpoint file path inside run directory
    if not path.exists():  # Fail clearly if checkpoint file does not exist
        raise SystemExit(f"checkpoint not found: {path}")  # Exit with error message
    model, ck = load_checkpoint(path, device)  # Load trained model and checkpoint metadata
    fn = lambda img: restore_image(model, img, device, tile, overlap, amp)  # noqa: E731 - bind restoration function
    return Processor(Path(name).name, fn, count_params(model) / 1e6, True, ck["cfg"])  # Return learned Processor


def load_model_any(name: str, device, ckpt: str = "best.pt"):  # Load either a trained run or pretrained NAFNet model
    """Load a trained run (runs/<name>/best.pt) or an official pretrained NAFNet (gopro_w32 / gopro_w64 / reds_w64).
    Returns (model, params in millions)."""
    from . import pretrained  # Import pretrained weights helper
    from .models import count_params  # Import parameter counter
    if name in pretrained.SPECS:  # Check if name refers to a pretrained NAFNet model
        return pretrained.load_pretrained(name, device)  # Load official pretrained weights
    path = run_dir(name) / ckpt  # Build path to trained checkpoint
    if not path.exists():  # Raise FileNotFoundError if checkpoint is missing
        raise FileNotFoundError(f"checkpoint not found: {path}")  # Report missing checkpoint path
    model, _ = load_checkpoint(path, device)  # Load trained model onto device
    return model, count_params(model) / 1e6  # Return model and parameter count in millions
