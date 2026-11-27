"""Official pretrained NAFNet deblurring weights (Chen et al., ECCV 2022) loaded into our NAFNet class.

Download the checkpoints yourself (they are hosted by the NAFNet authors, MIT licence, github.com/megvii-research/NAFNet,
see the "Pretrained models" table in that README) and put them in  <project>/weights/ :

    NAFNet-GoPro-width32.pth     (17 M params)   deblurring, trained on GoPro
    NAFNet-GoPro-width64.pth     (68 M params)   deblurring, trained on GoPro
    NAFNet-REDS-width64.pth      (68 M params)   deblurring (with JPEG artefacts), trained on REDS

Check them with:   uv run python -m deblurdet pretrained-check
Use them in the demo automatically, or in the evaluation as method names  gopro_w32 / gopro_w64 / reds_w64.
"""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import os  # Import os to inspect trust environment variable
import time  # Import time to measure forward-pass latency
from pathlib import Path  # Import Path for filesystem path operations

from . import config  # Import config to locate weights directory under ROOT

SPECS = {  # Registry of official pretrained NAFNet checkpoints and their architectural hyperparameters
    "gopro_w32": dict(label="NAFNet-GoPro-w32 (pretrained)", files=["NAFNet-GoPro-width32.pth"], width=32, middle=1, enc=[1, 1, 1, 28], dec=[1, 1, 1, 1]),  # GoPro width-32 spec
    "gopro_w64": dict(label="NAFNet-GoPro-w64 (pretrained)", files=["NAFNet-GoPro-width64.pth"], width=64, middle=1, enc=[1, 1, 1, 28], dec=[1, 1, 1, 1]),  # GoPro width-64 spec
    "reds_w64": dict(label="NAFNet-REDS-w64 (pretrained)", files=["NAFNet-REDS-width64.pth"], width=64, middle=1, enc=[1, 1, 1, 28], dec=[1, 1, 1, 1]),  # REDS width-64 spec
}  # End SPECS registry


def weights_dir() -> Path:  # Return the directory where pretrained .pth weights are stored
    return config.ROOT / "weights"  # Join project ROOT with 'weights'


def find_weights(key: str):  # Search weights_dir recursively for the checkpoint matching key
    d = weights_dir()  # Get weights folder path
    if not d.exists():  # Return None if weights directory does not exist
        return None  # Weights folder absent
    names = {n.lower() for n in SPECS[key]["files"]}  # Lowercase expected filenames for case-insensitive match
    for p in d.rglob("*.pth"):  # Recursively scan all .pth files under weights_dir
        if p.name.lower() in names:  # Check if filename matches expected checkpoint
            return p  # Return matched Path
    return None  # No matching file found


def available() -> list[str]:  # Return list of pretrained model keys present on disk
    return [k for k in SPECS if find_weights(k) is not None]  # Filter SPECS keys that have weights available


def load_pretrained(key: str, device, trust: bool = False):  # Instantiate NAFNet and load official pretrained weights
    """Returns (model, params_in_millions). Raises a readable error when the file is missing or incompatible."""
    import torch  # Import PyTorch lazily
    from .models.nafnet import NAFNet  # Import NAFNet architecture

    spec = SPECS[key]  # Look up architectural hyperparameters for key
    path = find_weights(key)  # Find checkpoint file on disk
    if path is None:  # Raise error if checkpoint file is missing
        raise FileNotFoundError(f"{spec['files'][0]} not found in {weights_dir()}")  # Report missing file
    model = NAFNet(width=spec["width"], middle_blk_num=spec["middle"], enc_blk_nums=tuple(spec["enc"]), dec_blk_nums=tuple(spec["dec"]))  # Build matching NAFNet
    trust = trust or os.environ.get("DEBLURDET_TRUST_WEIGHTS") == "1"  # Allow unsafe pickle only if explicitly trusted
    try:  # Attempt to load checkpoint file
        ck = torch.load(path, map_location="cpu", weights_only=not trust)  # Load checkpoint onto CPU
    except Exception as e:  # pickled non-tensor objects
        raise RuntimeError(f"{path.name}: safe loading failed ({type(e).__name__}). If you trust the file, set the environment "  # Explain safe-load failure
                           f"variable DEBLURDET_TRUST_WEIGHTS=1 (or run pretrained-check --trust).") from e  # Suggest trust opt-in
    sd = ck.get("params") or ck.get("params_ema") or ck.get("state_dict") or ck  # Extract state_dict from common checkpoint wrappers
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}  # Strip DataParallel 'module.' prefix if present
    res = model.load_state_dict(sd, strict=False)  # Load parameters and inspect missing/unexpected keys
    if res.missing_keys or res.unexpected_keys:  # Verify exact architecture compatibility
        raise RuntimeError(f"{path.name} does not match the {key} architecture: {len(res.missing_keys)} missing keys "  # Report key mismatch count
                           f"(e.g. {res.missing_keys[:3]}), {len(res.unexpected_keys)} unexpected (e.g. {res.unexpected_keys[:3]}).")  # Show sample mismatched keys
    n = sum(p.numel() for p in model.parameters()) / 1e6  # Compute parameter count in millions
    return model.to(device).eval(), n  # Move model to device in eval mode and return parameter count


# ------------------------------------------------------------------ CLI: pretrained-check
def add_args(p):  # Register CLI flags for the pretrained-check subcommand
    p.add_argument("--trust", action="store_true", help="allow pickled (non-tensor) content in the .pth files")  # Trust flag for pickle weights


def run(args):  # Verify all available pretrained NAFNet weights with a dummy forward pass
    import torch  # Import PyTorch lazily
    from .utils import get_device  # Import device selector

    device = get_device()  # Select CUDA if available else CPU
    print(f"weights folder: {weights_dir()}")  # Display weights directory being checked
    found = 0  # Count how many pretrained checkpoints load and run successfully
    for key, spec in SPECS.items():  # Check each official pretrained spec
        path = find_weights(key)  # Locate .pth file on disk
        if path is None:  # Print missing status when file is absent
            print(f"[missing] {key:10s} {spec['files'][0]}")  # Log missing checkpoint
            continue  # Skip to next spec
        try:  # Attempt loading and running a timed 256x256 forward pass
            model, n = load_pretrained(key, device, trust=args.trust)  # Load model onto target device
            x = torch.rand(1, 3, 256, 256, device=device)  # Allocate dummy 256x256 RGB tensor
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):  # Run under no_grad + AMP
                model(x)  # Warmup forward pass
                if device.type == "cuda":  # Synchronize GPU before timing
                    torch.cuda.synchronize()  # Wait for warmup kernel completion
                t = time.perf_counter()  # Start forward-pass timer
                y = model(x)  # Run timed forward pass
                if device.type == "cuda":  # Synchronize GPU before stopping timer
                    torch.cuda.synchronize()  # Wait for timed kernel completion
            ms = (time.perf_counter() - t) * 1000  # Compute latency in milliseconds
            print(f"[ok]      {key:10s} {n:6.1f} M params, 256x256 forward {ms:.0f} ms, output finite: {bool(torch.isfinite(y).all())}")  # Report check status
            found += 1  # Increment successful checkpoint count
            del model  # Free model memory before checking next checkpoint
        except Exception as e:  # Catch and report loading or runtime failures
            print(f"[FAILED]  {key:10s} {e}")  # Print failure reason
    if found == 0:  # Return non-zero status if no usable checkpoints were found
        print("\nNo usable pretrained weights found. See the docstring of deblurdet/pretrained.py for download instructions.")  # Print guidance
        return 1  # Exit with failure code 1
    return 0  # Exit with success code 0
