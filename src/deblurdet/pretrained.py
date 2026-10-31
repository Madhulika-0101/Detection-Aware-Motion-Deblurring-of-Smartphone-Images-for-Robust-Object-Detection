"""Official pretrained NAFNet deblurring weights (Chen et al., ECCV 2022) loaded into our NAFNet class.

Download the checkpoints yourself (they are hosted by the NAFNet authors, MIT licence, github.com/megvii-research/NAFNet,
see the "Pretrained models" table in that README) and put them in  <project>/weights/ :

    NAFNet-GoPro-width32.pth     (17 M params)   deblurring, trained on GoPro
    NAFNet-GoPro-width64.pth     (68 M params)   deblurring, trained on GoPro
    NAFNet-REDS-width64.pth      (68 M params)   deblurring (with JPEG artefacts), trained on REDS

Check them with:   uv run python -m deblurdet pretrained-check
Use them in the demo automatically, or in the evaluation as method names  gopro_w32 / gopro_w64 / reds_w64.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from . import config

SPECS = {
    "gopro_w32": dict(label="NAFNet-GoPro-w32 (pretrained)", files=["NAFNet-GoPro-width32.pth"], width=32, middle=1, enc=[1, 1, 1, 28], dec=[1, 1, 1, 1]),
    "gopro_w64": dict(label="NAFNet-GoPro-w64 (pretrained)", files=["NAFNet-GoPro-width64.pth"], width=64, middle=1, enc=[1, 1, 1, 28], dec=[1, 1, 1, 1]),
    "reds_w64": dict(label="NAFNet-REDS-w64 (pretrained)", files=["NAFNet-REDS-width64.pth"], width=64, middle=1, enc=[1, 1, 1, 28], dec=[1, 1, 1, 1]),
}


def weights_dir() -> Path:
    return config.ROOT / "weights"


def find_weights(key: str):
    d = weights_dir()
    if not d.exists():
        return None
    names = {n.lower() for n in SPECS[key]["files"]}
    for p in d.rglob("*.pth"):
        if p.name.lower() in names:
            return p
    return None


def available() -> list[str]:
    return [k for k in SPECS if find_weights(k) is not None]


def load_pretrained(key: str, device, trust: bool = False):
    """Returns (model, params_in_millions). Raises a readable error when the file is missing or incompatible."""
    import torch
    from .models.nafnet import NAFNet

    spec = SPECS[key]
    path = find_weights(key)
    if path is None:
        raise FileNotFoundError(f"{spec['files'][0]} not found in {weights_dir()}")
    model = NAFNet(width=spec["width"], middle_blk_num=spec["middle"], enc_blk_nums=tuple(spec["enc"]), dec_blk_nums=tuple(spec["dec"]))
    trust = trust or os.environ.get("DEBLURDET_TRUST_WEIGHTS") == "1"
    try:
        ck = torch.load(path, map_location="cpu", weights_only=not trust)
    except Exception as e:  # pickled non-tensor objects
        raise RuntimeError(f"{path.name}: safe loading failed ({type(e).__name__}). If you trust the file, set the environment "
                           f"variable DEBLURDET_TRUST_WEIGHTS=1 (or run pretrained-check --trust).") from e
    sd = ck.get("params") or ck.get("params_ema") or ck.get("state_dict") or ck
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    res = model.load_state_dict(sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(f"{path.name} does not match the {key} architecture: {len(res.missing_keys)} missing keys "
                           f"(e.g. {res.missing_keys[:3]}), {len(res.unexpected_keys)} unexpected (e.g. {res.unexpected_keys[:3]}).")
    n = sum(p.numel() for p in model.parameters()) / 1e6
    return model.to(device).eval(), n


# ------------------------------------------------------------------ CLI: pretrained-check
def add_args(p):
    p.add_argument("--trust", action="store_true", help="allow pickled (non-tensor) content in the .pth files")


def run(args):
    import torch
    from .utils import get_device

    device = get_device()
    print(f"weights folder: {weights_dir()}")
    found = 0
    for key, spec in SPECS.items():
        path = find_weights(key)
        if path is None:
            print(f"[missing] {key:10s} {spec['files'][0]}")
            continue
        try:
            model, n = load_pretrained(key, device, trust=args.trust)
            x = torch.rand(1, 3, 256, 256, device=device)
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                model(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t = time.perf_counter()
                y = model(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
            ms = (time.perf_counter() - t) * 1000
            print(f"[ok]      {key:10s} {n:6.1f} M params, 256x256 forward {ms:.0f} ms, output finite: {bool(torch.isfinite(y).all())}")
            found += 1
            del model
        except Exception as e:
            print(f"[FAILED]  {key:10s} {e}")
    if found == 0:
        print("\nNo usable pretrained weights found. See the docstring of deblurdet/pretrained.py for download instructions.")
        return 1
    return 0
