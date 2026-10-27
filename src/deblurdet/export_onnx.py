"""Optional: export one 512x512 tile to ONNX and compare with PyTorch (needs `uv sync --extra onnx`)."""
from __future__ import annotations

import time
from pathlib import Path


def add_args(p):
    p.add_argument("--ckpt", required=True)
    p.add_argument("--output", default=None)
    p.add_argument("--size", type=int, default=512)


def run(args):
    import numpy as np
    import torch
    from .methods import load_checkpoint

    model, _ = load_checkpoint(args.ckpt, torch.device("cpu"))
    out = Path(args.output or Path(args.ckpt).with_suffix(".onnx"))
    x = torch.rand(1, 3, args.size, args.size)
    try:
        torch.onnx.export(model, x, str(out), input_names=["blurred"], output_names=["restored"],
                          opset_version=17, dynamo=False)
    except TypeError:  # newer/older torch without the `dynamo` flag
        torch.onnx.export(model, x, str(out), input_names=["blurred"], output_names=["restored"], opset_version=17)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(x).numpy()
    t = time.perf_counter()
    for _ in range(5):
        got = sess.run(None, {"blurred": x.numpy()})[0]
    ms = (time.perf_counter() - t) / 5 * 1000
    print(f"saved {out} | max |torch - onnx| = {np.abs(ref - got).max():.2e} | ORT CPU {ms:.0f} ms per {args.size}px tile")
