"""Optional: export one 512x512 tile to ONNX and compare with PyTorch (needs `uv sync --extra onnx`)."""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import time  # Import time to measure ONNX Runtime CPU inference speed
from pathlib import Path  # Import Path to derive default .onnx output filename


def add_args(p):  # Register CLI flags for ONNX export and verification
    p.add_argument("--ckpt", required=True)  # Input PyTorch checkpoint path
    p.add_argument("--output", default=None)  # Optional output .onnx path
    p.add_argument("--size", type=int, default=512)  # Square tile size for export and verification


def run(args):  # Export checkpoint to ONNX and verify numerical parity and latency with ONNX Runtime
    import numpy as np  # Import NumPy lazily to compute max absolute error
    import torch  # Import PyTorch lazily
    from .methods import load_checkpoint  # Import checkpoint loader

    model, _ = load_checkpoint(args.ckpt, torch.device("cpu"))  # Load model onto CPU in eval mode
    out = Path(args.output or Path(args.ckpt).with_suffix(".onnx"))  # Default output path beside checkpoint
    x = torch.rand(1, 3, args.size, args.size)  # Create dummy [1,3,size,size] input tensor
    try:  # Export using legacy TorchScript ONNX exporter when supported
        torch.onnx.export(model, x, str(out), input_names=["blurred"], output_names=["restored"],  # Export ONNX graph
                          opset_version=17, dynamo=False)  # Specify opset 17 and disable dynamo exporter
    except TypeError:  # newer/older torch without the `dynamo` flag
        torch.onnx.export(model, x, str(out), input_names=["blurred"], output_names=["restored"], opset_version=17)  # Retry without dynamo arg
    import onnxruntime as ort  # Import ONNX Runtime lazily
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])  # Load exported ONNX model on CPU
    with torch.no_grad():  # Compute reference PyTorch output without gradients
        ref = model(x).numpy()  # Run PyTorch forward pass and convert to NumPy
    t = time.perf_counter()  # Start timer for 5 ORT runs
    for _ in range(5):  # Measure average latency over 5 inferences
        got = sess.run(None, {"blurred": x.numpy()})[0]  # Run ONNX Runtime inference
    ms = (time.perf_counter() - t) / 5 * 1000  # Compute average milliseconds per tile
    print(f"saved {out} | max |torch - onnx| = {np.abs(ref - got).max():.2e} | ORT CPU {ms:.0f} ms per {args.size}px tile")  # Report parity and speed
