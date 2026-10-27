"""Environment sanity check - run this first."""
from __future__ import annotations


def add_args(p):
    p.add_argument("--skip-weights", action="store_true", help="do not download/load YOLO weights")


def run(args):
    import platform
    import torch
    print(f"python {platform.python_version()} | {platform.platform()}")
    print(f"torch {torch.__version__} | built for CUDA {torch.version.cuda} | cuDNN {torch.backends.cudnn.version()}")
    if not torch.cuda.is_available():
        print("[FAIL] torch.cuda.is_available() is False -> training would run on CPU.\n"
              "       Make sure `uv sync` installed the +cu130 build (see README troubleshooting).")
        return 1
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name} | {p.total_memory / 2 ** 30:.1f} GiB | compute capability {p.major}.{p.minor}")
    a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    print(f"FP16 matmul OK, result finite: {bool(torch.isfinite(a @ a).all())}")
    from .models import build_model, count_params, make_cfg
    for arch in ("nafnet", "unet"):
        m = build_model(make_cfg(arch)).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            y = m(torch.rand(1, 3, 250, 333, device="cuda"))
        print(f"{arch}: {count_params(m) / 1e6:.2f} M params, forward OK, out {tuple(y.shape)}")
    if not args.skip_weights:
        from ultralytics import YOLO
        for w in ("yolov8n.pt", "yolov8s.pt", "yolov8m.pt"):
            YOLO(w)
            print(f"{w}: OK")
        import lpips
        lpips.LPIPS(net="alex", verbose=False)
        print("LPIPS (alex): OK")
    print("\nAll good.")
    return 0
