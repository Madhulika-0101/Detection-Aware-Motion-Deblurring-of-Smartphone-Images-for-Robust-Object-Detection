"""Environment sanity check - run this first."""
from __future__ import annotations  # Enable postponed evaluation of type annotations


def add_args(p):  # Register CLI flags for environment verification
    p.add_argument("--skip-weights", action="store_true", help="do not download/load YOLO weights")  # Skip YOLO/LPIPS checks


def run(args):  # Verify Python, CUDA, FP16 compute, restoration architectures, YOLO weights, and LPIPS
    import platform  # Import platform for OS and Python version info
    import torch  # Import PyTorch to verify CUDA and run tensor checks
    print(f"python {platform.python_version()} | {platform.platform()}")  # Print Python and OS versions
    print(f"torch {torch.__version__} | built for CUDA {torch.version.cuda} | cuDNN {torch.backends.cudnn.version()}")  # Print PyTorch/CUDA info
    if not torch.cuda.is_available():  # Fail early if CUDA GPU is unavailable
        print("[FAIL] torch.cuda.is_available() is False -> training would run on CPU.\n"  # Explain CUDA failure
              "       Make sure `uv sync` installed the +cu130 build (see README troubleshooting).")  # Suggest fix
        return 1  # Return non-zero failure exit code
    p = torch.cuda.get_device_properties(0)  # Query primary GPU device properties
    print(f"GPU: {p.name} | {p.total_memory / 2 ** 30:.1f} GiB | compute capability {p.major}.{p.minor}")  # Print GPU specs
    a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)  # Allocate random FP16 matrix on GPU
    torch.cuda.synchronize()  # Wait for GPU allocation/fill
    print(f"FP16 matmul OK, result finite: {bool(torch.isfinite(a @ a).all())}")  # Verify FP16 matrix multiplication works
    from .models import build_model, count_params, make_cfg  # Import restoration model builders
    for arch in ("nafnet", "unet"):  # Smoke-test both NAFNet and U-Net forward passes with non-divisible dims
        m = build_model(make_cfg(arch)).cuda()  # Instantiate model on CUDA
        with torch.autocast("cuda", dtype=torch.float16):  # Test FP16 autocast forward pass
            y = m(torch.rand(1, 3, 250, 333, device="cuda"))  # Forward dummy odd-sized tensor
        print(f"{arch}: {count_params(m) / 1e6:.2f} M params, forward OK, out {tuple(y.shape)}")  # Report param count and output shape
    if not args.skip_weights:  # Verify YOLO and LPIPS pretrained weights unless skipped
        from ultralytics import YOLO  # Import Ultralytics YOLO lazily
        for w in ("yolov8n.pt", "yolov8s.pt", "yolov8m.pt"):  # Load all three YOLO models used in the project
            YOLO(w)  # Download/verify weights file
            print(f"{w}: OK")  # Confirm weight loading succeeded
        import lpips  # Import LPIPS perceptual metric package
        lpips.LPIPS(net="alex", verbose=False)  # Download/verify AlexNet LPIPS weights
        print("LPIPS (alex): OK")  # Confirm LPIPS initialization succeeded
    print("\nAll good.")  # Print final success banner
    return 0  # Exit with status code 0
