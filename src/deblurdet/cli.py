"""Single entry point:  uv run python -m deblurdet <command> [options]"""
import argparse
import importlib
import sys

from . import config

COMMANDS = {
    "check": ("deblurdet.check", "Verify GPU, PyTorch, YOLO weights and LPIPS"),
    "prepare": ("deblurdet.prepare", "Resize pairs, group scenes, make scene-disjoint splits"),
    "pseudo-labels": ("deblurdet.pseudo_labels", "YOLOv8m pseudo ground truth on sharp images"),
    "spotcheck": ("deblurdet.spotcheck", "Manual spot-check sheet for pseudo-label quality"),
    "diagnose": ("deblurdet.diagnose", "Check why blurred-vs-sharp L1 cannot be reduced (noise/alignment/static areas)"),
    "finetune-det": ("deblurdet.finetune_det", "Control: fine-tune YOLOv8s directly on blurred images (no deblurring)"),
    "app": ("deblurdet.app_launcher", "Launch the Streamlit demo (live comparison dashboard)"),
    "pretrained-check": ("deblurdet.pretrained", "Check the downloaded official NAFNet weights in ./weights"),
    "train": ("deblurdet.train", "Train one model (U-Net / NAFNet, any loss mix)"),
    "experiments": ("deblurdet.experiments", "Train the core / ablation model set"),
    "evaluate": ("deblurdet.evaluate", "PSNR/SSIM/LPIPS + detection mAP/recall per method"),
    "report": ("deblurdet.report", "Aggregate results into tables (overall + per blur tercile)"),
    "benchmark": ("deblurdet.benchmark", "Latency, VRAM, parameters, model size"),
    "figures": ("deblurdet.figures", "Qualitative grids, failure cases, curves, severity plot"),
    "infer": ("deblurdet.infer", "Deblur your own photos (optionally with detections)"),
    "demo": ("deblurdet.demo", "Local Gradio demo"),
    "export-onnx": ("deblurdet.export_onnx", "Optional ONNX export + check"),
}


def _usage() -> str:
    lines = ["usage: python -m deblurdet [--root DIR] <command> [options]", "", "commands:"]
    for k, (_, h) in COMMANDS.items():
        lines.append(f"  {k:<14} {h}")
    lines.append("")
    lines.append("Use `python -m deblurdet <command> --help` for options.")
    return "\n".join(lines)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--root" in argv:
        i = argv.index("--root")
        config.set_root(argv[i + 1])
        del argv[i:i + 2]
    if not argv or argv[0] in ("-h", "--help"):
        print(_usage())
        return 0
    cmd = argv[0]
    if cmd not in COMMANDS:
        print(f"unknown command: {cmd}\n\n{_usage()}")
        return 2
    mod = importlib.import_module(COMMANDS[cmd][0])
    parser = argparse.ArgumentParser(
        prog=f"deblurdet {cmd}",
        description=COMMANDS[cmd][1],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mod.add_args(parser)
    args = parser.parse_args(argv[1:])
    return mod.run(args) or 0
