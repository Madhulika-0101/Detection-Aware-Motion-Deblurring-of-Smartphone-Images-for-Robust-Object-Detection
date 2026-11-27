"""Single entry point:  uv run python -m deblurdet <command> [options]"""
import argparse  # Import argparse to build subcommand argument parsers
import importlib  # Import importlib to lazily load subcommand modules
import sys  # Import sys to read command-line arguments

from . import config  # Import config module to set the project root

COMMANDS = {  # Map CLI command names to (module_path, help_description)
    "check": ("deblurdet.check", "Verify GPU, PyTorch, YOLO weights and LPIPS"),  # Environment check command
    "prepare": ("deblurdet.prepare", "Resize pairs, group scenes, make scene-disjoint splits"),  # Dataset preparation command
    "pseudo-labels": ("deblurdet.pseudo_labels", "YOLOv8m pseudo ground truth on sharp images"),  # Pseudo-label generation command
    "spotcheck": ("deblurdet.spotcheck", "Manual spot-check sheet for pseudo-label quality"),  # Pseudo-label QC sheet command
    "diagnose": ("deblurdet.diagnose", "Check why blurred-vs-sharp L1 cannot be reduced (noise/alignment/static areas)"),  # Data diagnostic command
    "finetune-det": ("deblurdet.finetune_det", "Control: fine-tune YOLOv8s directly on blurred images (no deblurring)"),  # Detector fine-tuning command
    "app": ("deblurdet.app_launcher", "Launch the Streamlit demo (live comparison dashboard)"),  # Streamlit app launcher command
    "pretrained-check": ("deblurdet.pretrained", "Check the downloaded official NAFNet weights in ./weights"),  # Pretrained weights check command
    "train": ("deblurdet.train", "Train one model (U-Net / NAFNet, any loss mix)"),  # Model training command
    "experiments": ("deblurdet.experiments", "Train the core / ablation model set"),  # Batch experiment runner command
    "evaluate": ("deblurdet.evaluate", "PSNR/SSIM/LPIPS + detection mAP/recall per method"),  # Evaluation pipeline command
    "report": ("deblurdet.report", "Aggregate results into tables (overall + per blur tercile)"),  # Summary report command
    "benchmark": ("deblurdet.benchmark", "Latency, VRAM, parameters, model size"),  # Performance benchmark command
    "figures": ("deblurdet.figures", "Qualitative grids, failure cases, curves, severity plot"),  # Figure plotting command
    "infer": ("deblurdet.infer", "Deblur your own photos (optionally with detections)"),  # Standalone inference command
    "demo": ("deblurdet.demo", "Local Gradio demo"),  # Gradio demo launcher command
    "export-onnx": ("deblurdet.export_onnx", "Optional ONNX export + check"),  # ONNX export command
}  # End COMMANDS registry


def _usage() -> str:  # Build the formatted CLI help text listing all commands
    lines = ["usage: python -m deblurdet [--root DIR] <command> [options]", "", "commands:"]  # Start help header lines
    for k, (_, h) in COMMANDS.items():  # Iterate over each registered command and description
        lines.append(f"  {k:<14} {h}")  # Append aligned command name and description
    lines.append("")  # Append blank separator line
    lines.append("Use `python -m deblurdet <command> --help` for options.")  # Append per-command help hint
    return "\n".join(lines)  # Join all help lines with newlines


def main(argv=None) -> int:  # Parse top-level arguments and dispatch to the selected command
    argv = list(sys.argv[1:] if argv is None else argv)  # Copy CLI args or default to sys.argv[1:]
    if "--root" in argv:  # Check if a custom root directory flag was passed
        i = argv.index("--root")  # Locate index of '--root'
        config.set_root(argv[i + 1])  # Update global ROOT to the provided directory
        del argv[i:i + 2]  # Remove '--root' and its value from argv
    if not argv or argv[0] in ("-h", "--help"):  # Show usage if no command or help flag is given
        print(_usage())  # Print formatted usage message
        return 0  # Exit with success code 0
    cmd = argv[0]  # Extract the subcommand name
    if cmd not in COMMANDS:  # Validate that the subcommand exists
        print(f"unknown command: {cmd}\n\n{_usage()}")  # Print error and usage text
        return 2  # Exit with CLI error code 2
    mod = importlib.import_module(COMMANDS[cmd][0])  # Dynamically import the subcommand module
    parser = argparse.ArgumentParser(  # Create argument parser for this subcommand
        prog=f"deblurdet {cmd}",  # Set program name displayed in help
        description=COMMANDS[cmd][1],  # Set command description from registry
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,  # Show default values in help text
    )  # End ArgumentParser initialization
    mod.add_args(parser)  # Register subcommand-specific CLI flags on parser
    args = parser.parse_args(argv[1:])  # Parse remaining arguments for the subcommand
    return mod.run(args) or 0  # Run subcommand and return its exit code (defaulting to 0)
