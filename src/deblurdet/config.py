"""Project-wide paths. All outputs live under ROOT (default: current directory)."""
from pathlib import Path  # Import Path for filesystem path manipulation

ROOT = Path.cwd()  # Initialize project root to the current working directory


def set_root(p) -> None:  # Define helper to override the project root path
    global ROOT  # Declare ROOT as global so it can be reassigned
    ROOT = Path(p).resolve()  # Resolve and store the absolute root directory path


def data_dir() -> Path:  # Define helper returning the data directory path
    return ROOT / "data"  # Join ROOT with the 'data' subfolder


def runs_dir() -> Path:  # Define helper returning the training runs directory path
    return ROOT / "runs"  # Join ROOT with the 'runs' subfolder


def results_dir() -> Path:  # Define helper returning the evaluation results directory path
    return ROOT / "results"  # Join ROOT with the 'results' subfolder
