"""Project-wide paths. All outputs live under ROOT (default: current directory)."""
from pathlib import Path

ROOT = Path.cwd()


def set_root(p) -> None:
    global ROOT
    ROOT = Path(p).resolve()


def data_dir() -> Path:
    return ROOT / "data"


def runs_dir() -> Path:
    return ROOT / "runs"


def results_dir() -> Path:
    return ROOT / "results"
