"""Launch the Streamlit demo:  uv run python -m deblurdet app"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from . import config


def add_args(p):
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser tab automatically")


def run(args):
    script = Path(__file__).with_name("streamlit_app.py")
    env = dict(os.environ, DEBLURDET_ROOT=str(config.ROOT))
    cmd = [sys.executable, "-m", "streamlit", "run", str(script), "--server.port", str(args.port),
           "--browser.gatherUsageStats", "false", "--server.fileWatcherType", "none"]
    if args.no_browser:
        cmd += ["--server.headless", "true"]
    print("starting:", " ".join(cmd))
    return subprocess.call(cmd, env=env, cwd=str(config.ROOT))
