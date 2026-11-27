"""Launch the Streamlit demo:  uv run python -m deblurdet app"""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import os  # Import os to copy and extend process environment variables
import subprocess  # Import subprocess to launch Streamlit as a child process
import sys  # Import sys to run Streamlit using the active Python executable
from pathlib import Path  # Import Path to locate sibling streamlit_app.py

from . import config  # Import config to pass project ROOT to the Streamlit process


def add_args(p):  # Register CLI flags for launching the Streamlit app
    p.add_argument("--port", type=int, default=8501)  # HTTP port for Streamlit server
    p.add_argument("--no-browser", action="store_true", help="do not open a browser tab automatically")  # Headless flag


def run(args):  # Build Streamlit CLI command and start the web app
    script = Path(__file__).with_name("streamlit_app.py")  # Locate streamlit_app.py next to this module
    env = dict(os.environ, DEBLURDET_ROOT=str(config.ROOT))  # Pass configured project root via environment variable
    cmd = [sys.executable, "-m", "streamlit", "run", str(script), "--server.port", str(args.port),  # Build streamlit command
           "--browser.gatherUsageStats", "false", "--server.fileWatcherType", "none"]  # Disable telemetry and file watcher
    if args.no_browser:  # Enable headless mode when --no-browser is set
        cmd += ["--server.headless", "true"]  # Prevent Streamlit from opening a browser tab
    print("starting:", " ".join(cmd))  # Echo full launch command to console
    return subprocess.call(cmd, env=env, cwd=str(config.ROOT))  # Run Streamlit synchronously inside config.ROOT
