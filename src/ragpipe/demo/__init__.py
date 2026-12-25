"""The local demo page. Importing this package does not import streamlit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

APP = Path(__file__).with_name("app.py")
# Given as flags, which win over any streamlit config file or STREAMLIT_* variable.
FLAGS = (
    "--server.address=127.0.0.1",
    "--browser.serverAddress=127.0.0.1",
    "--browser.gatherUsageStats=false",
    "--server.headless=true",  # also means no question about an email address
    "--server.fileWatcherType=none",  # watching would walk through torch, with tracebacks
    "--client.showErrorDetails=none",  # an unexpected error never shows its text
    "--client.toolbarMode=minimal",  # no Deploy button
    "--global.developmentMode=false",
)


def streamlit_command(options: dict, port: int | None = None) -> list[str]:
    """The argument list that serves the page. ``-P`` keeps the working directory off
    ``sys.path``, as it is for the ``ragpipe`` command."""
    flags = [*FLAGS, *([f"--server.port={port}"] if port is not None else [])]
    return [sys.executable, "-P", "-m", "streamlit", "run", str(APP), *flags, "--",
            json.dumps(options)]
