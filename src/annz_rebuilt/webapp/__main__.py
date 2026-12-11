"""Start the local web app:  python -m annz_rebuilt.webapp

The server listens only on this computer (127.0.0.1). Your browser opens the
page as soon as the server is ready; close this window (or press Ctrl+C) to
stop the server.

Start-up is kept short on purpose: PyTorch (several seconds to load, more for
the GPU build) is not needed to show the page, so it is loaded in the
background once the server is answering.
"""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser
from pathlib import Path

DEFAULT_WORKSPACE = (
    Path.home() / "Documents" / "Galaxy Neural Network Analysis" / "workspace"
)


def _warm_up_pytorch() -> None:
    """Load PyTorch and check for a GPU, so Train starts without a pause."""
    from ..neural_network import device_info

    device_info()


def _after_start(server, url: str, open_browser: bool) -> None:
    """Wait until the server answers, then open the page and load PyTorch."""
    while not server.started:
        if server.should_exit:
            return
        time.sleep(0.05)
    print(f"ANNzPlus Python is running at {url}")
    print("Close this window or press Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(url)
    _warm_up_pytorch()


def main() -> None:
    parser = argparse.ArgumentParser(description="ANNzPlus Python local web app")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="do not open the page (Run_ANNzPlus.bat opens a loading screen instead)",
    )
    options = parser.parse_args()

    import uvicorn

    from .server import create_app

    app = create_app(options.workspace)
    url = f"http://127.0.0.1:{options.port}/"
    print(f"Workspace folder: {options.workspace}")
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=options.port, log_level="warning")
    )
    threading.Thread(
        target=_after_start,
        args=(server, url, not options.no_browser),
        daemon=True,
    ).start()
    server.run()


if __name__ == "__main__":
    main()
