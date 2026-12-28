"""Start the local web app:  python -m annz_rebuilt.webapp

The server listens only on this computer (127.0.0.1). Your browser opens the
page as soon as the server is ready; close this window (or press Ctrl+C) to
stop the server.

Start-up is kept short on purpose: pandas (about a second to load) and
PyTorch (several seconds, more for the GPU build) are not needed to show the
page, so they are loaded in the background once the page is showing.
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


def _warm_up(page_shown: threading.Event) -> None:
    """Load pandas, then PyTorch (and check for a GPU), so the first upload
    and the first training start without a pause.

    It waits until the page has its first state (or a few seconds), so the
    page is not slowed down by the loading.
    """
    page_shown.wait(timeout=5)
    from ..neural_network import device_info
    from . import lazy_import

    lazy_import.load("pandas")
    device_info()


def _after_start(server, url: str, open_browser: bool, page_shown) -> None:
    """Wait until the server answers, then open the page and warm up."""
    while not server.started:
        if server.should_exit:
            return
        time.sleep(0.05)
    print(f"ANNzPlus Python is running at {url}")
    print("Close this window or press Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(url)
    _warm_up(page_shown)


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

    # pandas loads later, in the background (see lazy_import.py).
    from . import lazy_import

    lazy_import.defer("pandas")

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
        args=(server, url, not options.no_browser, app.state.page_shown),
        daemon=True,
    ).start()
    server.run()


if __name__ == "__main__":
    main()
