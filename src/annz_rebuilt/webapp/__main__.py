"""Start the local web app:  python -m annz_rebuilt.webapp

The server listens only on this computer (127.0.0.1). Your browser opens the
page automatically; close this window (or press Ctrl+C) to stop the server.
"""

from __future__ import annotations

import argparse
import threading
import webbrowser
from pathlib import Path

DEFAULT_WORKSPACE = (
    Path.home() / "Documents" / "Galaxy Neural Network Analysis" / "workspace"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="ANNzPlus Python local web app")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--no-browser", action="store_true")
    options = parser.parse_args()

    import uvicorn

    from .server import create_app

    app = create_app(options.workspace)
    url = f"http://127.0.0.1:{options.port}/"
    print(f"ANNzPlus Python is running at {url}")
    print(f"Workspace folder: {options.workspace}")
    print("Close this window or press Ctrl+C to stop.")
    if not options.no_browser:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host="127.0.0.1", port=options.port, log_level="warning")


if __name__ == "__main__":
    main()
