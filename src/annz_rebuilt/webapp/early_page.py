"""Show the loading screen while the app is still starting.

Loading the app's libraries takes a few seconds. So that the browser has
something to show at once, ``python -m annz_rebuilt.webapp`` first starts
this tiny server (standard library only, ready in a fraction of a second)
on the app's own address. It serves only the loading screen's files and
answers GET /api/ready with "not yet" (503). When the real app is ready,
this server is closed and the app takes over the same address; the loading
screen notices that /api/ready now answers and switches to the app.

The loading screen used to be opened straight from the disk (file://).
Some browsers block a page on the disk from asking a local address whether
the app is ready, so it never switched over. Serving it from the app's own
address avoids that.
"""

from __future__ import annotations

import http.server
import os
import threading
from pathlib import Path

STATIC_FOLDER = Path(__file__).with_name("static")

# The only files this server hands out, with their content types.
FILES = {
    "/loading.html": "text/html; charset=utf-8",
    "/loading.css": "text/css; charset=utf-8",
    "/galaxy-sky.js": "text/javascript; charset=utf-8",
    "/loading-tips.js": "text/javascript; charset=utf-8",
}


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 (name required by http.server)
        path = self.path.split("?", 1)[0].split("#", 1)[0]
        if path == "/":
            path = "/loading.html"
        if path in FILES:
            body = (STATIC_FOLDER / path.lstrip("/")).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", FILES[path])
        else:
            # /api/ready and everything else: the app is not ready yet.
            body = b"The app is still starting."
            self.send_response(503)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):  # keep the black window quiet
        pass


class _Server(http.server.ThreadingHTTPServer):
    # "Reuse address" lets the app bind the same port right after this server
    # closes. On Windows it would also let this server share a port that a
    # running app already uses, so it is left off there; Windows does not
    # need it to bind again straight away. Either way start() can tell that
    # the app is already running.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True


class EarlyPage:
    """The loading-screen server. ``start()`` returns False if the address
    is already in use (for example the app is already running)."""

    def __init__(self, port: int):
        self.port = port
        self._server: http.server.ThreadingHTTPServer | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/loading.html"

    def start(self) -> bool:
        try:
            self._server = _Server(("127.0.0.1", self.port), _Handler)
        except OSError:
            return False
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return True

    def stop(self) -> None:
        """Free the address for the real app."""
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
