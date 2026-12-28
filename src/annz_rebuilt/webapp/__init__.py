"""Local web interface for ANNzPlus Python (HTML page + FastAPI server).

``create_app`` loads the server module on first use, so starting the app
(``python -m annz_rebuilt.webapp``) can set up quick start-up first.
"""

__all__ = ["create_app"]


def __getattr__(name: str):
    if name == "create_app":
        from .server import create_app

        return create_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
