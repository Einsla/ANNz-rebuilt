"""Local web interface for ANNzPlus Python (HTML page + FastAPI server)."""

from .server import create_app

__all__ = ["create_app"]
