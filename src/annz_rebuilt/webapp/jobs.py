"""Run slow work (training, analysis, prediction) in the background.

A web request must answer quickly, but training can take minutes. So the
server starts the work on a separate thread and returns at once; the page
then asks ``GET /api/job`` every half second to show progress.

Only one job runs at a time, which keeps the shared workspace consistent.
"""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from typing import Any, Callable

from .live import TrainingProgress


class JobCancelled(Exception):
    """Raised inside a job's progress callback when the user presses Stop."""


class JobPaused(Exception):
    """Raised by a training job once its progress is saved after Pause."""


class JobRunner:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._job: dict[str, Any] | None = None
        self._cancel = threading.Event()
        self._pause = threading.Event()
        # Set by a training job: live figures for the Train step (live.py).
        self.live: TrainingProgress | None = None

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._job is not None and self._job["status"] == "running"

    def start(self, kind: str, work: Callable[["JobRunner"], Any]) -> dict:
        """Start ``work(runner)`` on a new thread; refuse if a job is running."""
        with self._lock:
            if self._job is not None and self._job["status"] == "running":
                raise RuntimeError("Another task is still running. Wait or stop it.")
            self._cancel.clear()
            self._pause.clear()
            self.live = None
            self._job = {
                "id": uuid.uuid4().hex,
                "kind": kind,
                "status": "running",
                "progress": 0.0,
                "message": "Starting...",
                "log": [],
                "result": None,
                "error": None,
                "started": time.time(),
            }
            job = dict(self._job)
        threading.Thread(target=self._run, args=(work,), daemon=True).start()
        return job

    def _run(self, work) -> None:
        try:
            result = work(self)
            self._finish("done", result=result)
        except JobCancelled:
            self._finish("cancelled", error="Stopped by the user.")
        except JobPaused:
            self._finish("paused")
        except Exception as exc:  # report any failure to the page
            traceback.print_exc()
            self._finish("failed", error=str(exc) or exc.__class__.__name__)

    def _finish(self, status: str, *, result=None, error=None) -> None:
        with self._lock:
            if self._job is not None:
                self._job.update(status=status, result=result, error=error)
                if status == "done":
                    self._job["progress"] = 1.0

    def report(self, message: str, progress: float | None = None) -> None:
        """Called by the job to update the page; also the place to stop it."""
        if self._cancel.is_set():
            raise JobCancelled()
        with self._lock:
            if self._job is None:
                return
            self._job["message"] = message
            self._job["log"] = (self._job["log"] + [message])[-200:]
            if progress is not None:
                self._job["progress"] = max(0.0, min(1.0, float(progress)))

    def cancel(self) -> None:
        self._cancel.set()

    def pause(self) -> None:
        """Ask a training job to save its progress and end (Pause button).

        The job does so after the epoch it is working on.
        """
        self._pause.set()

    @property
    def pausing(self) -> bool:
        return self._pause.is_set()

    def forget_pause(self) -> None:
        """The progress could not be saved, so the job goes on."""
        self._pause.clear()

    def snapshot(self) -> dict | None:
        with self._lock:
            if self._job is None:
                return None
            return {**self._job, "pausing": self.pausing}
