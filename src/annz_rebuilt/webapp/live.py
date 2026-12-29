"""Live figures shown on the Train step while a training job runs.

The library calls ``on_epoch`` once per epoch. This class turns those calls
into what the page draws: the loss curve so far, which network and epoch is
running, how much of the job is finished and an estimate of the time left.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Callable

POINT_COLUMNS = [
    "member",
    "epoch",
    "training_loss",
    "validation_loss",
    "learning_rate",
    "warmup",
]
# The speed is averaged over this many recent epochs.
SPEED_WINDOW = 50


class TrainingProgress:
    """Follow ``members`` networks of at most ``epochs`` epochs each.

    ``can_stop_early`` says whether early stopping is on. Without it, every
    epoch runs and the time left is known from the first few epochs. With it,
    nobody knows in advance when a network stops, so the time left is an upper
    limit until one network has finished; after that, the remaining networks
    are assumed to need as many epochs as the finished ones did on average.
    ``patience`` and ``min_improvement`` are its settings, shown with the count.
    """

    def __init__(
        self,
        members: int,
        epochs: int,
        *,
        can_stop_early: bool = False,
        patience: int | None = None,
        min_improvement: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lock = threading.Lock()
        self._clock = clock
        self._members = members
        self._epochs = epochs
        self._can_stop_early = can_stop_early
        self._patience = patience
        self._min_improvement = min_improvement
        # Epochs without improvement of the current network, once known.
        self._waited: int | None = None
        self._started = clock()
        self._times: deque[float] = deque(maxlen=SPEED_WINDOW + 1)
        self._member = 1
        self._done = 0  # epochs finished by the current network in this run
        self._finished: list[int] = []  # epochs used by each finished network
        self._points: list[list[Any]] = []
        # The automatic save of an unfinished run (autosave.py).
        self._saved: float | None = None
        self._save_error: str | None = None

    def export(self) -> dict:
        """What restore() needs to go on after a pause or a shutdown."""
        with self._lock:
            return {
                "elapsed": self._clock() - self._started,
                "member": self._member,
                "done": self._done,
                "finished": list(self._finished),
                "waited": self._waited,
                "points": list(self._points),
            }

    def restore(self, saved: dict) -> None:
        """Go on from an exported state. The time the app was closed does not
        count, and the speed is measured again: the computer may be busier."""
        with self._lock:
            self._started = self._clock() - saved["elapsed"]
            self._member = saved["member"]
            self._done = saved["done"]
            self._finished = list(saved["finished"])
            # Unknown until the next epoch in a run saved by an older version.
            self._waited = saved.get("waited")
            self._points = list(saved["points"])

    def mark_saved(self, error: str | None = None) -> None:
        """The run was just saved, or could not be (``error`` says why)."""
        with self._lock:
            self._save_error = error
            if error is None:
                self._saved = self._clock()

    def add_epoch(self, event: dict) -> None:
        """Record one finished epoch (the ``on_epoch`` event of the library)."""
        member = int(event.get("member", 1))
        with self._lock:
            if member != self._member:
                self._finished.append(self._done)
                self._member = member
                self._done = 0
            self._done += 1
            self._waited = event.get("epochs_without_improvement")
            self._times.append(self._clock())
            self._points.append(
                [
                    member,
                    event["epoch"],
                    event["training_loss"],
                    event["validation_loss"],
                    event.get("learning_rate"),
                    event.get("loss_type") == "mse_warmup",
                ]
            )

    @property
    def fraction(self) -> float:
        """Finished share of the job; a network that stops early counts fully."""
        with self._lock:
            return (self._member - 1 + self._done / self._epochs) / self._members

    def progress(self) -> dict:
        """How far the job is, for a run that is saved unfinished."""
        fraction = self.fraction
        with self._lock:
            return {
                "member": self._member,
                "members": self._members,
                "epoch": self._done,
                "epochs": self._epochs,
                "can_stop_early": self._can_stop_early,
                "fraction": fraction,
            }

    def _time_left(self, now: float) -> tuple[float | None, bool]:
        """(seconds left, True when that is only an upper limit)."""
        if len(self._times) < 2:
            return None, False
        per_epoch = (self._times[-1] - self._times[0]) / (len(self._times) - 1)
        typical = self._epochs
        is_limit = self._can_stop_early
        if self._can_stop_early and self._finished:
            typical = sum(self._finished) / len(self._finished)
            is_limit = False
        current = typical - self._done
        if current <= 0 and self._done < self._epochs:
            # Already longer than the earlier networks: only the limit is known.
            current = self._epochs - self._done
            is_limit = True
        epochs_left = current + (self._members - self._member) * typical
        # Count down between two epochs too, for epochs that take minutes.
        since_last = min(now - self._times[-1], per_epoch)
        return max(0.0, epochs_left * per_epoch - since_last), is_limit

    def snapshot(self, since: int = 0) -> dict:
        """Everything the page needs; only the points after the first ``since``."""
        with self._lock:
            now = self._clock()
            seconds_left, is_limit = self._time_left(now)
            return {
                "member": self._member,
                "members": self._members,
                "epoch": self._done,
                "epochs": self._epochs,
                "can_stop_early": self._can_stop_early,
                "patience": self._patience,
                "min_improvement": self._min_improvement,
                "epochs_without_improvement": self._waited,
                "elapsed": now - self._started,
                "seconds_left": seconds_left,
                "is_limit": is_limit,
                "saved_ago": None if self._saved is None else now - self._saved,
                "save_error": self._save_error,
                "columns": POINT_COLUMNS,
                "since": since,
                "points": self._points[since:],
            }
