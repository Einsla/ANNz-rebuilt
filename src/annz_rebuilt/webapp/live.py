"""Live figures shown while networks are trained (Train, Compare candidates).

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
    With ``after_min_lr`` there is no count until the minimum learning rate.

    With ``together`` all networks are trained at the same time: every epoch
    brings one event for each network still in training. The job then lasts as
    long as its longest network, and ``networks`` in the snapshot has the
    figures of each one.
    """

    def __init__(
        self,
        members: int,
        epochs: int,
        *,
        can_stop_early: bool = False,
        patience: int | None = None,
        min_improvement: float = 0.0,
        after_min_lr: bool = False,
        together: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lock = threading.Lock()
        self._clock = clock
        self._members = members
        self._epochs = epochs
        self._can_stop_early = can_stop_early
        self._patience = patience
        self._min_improvement = min_improvement
        self._after_min_lr = after_min_lr
        self._together = together
        self._networks: list[dict[str, Any]] = [
            {
                "member": number,
                "epoch": 0,
                "running": True,
                "lowest": None,
                "lowest_epoch": None,
                "first_rate": None,
                "learning_rate": None,
                "waited": None,
            }
            for number in range(1, members + 1)
        ]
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
                "networks": [dict(network) for network in self._networks],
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
            if "networks" in saved:
                self._networks = [dict(network) for network in saved["networks"]]
                return
            # Runs of older versions trained in turn and do not have them, but
            # their loss points say the same.
            for point in self._points:
                event = dict(zip(POINT_COLUMNS, point))
                if event["warmup"]:
                    event["loss_type"] = "mse_warmup"
                self._note_network(event["member"], event)
            for network in self._networks[: self._member - 1]:
                network["running"] = False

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
            self._note_network(member, event)
            if self._together:
                if event["epoch"] > self._done:  # the first network of an epoch
                    self._done = event["epoch"]
                    self._times.append(self._clock())
            else:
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

    def _note_network(self, member: int, event: dict) -> None:
        network = self._networks[member - 1]
        rate, loss = event.get("learning_rate"), event["validation_loss"]
        network["epoch"] = event["epoch"]
        network["running"] = not event.get("last", False)
        network["learning_rate"] = rate
        if network["first_rate"] is None:
            network["first_rate"] = rate
        network["waited"] = event.get("epochs_without_improvement")
        # Warm-start epochs use another loss (MSE) and are never the best.
        if loss is None or event.get("loss_type") == "mse_warmup":
            return
        if network["lowest"] is None or loss < network["lowest"]:
            network["lowest"], network["lowest_epoch"] = loss, event["epoch"]

    def _status(self, network: dict) -> str:
        if not network["running"]:
            return "stopped_early" if network["epoch"] < self._epochs else "finished"
        if not self._together and network["member"] > self._member:
            return "waiting"
        return "training"

    def _finished_count(self) -> int:
        if self._together:
            return sum(not network["running"] for network in self._networks)
        return self._member - 1

    @property
    def fraction(self) -> float:
        """Finished share of the job; a network that stops early counts fully."""
        with self._lock:
            if self._together:
                over = self._finished_count() == self._members
                return 1.0 if over else self._done / self._epochs
            return (self._member - 1 + self._done / self._epochs) / self._members

    def progress(self) -> dict:
        """How far the job is, for a run that is saved unfinished."""
        fraction = self.fraction
        with self._lock:
            return {
                "together": self._together,
                "finished": self._finished_count(),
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
        if self._together:
            running = self._finished_count() < self._members
            epochs_left = self._epochs - self._done if running else 0
            since_last = min(now - self._times[-1], per_epoch)
            left = max(0.0, epochs_left * per_epoch - since_last)
            return left, running and self._can_stop_early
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
                "together": self._together,
                "networks": [
                    {**network, "status": self._status(network)}
                    for network in self._networks
                ],
                "finished": self._finished_count(),
                "member": self._member,
                "members": self._members,
                "epoch": self._done,
                "epochs": self._epochs,
                "can_stop_early": self._can_stop_early,
                "patience": self._patience,
                "min_improvement": self._min_improvement,
                "after_min_lr": self._after_min_lr,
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


class CandidateProgress(TrainingProgress):
    """Follow a comparison of candidate networks.

    ``names`` describes every candidate, in order. They train in ``groups``
    (lists of numbers counted from 1), one group after another and the networks
    of a group at the same time. ``saved`` has the results that are reused from
    an earlier comparison: these candidates have a score but no loss curve.
    """

    def __init__(
        self,
        names: list[str],
        epochs: int,
        *,
        groups: list[list[int]],
        saved: dict[int, dict],
        **settings,
    ) -> None:
        super().__init__(len(names), epochs, together=True, **settings)
        self._groups = groups
        self._group = 0  # the position of the group in training
        self._saved_results = set(saved)
        for network, name in zip(self._networks, names):
            network["name"] = name
            result = saved.get(network["member"])
            if result:
                network.update(
                    epoch=result["epochs_run"],
                    running=False,
                    lowest=result["validation_loss"],
                    lowest_epoch=result["best_epoch"],
                )

    def add_epoch(self, event: dict) -> None:
        """Record one finished epoch (the event of run_candidate_search)."""
        number = event["candidate"]
        with self._lock:
            while number not in self._groups[self._group]:
                self._group += 1
                self._done = 0
                self._times.clear()  # another group has another speed
        super().add_epoch({**event, "member": number})

    def _status(self, network: dict) -> str:
        if network["member"] in self._saved_results:
            return "saved"
        later = self._groups[self._group + 1 :]
        if any(network["member"] in group for group in later):
            return "waiting"
        return super()._status(network)

    @property
    def fraction(self) -> float:
        """Finished share of the comparison, by number of networks."""
        with self._lock:
            if self._finished_count() == self._members:
                return 1.0
            group = self._groups[self._group]
            done = sum(not self._networks[n - 1]["running"] for n in group)
            others = self._finished_count() - done
            share = max(done / len(group), self._done / self._epochs)
            return (others + len(group) * share) / self._members

    def _time_left(self, now: float) -> tuple[float | None, bool]:
        """As if every later group were as fast as the current one."""
        if len(self._times) < 2:
            return None, False
        per_epoch = (self._times[-1] - self._times[0]) / (len(self._times) - 1)
        group = self._groups[self._group]
        running = any(self._networks[n - 1]["running"] for n in group)
        later = len(self._groups) - self._group - 1
        epochs_left = later * self._epochs + (
            self._epochs - self._done if running else 0
        )
        since_last = min(now - self._times[-1], per_epoch)
        left = max(0.0, epochs_left * per_epoch - since_last)
        return left, epochs_left > 0 and self._can_stop_early
