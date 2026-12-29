"""The unfinished training run, saved in the workspace while it runs.

The user never saves anything: the app writes one file, ``training_run.zip``,
about once a minute, whenever a network finishes and when Pause is pressed. If
the computer shuts down, the next start of the app finds the file and offers
to resume. The file is removed when the run finishes or is discarded.

What is inside::

    run.json            settings of the run, what it was trained on (identity),
                        how far it is, and the figures about each network
    live.json           the points of the live loss curve
    finished/000.pt     the networks already trained
    current/latest.pt   the network being trained, after its last epoch
    current/best.pt     the same network at its best epoch so far
    together/000/...    the same two files for each network, when several are
                        trained at the same time (there is no current/ then)

This module does not need pandas or PyTorch, so the start screen can show an
unfinished run right away.
"""

from __future__ import annotations

import json
import os
import threading
import time
import zipfile
import zlib
from pathlib import Path
from typing import Any

AUTOSAVE_FILE = "training_run.zip"
# Version 2 (networks trained at the same time) is written only for such runs.
AUTOSAVE_FORMAT_VERSION = 2
# Seconds between two saves during a run. A save that turns out to be slow is
# made less often, so saving never takes more than about 5% of the time.
SAVE_EVERY = 60.0
# Another program (a virus scanner, OneDrive) can hold the file for a moment.
FILE_ATTEMPTS = 6


class TrainingAutosave:
    """Reads and writes the one saved run of a workspace folder."""

    def __init__(self, folder: str | Path) -> None:
        self.path = Path(folder) / AUTOSAVE_FILE
        self._temporary = self.path.with_name(AUTOSAVE_FILE + ".tmp")
        # Windows cannot replace a file while another thread reads it.
        self._lock = threading.Lock()
        self._next_save = 0.0

    def start(self) -> None:
        """A run begins: save its first epoch without waiting."""
        self._next_save = 0.0

    @property
    def due(self) -> bool:
        return time.monotonic() >= self._next_save

    def save(self, details: dict, state: dict, live: dict) -> None:
        """Write the run; raises OSError when the disk refuses.

        The new file is written completely, under another name, before it
        takes the place of the old one. A power cut at any moment therefore
        leaves one whole file: the new one or the one before it.
        """
        started = time.monotonic()
        # The unfinished networks, each with the folder of its weights.
        unfinished = {}
        if state["current"] is not None:
            unfinished["current"] = state["current"]
        for index, network in enumerate(state.get("together", ())):
            unfinished[f"together/{index:03d}"] = network
        manifest = {
            **details,
            "format_version": 2 if "together" in state else 1,
            "saved_at": time.time(),
            "finished": [
                {k: v for k, v in member.items() if k != "checkpoint_bytes"}
                for member in state["finished"]
            ],
            "current": _figures(state["current"]),
        }
        if "together" in state:
            manifest["together"] = [_figures(n) for n in state["together"]]
        try:
            with self._lock:
                with self._temporary.open("wb") as handle:
                    # The weights hardly shrink, so only the JSON is compressed.
                    with zipfile.ZipFile(handle, "w") as archive:
                        for name, value in (("run", manifest), ("live", live)):
                            archive.writestr(
                                f"{name}.json",
                                json.dumps(value),
                                compress_type=zipfile.ZIP_DEFLATED,
                            )
                        for index, member in enumerate(state["finished"]):
                            archive.writestr(
                                f"finished/{index:03d}.pt", member["checkpoint_bytes"]
                            )
                        for name, network in unfinished.items():
                            archive.writestr(f"{name}/latest.pt", network["latest"])
                            archive.writestr(f"{name}/best.pt", network["best"])
                    handle.flush()
                    os.fsync(handle.fileno())  # really on the disk, not in a cache
                _patiently(lambda: os.replace(self._temporary, self.path))
        finally:
            # After a failure, too, the next attempt waits its turn.
            now = time.monotonic()
            self._next_save = now + max(SAVE_EVERY, 20 * (now - started))

    def read_details(self) -> dict | None:
        """run.json only (fast), or None without a saved run.

        Raises ValueError when the file is damaged or from another version.
        """
        with self._lock:
            if not self.path.exists():
                return None
            with _readable(), zipfile.ZipFile(self.path) as archive:
                return _manifest(archive)

    def load(self) -> tuple[dict, dict, dict]:
        """(details, state, live) as they were given to save()."""
        with self._lock:
            if not self.path.exists():
                raise ValueError("There is no unfinished training to resume.")
            with _readable(), zipfile.ZipFile(self.path) as archive:
                manifest = _manifest(archive)

                def network(figures, name):
                    if figures is None:
                        return None
                    return {
                        **figures,
                        "latest": archive.read(f"{name}/latest.pt"),
                        "best": archive.read(f"{name}/best.pt"),
                    }

                state: dict[str, Any] = {
                    "finished": [
                        {
                            **member,
                            "checkpoint_bytes": archive.read(f"finished/{index:03d}.pt"),
                        }
                        for index, member in enumerate(manifest["finished"])
                    ],
                    "current": network(manifest["current"], "current"),
                }
                if "together" in manifest:
                    state["together"] = [
                        network(figures, f"together/{index:03d}")
                        for index, figures in enumerate(manifest["together"])
                    ]
                return manifest, state, json.loads(archive.read("live.json"))

    def discard(self) -> None:
        with self._lock:
            _patiently(lambda: self.path.unlink(missing_ok=True))
            _patiently(lambda: self._temporary.unlink(missing_ok=True))


def _figures(network: dict | None) -> dict | None:
    """A network's state without its weights, which get files of their own."""
    if network is None:
        return None
    return {k: v for k, v in network.items() if k not in ("latest", "best")}


def _patiently(change) -> None:
    """Replace or remove a file, waiting a little if another program has it."""
    for attempt in range(FILE_ATTEMPTS):
        try:
            change()
            return
        except PermissionError:
            if attempt == FILE_ATTEMPTS - 1:
                raise
            time.sleep(0.05 * 2**attempt)


DAMAGE = (
    zipfile.BadZipFile,
    zlib.error,
    json.JSONDecodeError,
    KeyError,
    TypeError,
    EOFError,
    OSError,
)


class _readable:
    """Turns every way a damaged file can fail into one clear ValueError."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, kind, error, trace) -> bool:
        if isinstance(error, DAMAGE):
            raise ValueError("The saved progress is damaged and cannot be read.") from error
        return False


def _manifest(archive: zipfile.ZipFile) -> dict:
    manifest = json.loads(archive.read("run.json"))
    if manifest["format_version"] not in (1, AUTOSAVE_FORMAT_VERSION):
        raise ValueError("The progress was saved by another version of the app.")
    return manifest
