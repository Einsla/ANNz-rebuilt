"""The web app's memory: settings, data and trained model, kept on disk.

Streamlit kept everything in ``st.session_state``. The web app instead keeps
one ``Workspace`` object in the server and mirrors it to a folder, so a page
refresh or a server restart does not lose a trained model.

Folder layout (all files are optional until the step that creates them)::

    state.json          settings chosen in the page (columns, splits, network ...)
    catalogue.csv|tsv   the uploaded galaxy catalogue
    checkpoint.bin      trained weights (single network or committee)
    history.csv         loss per epoch
    evaluation.csv      latest evaluation report
    optimisation.csv    ranked activation-search results
    quality.csv         data-quality summary from the analysis step
    correlations.csv    exploratory correlation matrix
    predictions/        prediction CSV files written by the predict step (kept
                        on reset), and made_with.json: the fingerprint of the
                        model behind each file, so that only the files of the
                        current model are listed
    candidates/         one JSON result per compared candidate network, reused
                        when the same comparison is run again (kept on reset)
    training_run.zip    a training run that is not finished yet, saved while it
                        runs so it can be resumed (see autosave.py)
    preferences.json    settings of this computer rather than of the analysis,
                        such as the compute device (kept on reset, not put in
                        project ZIPs)
"""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
from pathlib import Path
from typing import Any

import pandas as pd

from ..architecture import (
    DEFAULT_MIXTURE_COMPONENTS,
    DEFAULT_SIGMA_FLOOR,
    Architecture,
    NetworkStructure,
)
from ..data_preparation import DataPreparation
from ..neural_network import DEFAULT_GAUSSIAN_CLIP_NORM, DEFAULT_LR_SCHEDULER

DEFAULT_STATE: dict[str, Any] = {
    "catalogue_name": None,
    "catalogue_sha256": None,
    # File name of the catalogue that an opened project was made with, while
    # that file still has to be uploaded (the project ZIP was saved without
    # it). catalogue_sha256 then already holds the expected fingerprint.
    "missing_catalogue_name": None,
    "columns": [],
    "inputs": [],
    "targets": [],
    "preparation": None,
    "hidden_layers": [10],
    "hidden_activations": None,
    # Before 5.7.1 a layer could be "Auto" (one flag per layer). The page no
    # longer offers it; older workspaces are migrated when loaded. Kept for
    # scripts that still send the flags.
    "auto_activations": None,
    # The candidate networks typed in the Network step, as the page shows
    # them: [{"hidden_layers": [10, 10], "activations": ["auto", "tanh"]}].
    # None = one candidate built from the current network.
    "network_candidates": None,
    # Version of the saved settings: 2 = scheduler on by default (5.5.0),
    # 3 = (5.6.0 only) a choice for sigma_input in sigma_total, since 5.6.1
    # decided automatically from the model, so the key is dropped on loading;
    # 4 = no "Auto" activations (5.7.1): older Auto layers are migrated.
    "state_version": 4,
    # "gaussian" (default), "mixture" (several Gaussians per target, combined
    # like Gaussian) or "point" (baseline). With Gaussian output every
    # model is a modern committee (1 member = a single Gaussian network); with
    # point output, 1 member is a single network and more use the legacy
    # ANNzPlus committee rules.
    "output_mode": "gaussian",
    # Gaussians per target, used with mixture output only.
    "n_components": DEFAULT_MIXTURE_COMPONENTS,
    # A few evaluated objects with several peaks, drawn in Evaluate.
    "density_examples": [],
    # The last prediction of a mixture model: its files, how many objects have
    # several peaks and a few curves, drawn in Predict. None = none yet.
    "prediction_summary": None,
    "safeguards": {
        "sigma_floor": DEFAULT_SIGMA_FLOOR,
        "mse_warmup_epochs": 0,
        "beta_nll": 0.0,
        "gradient_clip_norm": DEFAULT_GAUSSIAN_CLIP_NORM,
    },
    "comparison_warnings": [],
    # ReduceLROnPlateau scheduler: on by default since 5.5.0 (workspaces
    # saved by older versions are switched on when loaded). use_in_search
    # also applies it to the activation search (constant LR otherwise).
    "lr_scheduler": {
        "enabled": True,
        **DEFAULT_LR_SCHEDULER,
        "use_in_search": False,
    },
    # Notes from the last training or search (e.g. scheduler warnings).
    "training_notes": [],
    "training_config": {},
    "error_columns": {},
    # How each input's error column was set (5.9.0): "suggested" (matched
    # automatically from the names) or "confirmed" (accepted or picked by
    # the user, "Not provided" included). An input missing here counts as
    # confirmed when it has a column (choices made before 5.9.0) and as not
    # yet matched when it has none.
    "error_status": {},
    # Row filters of the Check data step (5.9.0): only rows whose value of
    # each column lies in [min, max] go on to the later steps. The catalogue
    # file itself is never changed. [{"column": "z", "min": 0, "max": 1}]
    "row_filters": [],
    # The filters the last data check used (None = unknown: made before
    # 5.9.0), so the page can say when the check is out of date.
    "quality_row_filters": None,
    "uncertainty": {
        "sigma_input_method": "jacobian",
        "mc_draws": 100,
    },
    "model_loaded": False,
}

# Per-computer settings (compute device), kept apart from the analysis state.
PREFERENCES_FILE = "preferences.json"

# In predictions/: {"predictions_<time>.csv": SHA-256 of the model's checkpoint}.
MADE_WITH_FILE = "made_with.json"

# Table files kept next to state.json, by their name in the API.
TABLE_FILES = {
    "history": "history.csv",
    "evaluation": "evaluation.csv",
    "optimisation": "optimisation.csv",
    "quality": "quality.csv",
    "correlations": "correlations.csv",
    "comparison": "comparison.csv",
}


def training_mode_from_config(training_config: dict) -> str:
    """How a saved model combines its networks: "modern" (Gaussian committee,
    including a single Gaussian network), "legacy" (point committee) or
    "single" (one point network)."""
    if training_config.get("committee_type") == "modern":
        return "modern"
    if training_config.get("committee_enabled", False):
        return "legacy"
    return "single"


class Workspace:
    """Settings and results of the current analysis, mirrored to ``folder``."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "predictions").mkdir(exist_ok=True)
        # The server handles requests on several threads; this lock makes
        # sure two requests never change the workspace at the same moment.
        self.lock = threading.RLock()
        self.state: dict[str, Any] = json.loads(json.dumps(DEFAULT_STATE))
        state_file = self.folder / "state.json"
        if state_file.exists():
            try:
                saved = json.loads(state_file.read_text(encoding="utf-8"))
                old_version = int(saved.get("state_version", 1))
                for key, value in saved.items():
                    if key not in DEFAULT_STATE:
                        continue  # settings from older versions are ignored
                    if isinstance(DEFAULT_STATE[key], dict) and isinstance(value, dict):
                        self.state[key].update(value)  # keep new default keys
                    else:
                        self.state[key] = value
                self.state["state_version"] = DEFAULT_STATE["state_version"]
                if old_version < 2:
                    # Before 5.5.0 the scheduler was off by default.
                    self.state["lr_scheduler"]["enabled"] = True
                # sigma_input in sigma_total is no longer a setting (5.6.1).
                self.state["uncertainty"].pop("include_sigma_input", None)
                if old_version < 4:
                    self._migrate_auto_activations()
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                pass  # A damaged state file just means starting fresh.
        self._model_fingerprint: tuple[tuple[int, int], str] | None = None
        self._claim_older_predictions()

    def _migrate_auto_activations(self) -> None:
        """Turn "Auto" layers (5.4.0 to 5.7.0) into ordinary choices.

        With a trained model or a search result the activations were already
        chosen, so they are kept. Otherwise an Auto layer only held a
        placeholder, so the activations are forgotten (tanh is shown) and the
        network has to be confirmed again.
        """
        auto = self.state.get("auto_activations") or []
        if any(auto):
            chosen = (self.folder / "checkpoint.bin").exists() or (
                self.folder / TABLE_FILES["optimisation"]
            ).exists()
            if not chosen:
                self.state["hidden_activations"] = None
        self.state["auto_activations"] = None
        rows = self.state.get("network_candidates")
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, dict):
                    continue
                activations = row.get("activations") or []
                row["activations"] = ["tanh" if a == "auto" else a for a in activations]

    # -- saving ------------------------------------------------------------

    def save(self) -> None:
        with self.lock:
            temporary = self.folder / "state.json.tmp"
            temporary.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
            temporary.replace(self.folder / "state.json")

    def reset(self) -> None:
        """Forget everything and start a new, empty analysis."""
        with self.lock:
            for item in self.folder.iterdir():
                # Saved candidate results are keyed by the catalogue's
                # fingerprint, so they stay valid for a later analysis.
                # Prediction files are kept too, but listed only with the
                # model that made them (see prediction_files).
                if item.name in ("predictions", "candidates", PREFERENCES_FILE):
                    continue
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()
            self.state = json.loads(json.dumps(DEFAULT_STATE))
            self.save()

    @property
    def device(self) -> str:
        """Where to compute: "auto" (GPU when available), "cpu" or "cuda"."""
        try:
            value = json.loads(
                (self.folder / PREFERENCES_FILE).read_text(encoding="utf-8")
            ).get("device", "auto")
        except (OSError, ValueError, AttributeError):
            value = "auto"
        return value if value in ("auto", "cpu", "cuda") else "auto"

    @device.setter
    def device(self, value: str) -> None:
        with self.lock:
            path = self.folder / PREFERENCES_FILE
            try:
                preferences = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(preferences, dict):
                    preferences = {}
            except (OSError, ValueError):
                preferences = {}
            preferences["device"] = value
            path.write_text(json.dumps(preferences, indent=2), encoding="utf-8")

    @property
    def candidates_folder(self) -> Path:
        return self.folder / "candidates"

    def candidate_files(self) -> list[Path]:
        folder = self.candidates_folder
        return sorted(folder.glob("*.json")) if folder.is_dir() else []

    # -- catalogue -----------------------------------------------------------

    @property
    def catalogue_path(self) -> Path | None:
        name = self.state.get("catalogue_name")
        if not name:
            return None
        path = self.folder / (
            "catalogue.tsv" if name.lower().endswith(".tsv") else "catalogue.csv"
        )
        return path if path.exists() else None

    @property
    def separator(self) -> str:
        name = self.state.get("catalogue_name") or ""
        return "\t" if name.lower().endswith(".tsv") else ","

    def store_catalogue(self, file_object, filename: str) -> None:
        """Copy an uploaded catalogue to disk in pieces (no size limit in memory)."""
        with self.lock:
            for old in ("catalogue.csv", "catalogue.tsv"):
                (self.folder / old).unlink(missing_ok=True)
            target = self.folder / (
                "catalogue.tsv"
                if filename.lower().endswith(".tsv")
                else "catalogue.csv"
            )
            digest = hashlib.sha256()
            with target.open("wb") as handle:
                while True:
                    block = file_object.read(1024 * 1024)
                    if not block:
                        break
                    digest.update(block)
                    handle.write(block)
            self.state["catalogue_name"] = filename
            self.state["missing_catalogue_name"] = None
            self.state["catalogue_sha256"] = digest.hexdigest()

    # -- tables and checkpoint -------------------------------------------------

    def read_table(self, name: str) -> pd.DataFrame | None:
        path = self.folder / TABLE_FILES[name]
        if not path.exists():
            return None
        index_col = 0 if name == "correlations" else None
        return pd.read_csv(path, index_col=index_col)

    def write_table(self, name: str, frame: pd.DataFrame | None) -> None:
        path = self.folder / TABLE_FILES[name]
        if frame is None:
            path.unlink(missing_ok=True)
        else:
            frame.to_csv(path, index=(name == "correlations"))

    @property
    def has_checkpoint(self) -> bool:
        """Whether a trained model is saved, without reading the file."""
        return (self.folder / "checkpoint.bin").exists()

    @property
    def checkpoint(self) -> bytes | None:
        path = self.folder / "checkpoint.bin"
        return path.read_bytes() if path.exists() else None

    @checkpoint.setter
    def checkpoint(self, blob: bytes | None) -> None:
        path = self.folder / "checkpoint.bin"
        if blob is None:
            path.unlink(missing_ok=True)
        else:
            path.write_bytes(blob)

    # -- prediction files --------------------------------------------------------

    @property
    def predictions_folder(self) -> Path:
        return self.folder / "predictions"

    @property
    def model_fingerprint(self) -> str | None:
        """SHA-256 of the trained model, or None without one.

        A model is trained on one catalogue, so this stands for both. Saving
        and reopening a model or a project does not change it.
        """
        path = self.folder / "checkpoint.bin"
        with self.lock:
            try:
                info = path.stat()
                version = (info.st_mtime_ns, info.st_size)
                # Read again only when the file changed: the page asks often.
                if not self._model_fingerprint or self._model_fingerprint[0] != version:
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    self._model_fingerprint = (version, digest)
            except FileNotFoundError:
                return None
            return self._model_fingerprint[1]

    def _made_with(self) -> dict[str, str]:
        try:
            saved = json.loads(
                (self.predictions_folder / MADE_WITH_FILE).read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return {}
        return saved if isinstance(saved, dict) else {}

    def record_predictions(self, names: list[str], fingerprint: str) -> None:
        """Remember which model made these predictions_<time>.csv files."""
        with self.lock:
            path = self.predictions_folder / MADE_WITH_FILE
            made_with = {**self._made_with(), **dict.fromkeys(names, fingerprint)}
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text(json.dumps(made_with, indent=2), encoding="utf-8")
            temporary.replace(path)

    def _claim_older_predictions(self) -> None:
        """Match files from versions that did not record the model, once.

        checkpoint.bin is written whenever the model changes, so files written
        after it came from the current model. The model of older files is not
        known, so they are not listed.
        """
        checkpoint = self.folder / "checkpoint.bin"
        if (
            self.predictions_folder / MADE_WITH_FILE
        ).exists() or not checkpoint.exists():
            return
        since = checkpoint.stat().st_mtime
        names = [
            path.name
            for path in self.predictions_folder.glob("predictions_*.csv")
            if path.stat().st_mtime >= since
        ]
        self.record_predictions(names, self.model_fingerprint)

    def prediction_files(self) -> tuple[list[str], list[str], int]:
        """The current model's prediction files (newest first), their full-PDF
        files, and how many prediction files belong to other models."""
        names = [p.name for p in self.predictions_folder.glob("predictions_*.csv")]
        model = self.model_fingerprint if names else None
        made_with = self._made_with() if model else {}
        listed = (
            sorted((n for n in names if made_with.get(n) == model), reverse=True)
            if model
            else []
        )
        pdfs = sorted(n.replace("predictions_", "pdf_", 1) for n in listed)
        pdfs = [n for n in pdfs if (self.predictions_folder / n).exists()]
        return listed, pdfs, len(names) - len(listed)

    def clear_model(self) -> None:
        """Drop the trained model and its reports (after settings change)."""
        with self.lock:
            self.checkpoint = None
            for name in ("history", "evaluation", "optimisation", "comparison"):
                self.write_table(name, None)
            self.state["training_config"] = {}
            self.state["comparison_warnings"] = []
            self.state["density_examples"] = []
            self.state["prediction_summary"] = None
            self.state["training_notes"] = []

    # -- objects used by the ML code ------------------------------------------

    @property
    def preparation(self) -> DataPreparation | None:
        config = self.state.get("preparation")
        return DataPreparation.from_config_dict(config) if config else None

    def architecture(self) -> Architecture | None:
        """The network described by the current settings, or None if incomplete."""
        try:
            structure = NetworkStructure(
                tuple(self.state["inputs"]),
                tuple(self.state["targets"]),
                tuple(self.state["hidden_layers"]),
            )
        except ValueError:
            return None
        activations = self.state.get("hidden_activations")
        if not activations or len(activations) != len(structure.hidden_layers):
            # Without an optimisation result every hidden layer uses tanh.
            activations = ["tanh"] * len(structure.hidden_layers)
        return structure.with_activations(
            activations,
            self.state["output_mode"],
            sigma_floor=self.state["safeguards"]["sigma_floor"],
            n_components=self.state["n_components"],
        )
