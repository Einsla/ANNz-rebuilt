"""Local web server: the HTML page talks to the ML code through these URLs.

Every ``/api/...`` function below is a small adapter: it reads the request,
calls the same ``annz_rebuilt`` functions the Streamlit app uses, stores the
result in the Workspace, and answers with JSON. Slow steps run as background
jobs (see jobs.py). The server only listens on 127.0.0.1, so nothing is
reachable from other computers.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import tempfile
import threading
from datetime import datetime
from pathlib import Path

# pydantic needs typing.Optional/List on Python 3.9 (no `X | None` there).
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import __version__
from ..architecture import (
    MAX_MIXTURE_COMPONENTS,
    OUTPUT_MODES,
    SUPPORTED_ACTIVATIONS,
    Architecture,
    NetworkStructure,
)
from ..baseline import compare_point_and_gaussian
from ..committee import (
    evaluate_committee,
    evaluate_modern_committee,
    pdf_row_curves,
    read_pdf_row,
    train_committee,
    trains_together,
    write_committee_predictions_csv,
    write_modern_predictions_csv,
)
from ..data_analysis import analyze_catalogue_csv
from ..data_preparation import (
    _read_chunks,
    filter_values_mask,
    fit_data_preparation,
    normalise_row_filters,
    row_filter_mask,
)
from ..model_bundle import create_model_bundle, open_model_bundle
from ..neural_network import (
    DEVICE_CHOICES,
    device_info,
    device_info_if_ready,
    evaluate_model,
    normalise_lr_scheduler,
    train_model,
    write_predictions_csv,
)
from ..optimisation import (
    MAX_SEARCH_CANDIDATES,
    plan_candidate_search,
    run_candidate_search,
)
from ..project import create_project_zip, open_project_zip
from . import light_csv
from .autosave import TrainingAutosave
from .jobs import JobCancelled, JobPaused, JobRunner
from .live import CandidateProgress, TrainingProgress
from .workspace import TABLE_FILES, Workspace, training_mode_from_config

STATIC_FOLDER = Path(__file__).parent / "static"
# Where the training rows are kept between epochs (training_data.py).
DATA_PLACES = {
    "gpu": "data in GPU memory",
    "ram": "data in RAM",
    "file": "data read from the file every epoch",
}


class PageFiles(StaticFiles):
    """The page's own files (index.html, app.js, style.css...), served so the
    browser always asks whether they changed before using its saved copy.

    Without this a browser may keep an old style.css or app.js after an
    update, so a fix does not show until Ctrl+F5. "no-cache" does not mean
    "download every time": an unchanged file costs one short 304 answer,
    because the server already sends an ETag and Last-Modified for each file.
    """

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response
# FastAPI marker meaning "this argument is an uploaded file".
UPLOADED_FILE = File(...)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def clean_json(value: Any) -> Any:
    """Make numbers JSON-safe: NumPy -> Python, NaN/inf -> None."""
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def table_json(frame: pd.DataFrame | None, *, keep_index: bool = False) -> dict | None:
    """A DataFrame as {"columns": [...], "rows": [[...], ...]} for the page."""
    if frame is None:
        return None
    if keep_index:
        frame = frame.reset_index().rename(columns={"index": ""})
    data = json.loads(frame.to_json(orient="split", index=False))
    return {"columns": data["columns"], "rows": data["data"]}


def fail(message: str, status: int = 400):
    raise HTTPException(status_code=status, detail=message)


# ---------------------------------------------------------------------------
# Request bodies (pydantic checks the types for us)
# ---------------------------------------------------------------------------


class SelectionBody(BaseModel):
    inputs: List[str]
    targets: List[str]


class PrepareBody(BaseModel):
    # Since 5.9.0 any proportions work (for example 33/33/34), as long as
    # training and validation add to at most 100%.
    train_percent: int = Field(70, ge=1, le=99)
    validation_percent: int = Field(15, ge=0, le=98)
    random_seed: int = Field(42, ge=0)
    rows_per_batch: int = Field(50_000, ge=1_000, le=1_000_000)
    batch_size: int = Field(512, ge=1, le=65_536)
    # None or "" = random split with exact shares; a column name = stratified (sorted dealing).
    stratify_column: Optional[str] = None


class AnalyseBody(BaseModel):
    rows_per_batch: int = Field(50_000, ge=1_000, le=1_000_000)


class RowFilterBody(BaseModel):
    column: str
    min: Optional[float] = None
    max: Optional[float] = None


class FiltersBody(BaseModel):
    filters: List[RowFilterBody] = []


class NetworkBody(BaseModel):
    hidden_layers: List[int]
    hidden_activations: Optional[List[str]] = None
    # One flag per layer: True = let the activation search choose it (the
    # matching hidden_activations entry is then only a placeholder).
    auto_activations: Optional[List[bool]] = None
    # The candidate rows as typed in the page (kept so the page can redraw
    # them; never changes the model).
    network_candidates: Optional[List[Dict[str, Any]]] = None


class PdfRowBody(BaseModel):
    """The header and one line of a pdf_<time>.csv file."""

    header: List[str] = Field(max_length=100_000)
    line: List[str] = Field(max_length=100_000)


class LrSchedulerBody(BaseModel):
    enabled: Optional[bool] = None
    factor: Optional[float] = Field(None, gt=0, lt=1)
    patience: Optional[int] = Field(None, ge=1, le=1000)
    min_lr: Optional[float] = Field(None, ge=0, lt=1)
    use_in_search: Optional[bool] = None


class DeviceBody(BaseModel):
    device: str


# How much the validation loss must drop to count as better, both for the
# learning-rate scheduler and for early stopping.
DEFAULT_MIN_IMPROVEMENT = 1e-8


class SettingsBody(BaseModel):
    output_mode: Optional[str] = None
    sigma_floor: Optional[float] = Field(None, gt=0, lt=1)
    n_components: Optional[int] = Field(None, ge=2, le=MAX_MIXTURE_COMPONENTS)
    mse_warmup_epochs: Optional[int] = Field(None, ge=0, le=1000)
    beta_nll: Optional[float] = Field(None, ge=0, le=1)
    gradient_clip_norm: Optional[float] = Field(None, ge=0, le=1000)
    error_columns: Optional[Dict[str, str]] = None
    error_status: Optional[Dict[str, str]] = None
    sigma_input_method: Optional[str] = None
    mc_draws: Optional[int] = Field(None, ge=2, le=10_000)
    lr_scheduler: Optional[LrSchedulerBody] = None


class CandidateBody(BaseModel):
    hidden_layers: List[int]
    # Per hidden layer, the activations to try (one name fixes the layer).
    activations: List[List[str]]


class OptimiseBody(BaseModel):
    # The candidate networks to compare (5.7.0).
    candidates: Optional[List[CandidateBody]] = None
    # Before 5.7.0: activations to try per layer of the current network.
    # Still accepted, as one candidate.
    activation_choices: Optional[List[List[str]]] = None
    # The candidate rows as typed in the page, kept for redrawing them.
    network_candidates: Optional[List[Dict[str, Any]]] = None
    learning_rates: List[float] = [0.0003, 0.001]
    max_epochs: int = Field(2000, ge=1, le=20_000)
    patience: Optional[int] = Field(30, ge=1, le=200)
    # As in TrainBody.
    min_improvement: float = Field(DEFAULT_MIN_IMPROVEMENT, ge=0, le=1)


# Kept with every run. Without it (up to 5.13.0) the page takes 2000 epochs and
# a minimum improvement of 0.0001 for the old defaults, not for choices.
TRAINING_DEFAULTS_VERSION = 2

# Defaults for the Train step. "epochs" is the maximum: with a validation
# split, early stopping usually ends training long before it.
DEFAULT_TRAINING = {
    "members": 5,
    "epochs": 9999,
    "learning_rate": 0.001,
    "early_stopping_patience": 30,
    "early_stopping_min_improvement": DEFAULT_MIN_IMPROVEMENT,
}


class TrainBody(BaseModel):
    epochs: int = Field(DEFAULT_TRAINING["epochs"], ge=1, le=20_000)
    learning_rate: float = Field(DEFAULT_TRAINING["learning_rate"], gt=0, le=1)
    # 1 = one network; more = a committee (Gaussian: modern, point: legacy).
    members: int = Field(DEFAULT_TRAINING["members"], ge=1, le=20)
    input_noise: bool = False
    # Stop when the validation loss has not improved for this many epochs
    # (the best epoch is kept). None or 0 = always run every epoch.
    early_stopping_patience: Optional[int] = Field(
        DEFAULT_TRAINING["early_stopping_patience"], ge=0, le=1000
    )
    # A smaller drop of the validation loss does not restart that count, nor
    # the one of the learning-rate scheduler.
    early_stopping_min_improvement: float = Field(
        DEFAULT_TRAINING["early_stopping_min_improvement"], ge=0, le=1
    )


class EvaluateBody(BaseModel):
    split: str = "test"


class CompareBody(BaseModel):
    epochs: int = Field(50, ge=1, le=5000)
    learning_rate: float = Field(0.001, gt=0, le=1)
    patience: Optional[int] = Field(None, ge=1, le=200)
    # The web page always uses validation, keeping test for Evaluate.
    split: str = "validation"


# ---------------------------------------------------------------------------
# The application
# ---------------------------------------------------------------------------


# A transparent 1x1 GIF for GET /api/ready.
READY_GIF = (
    b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!\xf9\x04"
    b"\x01\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"
)


def create_app(workspace_folder: str | Path) -> FastAPI:
    """Build the web app around one workspace folder."""
    app = FastAPI(title="ANNzPlus Python", version=__version__)
    ws = Workspace(workspace_folder)
    jobs = JobRunner()
    autosave = TrainingAutosave(ws.folder)
    app.state.workspace = ws
    app.state.jobs = jobs
    # Set after the first GET /api/state: the page is showing, so __main__
    # can start loading pandas and PyTorch in the background.
    app.state.page_shown = threading.Event()

    def run_device() -> str:
        """The device setting to use now. "auto" means the GPU when one is
        available, otherwise the CPU. A GPU choice saved on a computer that
        has no usable GPU falls back to "auto" (so the CPU)."""
        chosen = ws.device
        if chosen == "cuda" and not device_info()["gpu_available"]:
            return "auto"
        return chosen

    def device_state(wait: bool = True) -> dict:
        """The device setting and what this computer can use.

        With ``wait=False`` the answer does not wait for PyTorch to load: while
        it is still loading, ``checking`` is True and the page asks again with
        GET /api/device.
        """
        if wait:
            info = device_info()
        else:
            info = device_info_if_ready()
            if info is None:
                return {"setting": ws.device, "saved_setting": ws.device, "checking": True}
        chosen = run_device()
        uses_gpu = info["gpu_available"] and chosen in ("auto", "cuda")
        return {
            "setting": chosen,
            "saved_setting": ws.device,
            "uses": "cuda" if uses_gpu else "cpu",
            **info,
        }

    def require_idle():
        if jobs.busy:
            fail("A task is still running. Wait for it or press Stop.", 409)

    def require_catalogue() -> Path:
        path = ws.catalogue_path
        if path is None:
            fail("Upload a galaxy catalogue first.")
        return path

    # Numeric values of single columns, kept in memory for the live filter
    # counts: (catalogue fingerprint, column) -> float array.
    column_cache: dict = {}

    def column_values(path: Path, name: str) -> np.ndarray:
        key = (ws.state["catalogue_sha256"], name)
        if key not in column_cache:
            if name not in ws.state["columns"]:
                fail(f"Unknown column: {name}")
            parts = []
            for chunk in pd.read_csv(
                path, sep=ws.separator, chunksize=200_000, dtype=str,
                keep_default_na=True,
                usecols=lambda c: str(c).lstrip("#").strip() == name,
            ):
                parts.append(
                    pd.to_numeric(chunk.iloc[:, 0], errors="coerce").to_numpy(
                        dtype="float64", na_value=np.nan
                    )
                )
            if len(column_cache) >= 24:
                column_cache.clear()
            column_cache[key] = (
                np.concatenate(parts) if parts else np.empty(0, dtype="float64")
            )
        return column_cache[key]

    def tidy_filters(filters) -> list:
        try:
            tidy = normalise_row_filters(
                [{"column": f.column, "min": f.min, "max": f.max} for f in filters]
            )
        except ValueError as exc:
            fail(str(exc))
        unknown = {f["column"] for f in tidy}.difference(ws.state["columns"])
        if unknown:
            fail("Unknown filter columns: " + ", ".join(sorted(unknown)))
        return [dict(f) for f in tidy]

    def filter_counts(path: Path, filters: list) -> dict:
        """Rows outside each filter's range, and rows every filter keeps."""
        total = None
        keep = None
        removed = []
        for row_filter in filters:
            values = column_values(path, row_filter["column"])
            inside = filter_values_mask(values, row_filter)
            removed.append(int((~inside).sum()))
            keep = inside if keep is None else keep & inside
            total = len(values)
        if total is None:
            total = len(column_values(path, ws.state["columns"][0]))
        kept = total if keep is None else int(keep.sum())
        return {"total_rows": total, "kept_rows": kept, "removed": removed}

    def require_preparation():
        preparation = ws.preparation
        if preparation is None:
            fail("Prepare the data splits first (Split the data step).")
        return preparation

    def require_architecture():
        architecture = ws.architecture()
        if architecture is None:
            fail("Choose inputs, targets and a valid network first.")
        return architecture

    def require_model() -> bytes:
        checkpoint = ws.checkpoint
        if checkpoint is None:
            fail("Train a model (Train step) or load a saved model first.")
        return checkpoint

    def require_training_allowed():
        if ws.state["model_loaded"]:
            fail(
                "A saved model is loaded for prediction only. Press 'Start a new "
                "analysis' to train."
            )

    def sigma_input_in_total() -> dict:
        """Whether sigma_total includes sigma_input, and why.

        Decided automatically (there is no setting): it is left out only
        when the model was trained with training-input noise, because
        sigma_learned then already holds that scatter and adding sigma_input
        would count it twice.
        """
        noise = (ws.state["training_config"] or {}).get("input_noise_columns")
        if noise:
            return {
                "include": False,
                "reason": "sigma_input is left out of sigma_total: the model was "
                "trained with input noise, so sigma_learned already contains "
                "the input scatter",
            }
        return {
            "include": True,
            "reason": "sigma_input is included in sigma_total: the model was "
            "trained without input noise",
        }

    def uncertainty_options() -> dict:
        settings = ws.state["uncertainty"]
        return {
            "sigma_input_method": settings["sigma_input_method"],
            "mc_draws": int(settings["mc_draws"]),
            "include_sigma_input": sigma_input_in_total()["include"],
        }

    # -- reading the current state -------------------------------------------

    @app.get("/api/state")
    def get_state():
        # This answer is built without pandas (light_csv), so the page can
        # show before pandas has finished loading in the background.
        preview = None
        path = ws.catalogue_path
        if path is not None:
            # An unreadable file gives None; it is reported at upload time.
            preview = light_csv.read_table(path, sep=ws.separator, nrows=10)
            if preview is not None:
                preview["columns"] = [c.lstrip("#").strip() for c in preview["columns"]]
        preparation = ws.preparation
        has_model = ws.has_checkpoint
        architecture = ws.architecture()
        trained_mode = training_mode_from_config(ws.state["training_config"])
        predictions, pdf_files, other_predictions = ws.prediction_files()
        app.state.page_shown.set()
        return JSONResponse(
            clean_json(
                {
                    "version": __version__,
                    "state": ws.state,
                    "sigma_input_in_total": sigma_input_in_total(),
                    "saved_candidate_results": len(ws.candidate_files()),
                    "workspace": str(ws.folder),
                    "has_catalogue": path is not None,
                    "preview": preview,
                    "preparation": None
                    if preparation is None
                    else {
                        "usable_rows": preparation.usable_rows,
                        "dropped_rows": preparation.dropped_rows,
                        "total_rows": preparation.total_rows,
                        "kept_rows": preparation.kept_rows,
                        "row_filters": list(preparation.row_filters),
                        "rows_by_split": preparation.rows_by_split,
                        "split_method": preparation.split_method,
                        "stratify_column": preparation.stratify_column,
                        "split_check": list(preparation.split_check),
                        "scaling": {
                            "columns": [
                                "variable",
                                "role",
                                "training_mean",
                                "training_scale",
                            ],
                            "rows": [
                                [name, role, float(mean), float(scale)]
                                for role, names, means, scales in (
                                    (
                                        "input",
                                        preparation.input_columns,
                                        preparation.input_mean,
                                        preparation.input_scale,
                                    ),
                                    (
                                        "target",
                                        preparation.target_columns,
                                        preparation.target_mean,
                                        preparation.target_scale,
                                    ),
                                )
                                for name, mean, scale in zip(names, means, scales)
                            ],
                        },
                    },
                    "architecture": None
                    if architecture is None
                    else architecture.to_export_config_dict(),
                    "activations": sorted(SUPPORTED_ACTIVATIONS),
                    "max_search_candidates": MAX_SEARCH_CANDIDATES,
                    "training_defaults": DEFAULT_TRAINING,
                    "has_model": has_model,
                    "trained_mode": trained_mode if has_model else None,
                    "tables": {
                        name: light_csv.read_table(
                            ws.folder / file_name, index_first=(name == "correlations")
                        )
                        if (ws.folder / file_name).exists()
                        else None
                        for name, file_name in TABLE_FILES.items()
                    },
                    # Only the files made with the current model.
                    "predictions": predictions,
                    # The curves of every object, next to predictions_<same time>.
                    "pdf_files": pdf_files,
                    "other_predictions": other_predictions,
                    "job": jobs.snapshot(),
                    "unfinished_training": unfinished_training(),
                    "device": device_state(wait=False),
                }
            )
        )

    @app.get("/api/job")
    def get_job(since: int = Query(0, ge=0)):
        """Progress of the current job. Training and comparing candidates add
        "live" with the loss curves; ``since`` is how many of its points the page
        already has."""
        job = jobs.snapshot()
        live = jobs.live
        if job is not None and live is not None:
            job["live"] = live.snapshot(since)
        return JSONResponse(clean_json(job))

    @app.post("/api/job/cancel")
    def cancel_job():
        jobs.cancel()
        return {"ok": True}

    @app.post("/api/job/pause")
    def pause_job():
        """Pause button: save the training run and end it, to resume later."""
        job = jobs.snapshot()
        if job is None or job["status"] != "running" or job["kind"] != "train":
            fail("Only a running training can be paused.", 409)
        jobs.pause()
        return {"ok": True}

    @app.post("/api/reset")
    def reset():
        require_idle()
        ws.reset()
        return {"ok": True}

    # -- step 1: catalogue and variables -----------------------------------------

    def is_current_catalogue(upload, name: str) -> bool:
        """Whether an uploaded file is the catalogue this analysis was made with.

        Compares the SHA-256 fingerprint, which an opened project brings along
        even when its ZIP has no catalogue inside. The columns in use are
        checked too: the same bytes under another extension (.csv or .tsv)
        would be read with the wrong separator.
        """
        expected = ws.state["catalogue_sha256"]
        if not expected:
            return False
        digest = hashlib.sha256()
        first_line = upload.readline()
        digest.update(first_line)
        while block := upload.read(1024 * 1024):
            digest.update(block)
        upload.seek(0)
        if digest.hexdigest() != expected:
            return False
        separator = "\t" if name.lower().endswith(".tsv") else ","
        try:
            header = pd.read_csv(io.BytesIO(first_line), sep=separator, nrows=0)
        except ValueError:  # an empty or unreadable header line
            return False
        columns = {str(c).lstrip("#").strip() for c in header.columns}
        return columns.issuperset(ws.state["inputs"] + ws.state["targets"])

    @app.post("/api/catalogue")
    def upload_catalogue(file: UploadFile = UPLOADED_FILE, replace: bool = False):
        """Store the training catalogue.

        The same file again keeps the split and the trained model. A different
        file clears them, so it is refused with status 428 (nothing changes)
        until the request is repeated with ``replace=true``.
        """
        require_idle()
        name = Path(file.filename or "catalogue.csv").name
        if not name.lower().endswith((".csv", ".tsv")):
            fail("Upload a .csv or .tsv file with a header row.")
        with ws.lock:
            keep = ws.state["model_loaded"] or is_current_catalogue(file.file, name)
            if not keep and not replace:
                lost = ["the data split"] if ws.state["preparation"] else []
                if ws.has_checkpoint:
                    lost.append("the trained model")
                if lost:
                    reason = (
                        f"{name} is not the same file as the catalogue this "
                        "analysis was made with."
                        if ws.state["catalogue_sha256"]
                        else f"This project does not say which catalogue it was "
                        f"made with, so {name} cannot be checked."
                    )
                    fail(f"{reason} Using it clears {' and '.join(lost)}.", 428)
            ws.store_catalogue(file.file, name)
            try:
                header = pd.read_csv(ws.catalogue_path, sep=ws.separator, nrows=5)
            except Exception as exc:
                ws.state["catalogue_name"] = None
                ws.save()
                fail(f"Could not read the file as a headered CSV/TSV table: {exc}")
            columns = [str(c).lstrip("#").strip() for c in header.columns]
            if len(set(columns)) != len(columns):
                fail("Column names must be unique after removing a leading #.")
            ws.state["columns"] = columns
            if not keep:
                # A new training catalogue invalidates splits and trained models.
                ws.state["inputs"] = [c for c in ws.state["inputs"] if c in columns]
                ws.state["targets"] = [c for c in ws.state["targets"] if c in columns]
                ws.state["row_filters"] = [
                    f for f in ws.state["row_filters"] if f["column"] in columns
                ]
                ws.state["preparation"] = None
                ws.clear_model()
                for name_ in ("quality", "correlations"):
                    ws.write_table(name_, None)
            ws.save()
        return {"ok": True, "columns": columns}

    @app.post("/api/selection")
    def set_selection(body: SelectionBody):
        require_idle()
        require_training_allowed()
        unknown = set(body.inputs + body.targets).difference(ws.state["columns"])
        if unknown:
            fail("Unknown columns: " + ", ".join(sorted(unknown)))
        if set(body.inputs) & set(body.targets):
            fail("A column cannot be both an input and a target.")
        with ws.lock:
            if (body.inputs, body.targets) != (ws.state["inputs"], ws.state["targets"]):
                ws.state["inputs"], ws.state["targets"] = body.inputs, body.targets
                ws.state["preparation"] = None
                ws.state["error_columns"] = {
                    k: v
                    for k, v in ws.state["error_columns"].items()
                    if k in body.inputs
                }
                ws.state["error_status"] = {
                    k: v
                    for k, v in ws.state.get("error_status", {}).items()
                    if k in body.inputs
                }
                ws.clear_model()
            ws.save()
        return {"ok": True}

    # -- step 2: analysis --------------------------------------------------------

    @app.post("/api/analyse")
    def analyse(body: AnalyseBody):
        require_idle()
        path = require_catalogue()
        selected = list(dict.fromkeys(ws.state["inputs"] + ws.state["targets"]))
        row_filters = [dict(f) for f in ws.state["row_filters"]]

        def work(runner):
            runner.report("Scanning the catalogue in batches...", 0.1)
            summary, sample, rows = analyze_catalogue_csv(
                path,
                separator=ws.separator,
                rows_per_batch=body.rows_per_batch,
                sample_columns=selected,
                row_filters=row_filters,
            )
            columns = [name for name in selected if name in sample.columns]
            numbers = (
                sample.loc[:, columns]
                .apply(pd.to_numeric, errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )
            correlations = (
                numbers.corr() if len(columns) >= 2 and not numbers.empty else None
            )
            with ws.lock:
                ws.write_table("quality", summary)
                ws.write_table("correlations", correlations)
                ws.state["quality_row_filters"] = row_filters
                ws.save()
            return {"rows": rows}

        return jobs.start("analyse", work)

    # -- step 2: row filters ------------------------------------------------------

    @app.post("/api/filters/preview")
    def preview_filters(body: FiltersBody):
        """Live counts for the filters as typed (nothing is saved)."""
        path = require_catalogue()
        filters = tidy_filters(body.filters)
        counts = filter_counts(path, filters)
        # Removed counts line up with the typed rows (empty rows remove 0).
        typed = []
        tidy_iter = iter(counts["removed"])
        for item in body.filters:
            empty = item.min is None and item.max is None
            typed.append(0 if empty or not item.column else next(tidy_iter))
        counts["removed"] = typed
        counts["applied"] = filters == ws.state["row_filters"]
        return counts

    @app.post("/api/filters")
    def save_filters(body: FiltersBody):
        """Apply the filters: later steps only see the rows they keep."""
        require_idle()
        require_training_allowed()
        path = require_catalogue()
        filters = tidy_filters(body.filters)
        counts = filter_counts(path, filters)
        if filters and counts["kept_rows"] == 0:
            fail("These filters remove every row. Widen or remove a filter.")
        with ws.lock:
            if filters != ws.state["row_filters"]:
                ws.state["row_filters"] = filters
                # The splits were made from other rows. The data check is
                # kept (the page marks it out of date and checks again), so
                # the table with the filter funnels stays on screen.
                ws.state["preparation"] = None
                ws.clear_model()
            ws.save()
        return {"ok": True, **counts}

    @app.get("/api/download/catalogue")
    def download_filtered_catalogue():
        """The catalogue with only the rows the applied filters keep."""
        path = require_catalogue()
        filters = [dict(f) for f in ws.state["row_filters"]]
        separator = ws.separator

        def rows():
            first = True
            for chunk in _read_chunks(path, separator=separator, rows_per_batch=50_000):
                kept = chunk[row_filter_mask(chunk, filters)]
                yield kept.to_csv(index=False, header=first, sep=separator)
                first = False

        stem = Path(ws.state["catalogue_name"] or "catalogue.csv").stem
        suffix = ".tsv" if separator == "\t" else ".csv"
        name = f"{stem}_filtered{suffix}" if filters else f"{stem}{suffix}"
        return StreamingResponse(
            rows(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )

    # -- step 3: splits and scaling ------------------------------------------------

    @app.post("/api/prepare")
    def prepare(body: PrepareBody):
        require_idle()
        require_training_allowed()
        path = require_catalogue()
        inputs, targets = ws.state["inputs"], ws.state["targets"]
        if not inputs or not targets:
            fail("Choose at least one input and one target first.")
        if body.train_percent + body.validation_percent > 100:
            fail("Training and validation shares cannot add to more than 100%.")
        stratify = (body.stratify_column or "").strip() or None
        if stratify is not None and stratify not in ws.state["columns"]:
            fail(f"Unknown stratify column: {stratify}")
        row_filters = [dict(f) for f in ws.state["row_filters"]]

        def work(runner):
            runner.report("Scanning rows and fitting training-only scaling...", 0.1)
            preparation = fit_data_preparation(
                path,
                inputs,
                targets,
                separator=ws.separator,
                rows_per_batch=body.rows_per_batch,
                batch_size=body.batch_size,
                train_fraction=body.train_percent / 100,
                validation_fraction=body.validation_percent / 100,
                random_seed=body.random_seed,
                row_filters=row_filters,
                stratify_column=stratify,
            )
            with ws.lock:
                ws.state["preparation"] = preparation.to_config_dict()
                ws.clear_model()
                ws.save()
            return {"usable_rows": preparation.usable_rows}

        return jobs.start("prepare", work)

    # -- step 4: network -----------------------------------------------------------

    @app.post("/api/network")
    def set_network(body: NetworkBody):
        require_idle()
        require_training_allowed()
        layers = [int(n) for n in body.hidden_layers]
        if not layers or any(n < 1 or n > 4096 for n in layers) or len(layers) > 10:
            fail("Use 1-10 hidden layers with 1-4096 neurons each.")
        activations = body.hidden_activations
        if activations is not None:
            activations = [a.strip().lower() for a in activations]
            if len(activations) != len(layers):
                fail("Give one activation per hidden layer.")
            unknown = set(activations).difference(SUPPORTED_ACTIVATIONS)
            if unknown:
                fail("Unsupported activations: " + ", ".join(sorted(unknown)))
        auto = body.auto_activations
        if auto is not None and len(auto) != len(layers):
            fail("Give one Auto flag per hidden layer.")
        with ws.lock:
            old = (ws.state["hidden_layers"], ws.state["hidden_activations"])
            old_auto = ws.state["auto_activations"]
            ws.state["hidden_layers"] = layers
            # Auto flags only change which steps the page asks for, so they
            # never clear the model.
            if auto is not None:
                ws.state["auto_activations"] = list(auto) if any(auto) else None
            elif layers != old[0]:
                ws.state["auto_activations"] = None
            if body.network_candidates is not None:
                ws.state["network_candidates"] = body.network_candidates
            if activations is not None:
                ws.state["hidden_activations"] = activations
            elif layers != old[0]:
                ws.state["hidden_activations"] = None
            if layers != old[0] or ws.state["auto_activations"] != old_auto:
                # A search was run for other layer sizes or other Auto layers,
                # so it no longer applies.
                ws.write_table("optimisation", None)
            if (ws.state["hidden_layers"], ws.state["hidden_activations"]) != old:
                ws.clear_model()
            ws.save()
        return {"ok": True}

    # -- settings: output, safeguards, error columns, uncertainty -----------------

    @app.get("/api/ready")
    def ready():
        """A 1x1 image the loading screen asks for until the app answers.

        It is an image because the loading screen is opened from the disk,
        where a page may load images from this address but not read data.
        """
        return Response(
            content=READY_GIF,
            media_type="image/gif",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/device")
    def get_device():
        """The device state, waiting for PyTorch to load if it has not yet."""
        return device_state()

    @app.post("/api/device")
    def set_device(body: DeviceBody):
        """Choose where to compute: auto, cpu or cuda (GPU)."""
        require_idle()
        if body.device not in DEVICE_CHOICES:
            fail("The device must be auto, cpu or cuda.")
        if body.device == "cuda" and not device_info()["gpu_available"]:
            fail(
                "No usable NVIDIA GPU was found. The GPU needs the GPU build of"
                " PyTorch (choose it when running Install_ANNzPlus.bat) and an"
                " NVIDIA driver."
            )
        ws.device = body.device
        return {"ok": True}

    @app.post("/api/settings")
    def set_settings(body: SettingsBody):
        require_idle()
        with ws.lock:
            # Output mode, sigma floor and the number of Gaussians change the
            # network itself, so a trained model no longer fits and is cleared.
            changes_network = {}
            if body.output_mode is not None:
                if body.output_mode not in OUTPUT_MODES:
                    fail("Output must be gaussian, mixture or point.")
                changes_network["output_mode"] = body.output_mode
            if body.sigma_floor is not None:
                changes_network["sigma_floor"] = body.sigma_floor
            if body.n_components is not None:
                changes_network["n_components"] = body.n_components
            current = {
                "output_mode": ws.state["output_mode"],
                "sigma_floor": ws.state["safeguards"]["sigma_floor"],
                "n_components": ws.state["n_components"],
            }
            if any(current[k] != v for k, v in changes_network.items()):
                if ws.state["model_loaded"]:
                    fail("The output of a loaded model cannot be changed.")
                if "output_mode" in changes_network:
                    ws.state["output_mode"] = changes_network["output_mode"]
                if "sigma_floor" in changes_network:
                    ws.state["safeguards"]["sigma_floor"] = changes_network[
                        "sigma_floor"
                    ]
                if "n_components" in changes_network:
                    ws.state["n_components"] = changes_network["n_components"]
                ws.clear_model()
            for key in ("mse_warmup_epochs", "beta_nll", "gradient_clip_norm"):
                value = getattr(body, key)
                if value is not None:
                    ws.state["safeguards"][key] = value
            if body.lr_scheduler is not None:
                # Only affects future training, so the model is kept.
                for key, value in body.lr_scheduler.model_dump().items():
                    if value is not None:
                        ws.state["lr_scheduler"][key] = value
            if body.error_columns is not None:
                mapping = {k: v for k, v in body.error_columns.items() if v}
                unknown = set(mapping).difference(ws.state["inputs"])
                if unknown:
                    fail("Error columns given for non-inputs: " + ", ".join(unknown))
                ws.state["error_columns"] = mapping
            if body.error_status is not None:
                unknown = set(body.error_status).difference(ws.state["inputs"])
                if unknown:
                    fail("Error status given for non-inputs: " + ", ".join(unknown))
                bad = {v for v in body.error_status.values()} - {"suggested", "confirmed"}
                if bad:
                    fail("Error status must be suggested or confirmed.")
                ws.state["error_status"] = dict(body.error_status)
            settings = ws.state["uncertainty"]
            if body.sigma_input_method is not None:
                if body.sigma_input_method not in ("jacobian", "monte_carlo"):
                    fail("sigma_input method must be jacobian or monte_carlo.")
                settings["sigma_input_method"] = body.sigma_input_method
            if body.mc_draws is not None:
                settings["mc_draws"] = body.mc_draws
            ws.save()
        return {"ok": True}

    # -- step 4 (continued): comparing candidate networks ----------------------------

    def training_options() -> dict:
        """Gaussian safeguards for train_model (point networks use none).

        beta-NLL has no mixture version, so it is 0 for mixture networks.
        """
        mode = ws.state["output_mode"]
        if mode == "point":
            return {}
        safeguards = ws.state["safeguards"]
        return {
            "mse_warmup_epochs": int(safeguards["mse_warmup_epochs"]),
            "beta_nll": 0.0 if mode == "mixture" else float(safeguards["beta_nll"]),
            "gradient_clip_norm": float(safeguards["gradient_clip_norm"]),
        }

    def scheduler_settings(
        learning_rates, min_improvement, for_search=False
    ) -> dict | None:
        """The scheduler settings for train_model, or None for constant LR.

        Fails early (before a job starts) if min_lr is above a learning rate.
        """
        settings = ws.state["lr_scheduler"]
        if not settings["enabled"] or (for_search and not settings["use_in_search"]):
            return None
        chosen = {key: settings[key] for key in ("factor", "patience", "min_lr")}
        chosen["min_improvement"] = min_improvement
        try:
            for rate in learning_rates:
                normalise_lr_scheduler(chosen, rate)
        except ValueError as exc:
            fail(str(exc))
        return chosen

    def require_structure() -> NetworkStructure:
        try:
            return NetworkStructure(
                tuple(ws.state["inputs"]),
                tuple(ws.state["targets"]),
                tuple(ws.state["hidden_layers"]),
            )
        except ValueError as exc:
            fail(str(exc))

    def learning_rate_text(event, separator="; "):
        """The learning rate used in this epoch, for the progress message."""
        rate = event.get("learning_rate")
        return f"{separator}learning rate {rate:.3g}" if rate is not None else ""

    def report_epoch(runner, total_steps, live=None):
        """A progress callback that counts epochs across members or models.

        ``live`` (training jobs) also collects the figures for the live chart.
        """
        done = {"steps": 0}

        def on_epoch(event):
            done["steps"] += 1
            if live is not None:
                live.add_epoch(event)
            prefix = ""
            if "member" in event:
                prefix = f"Member {event['member']}/{event['committee_size']} - "
            elif "model" in event:
                prefix = f"{event['model'].capitalize()} network - "
            loss = event["validation_loss"]
            phase = (
                " (MSE warm-start)" if event.get("loss_type") == "mse_warmup" else ""
            )
            runner.report(
                f"{prefix}epoch {event['epoch']}{phase}: training loss "
                f"{event['training_loss']:.6g}; validation loss "
                + (f"{loss:.6g}" if loss is not None else "n/a")
                + learning_rate_text(event)
                + f" ({event['device']}, {DATA_PLACES[event['data_location']]})",
                done["steps"] / total_steps if live is None else live.fraction,
            )

        return on_epoch

    def candidate_identity(preparation) -> dict:
        """What saved candidate results depend on, besides the search settings
        that run_candidate_search adds itself: the exact catalogue and the
        split and scaling made from it."""
        config = preparation.to_config_dict()
        # The split check is a report, not a setting.
        config.pop("split_check", None)
        return {
            "catalogue_sha256": ws.state["catalogue_sha256"],
            "preparation": config,
        }

    @app.post("/api/optimise")
    def optimise(body: OptimiseBody):
        require_idle()
        require_training_allowed()
        path = require_catalogue()
        preparation = require_preparation()
        structure = require_structure()
        if body.candidates:
            candidates = [c.model_dump() for c in body.candidates]
        elif body.activation_choices is not None:
            if len(body.activation_choices) != len(structure.hidden_layers):
                fail("Choose activations for every hidden layer.")
            candidates = [
                {
                    "hidden_layers": list(structure.hidden_layers),
                    "activations": body.activation_choices,
                }
            ]
        else:
            fail("Add at least one candidate network.")
        for number, candidate in enumerate(candidates, start=1):
            layers = candidate["hidden_layers"]
            if not layers or len(layers) > 10 or any(n < 1 or n > 4096 for n in layers):
                fail(
                    f"Candidate {number}: use 1-10 hidden layers with 1-4096 neurons each."
                )
            if len(candidate["activations"]) != len(layers):
                fail(f"Candidate {number}: choose activations for every hidden layer.")
            names = [
                a.strip().lower()
                for options in candidate["activations"]
                for a in options
            ]
            unknown = set(names).difference(SUPPORTED_ACTIVATIONS)
            if unknown:
                fail("Unsupported activations: " + ", ".join(sorted(unknown)))
            candidate["activations"] = [
                [a.strip().lower() for a in options]
                for options in candidate["activations"]
            ]
        try:
            plan_size = len(plan_candidate_search(candidates, body.learning_rates))
        except ValueError as exc:
            fail(str(exc))
        if plan_size > MAX_SEARCH_CANDIDATES:
            fail(
                f"{plan_size} networks planned; the maximum is {MAX_SEARCH_CANDIDATES}."
            )
        output_mode = ws.state["output_mode"]
        sigma_floor = ws.state["safeguards"]["sigma_floor"]
        n_components = ws.state["n_components"]
        search_scheduler = scheduler_settings(
            body.learning_rates, body.min_improvement, for_search=True
        )
        identity = candidate_identity(preparation)
        if body.network_candidates is not None:
            with ws.lock:
                ws.state["network_candidates"] = body.network_candidates
                ws.save()

        def work(runner):
            def describe(layers, activations):
                return (
                    "-".join(str(n) for n in layers) + f" ({' / '.join(activations)})"
                )

            def on_plan(networks, groups, saved):
                runner.live = CandidateProgress(
                    [
                        f"{describe(layers, activations)}, learning rate {rate:g}"
                        for layers, activations, rate in networks
                    ],
                    body.max_epochs,
                    groups=[[index + 1 for index in group] for group in groups],
                    saved={index + 1: result for index, result in saved.items()},
                    can_stop_early=bool(body.patience),
                    patience=body.patience or None,
                    min_improvement=body.min_improvement,
                    after_min_lr=search_scheduler is not None,
                )

            def on_candidate(index, total, layers, activations, rate, from_saved):
                runner.report(
                    f"Candidate {index + 1}/{total}: {describe(layers, activations)}, "
                    f"learning rate {rate:g}"
                    + (" - using the saved result" if from_saved else " - training"),
                )
                if from_saved:
                    settled.add(index + 1)

            settled = set()  # networks with a result
            lowest = {}

            def on_epoch(event):
                runner.live.add_epoch(event)
                number, group = event["candidate"], event["group"]
                loss = event["validation_loss"]
                if loss is not None:
                    lowest[number] = min(loss, lowest.get(number, loss))
                waiting = [n for n in group if n not in settled]
                if event["last"]:
                    settled.add(number)
                if number != waiting[-1]:
                    return  # one message per epoch, after its last network
                if len(group) == 1:
                    text = (
                        f"Candidate {number}/{event['candidates']} - "
                        f"epoch {event['epoch']}"
                        + (f" - validation loss {loss:.6g}" if loss is not None else "")
                        + learning_rate_text(event, separator=" - ")
                    )
                else:
                    text = (
                        f"{len(group)} of {event['candidates']} candidates at the same "
                        f"time - epoch {event['epoch']} - {len(set(group) - settled)} still training"
                    )
                    if lowest:
                        best = min(lowest, key=lowest.get)
                        text += (
                            f" - lowest validation loss {lowest[best]:.6g} "
                            f"(candidate {best})"
                        )
                runner.report(text, runner.live.fraction)

            search = run_candidate_search(
                path,
                structure.input_columns,
                structure.target_columns,
                preparation,
                candidates=candidates,
                learning_rates=body.learning_rates,
                output_mode=output_mode,
                sigma_floor=sigma_floor,
                n_components=n_components,
                max_epochs=body.max_epochs,
                patience=body.patience,
                separator=ws.separator,
                device=run_device(),
                on_plan=on_plan,
                on_candidate=on_candidate,
                on_epoch=on_epoch,
                lr_scheduler=search_scheduler,
                use_lr_scheduler=search_scheduler is not None,
                results_folder=ws.candidates_folder,
                identity=identity,
                early_stopping_min_improvement=body.min_improvement,
                **training_options(),
            )
            with ws.lock:
                # The winner becomes the network; Train then trains it fully.
                # No search network is kept as the model (a saved result has
                # no weights), so the model is cleared.
                ws.state["hidden_layers"] = list(search["hidden_layers"])
                ws.state["hidden_activations"] = list(search["hidden_activations"])
                ws.state["auto_activations"] = None
                ws.clear_model()
                ws.write_table("optimisation", search["results"])
                ws.state["training_config"] = {
                    "learning_rate": search["learning_rate"],
                    "device": run_device(),
                    "optimisation": search["config"],
                    "lr_scheduler": search["config"]["lr_scheduler"],
                }
                ws.save()
            return {
                "best_validation_loss": search["best_validation_loss"],
                "hidden_layers": list(search["hidden_layers"]),
                "activations": list(search["hidden_activations"]),
                "learning_rate": search["learning_rate"],
                "reused": search["reused"],
                "trained": search["trained"],
            }

        return jobs.start("optimise", work)

    # -- step 6: training -------------------------------------------------------------

    def training_identity(preparation, architecture) -> dict:
        """What a saved run was trained on; it can resume on nothing else."""
        identity = {
            **candidate_identity(preparation),
            "architecture": architecture.to_config_dict(),
        }
        return json.loads(json.dumps(identity))  # as it reads back from a file

    def changed_since(details: dict) -> list:
        """Which parts of the analysis differ from those of a saved run."""
        saved = details["identity"]
        preparation = ws.preparation
        architecture = ws.architecture()
        if ws.catalogue_path is None or (
            saved["catalogue_sha256"] != ws.state["catalogue_sha256"]
        ):
            return ["the catalogue"]
        if architecture is None:
            return ["the variables"]
        if preparation is None:
            return ["the data split"]
        now = training_identity(preparation, architecture)
        names = {"preparation": "the data split", "architecture": "the network"}
        return [name for key, name in names.items() if saved[key] != now[key]]

    def unfinished_training() -> dict | None:
        """The saved run for the page: how far it is and whether it can resume."""
        job = jobs.snapshot()
        if job and job["status"] == "running" and job["kind"] == "train":
            return None  # it is running right now
        try:
            details = autosave.read_details()
            if details is None:
                return None
            settings = details["settings"]
            changed = changed_since(details)
            problem = None
            if changed:
                problem = (
                    f"{' and '.join(changed)} changed after it was saved. "
                    "Change it back to resume, or discard the unfinished training."
                )
                problem = problem[0].upper() + problem[1:]
            return {
                **details["progress"],
                "saved_at": details["saved_at"],
                "problem": problem,
                # For the fields of the Train step, as training_config names them.
                "training_config": {
                    "committee_size": settings["members"],
                    "additional_epochs": settings["epochs"],
                    "learning_rate": settings["learning_rate"],
                    "early_stopping_patience": settings["patience"] or 0,
                    # Runs saved by older versions go on without a minimum.
                    "early_stopping_min_improvement": settings.get(
                        "min_improvement", 0.0
                    ),
                    "defaults_version": TRAINING_DEFAULTS_VERSION,
                },
                "input_noise": bool(settings["noise"]),
            }
        except (ValueError, KeyError, TypeError) as exc:
            reason = str(exc) if isinstance(exc, ValueError) else "It cannot be read."
            return {"problem": f"{reason} Discard it and train again."}

    @app.post("/api/train/discard")
    def discard_training():
        """Forget the unfinished run (the trained model, if any, stays)."""
        require_idle()
        autosave.discard()
        return {"ok": True}

    @app.post("/api/train/resume")
    def resume_training():
        """Go on with the unfinished run, with the settings it started with."""
        require_idle()
        require_training_allowed()
        found = unfinished_training()
        if found is None:
            fail("There is no unfinished training to resume.")
        if found["problem"]:
            fail(found["problem"])
        try:
            details, state, live = autosave.load()
        except ValueError as exc:
            fail(str(exc))
        return start_training(details["settings"], state, live)

    @app.post("/api/train")
    def train(body: TrainBody):
        require_idle()
        require_training_allowed()
        require_catalogue()
        preparation = require_preparation()
        architecture = require_architecture()
        gaussian = architecture.is_probabilistic  # Gaussian or mixture
        # Gaussian and mixture: always a modern committee, even with 1 member.
        # Point: one member = a single network (can continue training); more
        # members = the legacy ANNzPlus committee.
        mode = "modern" if gaussian else ("single" if body.members == 1 else "legacy")
        noise = dict(ws.state["error_columns"]) if body.input_noise else {}
        if body.input_noise and not gaussian:
            fail("Training-input noise is used with Gaussian or mixture output only.")
        if body.input_noise and not noise:
            fail("Map at least one error column before using training noise.")
        options = training_options()
        scheduler = scheduler_settings(
            [body.learning_rate], body.early_stopping_min_improvement
        )
        has_validation = preparation.validation_fraction > 0
        patience = body.early_stopping_patience or None
        start_notes = []
        if patience is not None and not has_validation:
            patience = None
            start_notes.append(
                "Early stopping switched off: it watches the validation loss, and "
                "this split has no validation rows. Every epoch was run."
            )
        autosave.discard()  # a new run takes the place of an unfinished one
        return start_training(
            {
                "mode": mode,
                "members": body.members,
                "epochs": body.epochs,
                "learning_rate": body.learning_rate,
                "noise": noise,
                "options": options,
                "scheduler": scheduler,
                "patience": patience,
                "min_improvement": body.early_stopping_min_improvement,
                # With the scheduler, early stopping starts counting at its
                # minimum learning rate. Runs saved by older versions lack this
                # and go on counting from the start.
                "after_min_lr": scheduler is not None,
                "start_notes": start_notes,
            }
        )

    def start_training(settings: dict, saved_state=None, saved_live=None):
        """Start the training job, from the beginning or from a saved run.

        Everything that shapes the run is in ``settings``, which is saved with
        the run, so changes made on the page meanwhile do not affect it.
        """
        path = require_catalogue()
        preparation = require_preparation()
        architecture = require_architecture()
        identity = training_identity(preparation, architecture)
        mode = settings["mode"]
        members, epochs = settings["members"], settings["epochs"]
        learning_rate = settings["learning_rate"]
        noise, options = settings["noise"], settings["options"]
        scheduler, patience = settings["scheduler"], settings["patience"]
        min_improvement = settings.get("min_improvement", 0.0)
        after_min_lr = settings.get("after_min_lr", False)

        def work(runner):
            try:
                return run(runner)
            except JobCancelled:
                autosave.discard()  # Stop means: keep nothing from this run
                raise

        def run(runner):
            live = TrainingProgress(
                members,
                epochs,
                can_stop_early=patience is not None,
                patience=patience,
                min_improvement=min_improvement,
                after_min_lr=after_min_lr,
                together=mode != "single" and trains_together(members, saved_state),
            )
            if saved_live:
                live.restore(saved_live)
                runner.report("Resuming the saved training...", live.fraction)
            runner.live = live
            on_epoch = report_epoch(runner, epochs * members, live)
            autosave.start()
            finished = {"networks": len(saved_state["finished"]) if saved_state else 0}

            def on_run_state(state):
                """Save the run when it is time to, and end it after Pause."""
                if mode == "single":
                    state = {"finished": [], "current": state}
                pausing = runner.pausing
                one_more = len(state["finished"]) > finished["networks"]
                finished["networks"] = len(state["finished"])
                if not (pausing or autosave.due or one_more):
                    return
                details = {
                    "identity": identity,
                    "settings": settings,
                    "progress": live.progress(),
                }
                try:
                    autosave.save(details, state, live.export())
                except OSError as exc:
                    # Training goes on; the pop-up shows that saving failed.
                    live.mark_saved(error=str(exc))
                    if pausing:
                        runner.forget_pause()
                    return
                live.mark_saved()
                if pausing:
                    raise JobPaused()

            if mode == "single":
                result = train_model(
                    path,
                    architecture,
                    preparation,
                    epochs=epochs,
                    learning_rate=learning_rate,
                    checkpoint_bytes=ws.checkpoint
                    if training_mode_from_config(ws.state["training_config"])
                    == "single"
                    else None,
                    separator=ws.separator,
                    device=run_device(),
                    on_epoch=on_epoch,
                    lr_scheduler=scheduler,
                    early_stopping_patience=patience,
                    early_stopping_min_improvement=min_improvement,
                    early_stopping_after_min_lr=after_min_lr,
                    on_run_state=on_run_state,
                    resume_state=saved_state["current"] if saved_state else None,
                )
            else:
                result = train_committee(
                    path,
                    architecture,
                    preparation,
                    committee_size=members,
                    epochs=epochs,
                    learning_rate=learning_rate,
                    separator=ws.separator,
                    device=run_device(),
                    on_epoch=on_epoch,
                    committee_type=mode,
                    input_noise_columns=noise or None,
                    lr_scheduler=scheduler,
                    early_stopping_patience=patience,
                    early_stopping_min_improvement=min_improvement,
                    early_stopping_after_min_lr=after_min_lr,
                    on_run_state=on_run_state,
                    resume_state=saved_state,
                    **options,
                )
            with ws.lock:
                ws.checkpoint = result["checkpoint_bytes"]
                ws.write_table("history", result["history"])
                ws.write_table("evaluation", None)
                ws.state["density_examples"] = []
                ws.state["prediction_summary"] = None
                ws.state["training_config"] = {
                    **ws.state["training_config"],
                    "learning_rate": learning_rate,
                    "device": run_device(),
                    "additional_epochs": epochs,
                    "early_stopping_patience": patience,
                    "early_stopping_min_improvement": min_improvement,
                    "early_stopping_after_min_lr": after_min_lr,
                    "defaults_version": TRAINING_DEFAULTS_VERSION,
                    "committee_size": members,
                    "committee_enabled": mode != "single",
                    "committee_type": mode if mode != "single" else None,
                    "output_mode": architecture.output_mode,
                    "input_noise_columns": noise,
                    # The scheduler is switched off without a validation split.
                    "lr_scheduler": scheduler
                    if preparation.validation_fraction > 0
                    else None,
                    "safeguards": {
                        "sigma_floor": architecture.sigma_floor,
                        **options,
                    }
                    if architecture.is_probabilistic
                    else None,
                    "committee_members": result["members"].to_dict("records")
                    if mode != "single"
                    else None,
                }
                ws.state["training_notes"] = settings["start_notes"] + list(
                    result.get("training_notes", [])
                )
                ws.save()
            # The finished model is saved, so the unfinished run is not needed.
            # If the file cannot be removed now, resuming it ends at once.
            with contextlib.suppress(OSError):
                autosave.discard()
            if mode == "single":
                best_epochs = [result["best_epoch"]]
                stopped_early = bool(result.get("stopped_early"))
            else:
                table = result["members"]
                best_epochs = [int(e) for e in table["best_epoch"]]
                stopped_early = bool((table["completed_epoch"] < epochs).any())
            return {
                "completed_epoch": result["completed_epoch"],
                "device": result["device"],
                "data_place": DATA_PLACES.get(result.get("data_location")),
                "best_epochs": best_epochs,
                "stopped_early": stopped_early,
            }

        return jobs.start("train", work)

    # -- step 7: health check (point baseline vs Gaussian) ------------------------------

    @app.post("/api/compare")
    def compare(body: CompareBody):
        require_idle()
        require_training_allowed()
        path = require_catalogue()
        preparation = require_preparation()
        structure = require_structure()
        architecture = require_architecture()
        if body.split not in ("train", "validation", "test"):
            fail("Split must be train, validation or test.")
        safeguards = ws.state["safeguards"]

        def work(runner):
            report = compare_point_and_gaussian(
                path,
                structure,
                preparation,
                hidden_activations=architecture.hidden_activations,
                epochs=body.epochs,
                learning_rate=body.learning_rate,
                early_stopping_patience=body.patience,
                seed=preparation.random_seed,
                split=body.split,
                sigma_floor=safeguards["sigma_floor"],
                mse_warmup_epochs=int(safeguards["mse_warmup_epochs"]),
                beta_nll=float(safeguards["beta_nll"]),
                gradient_clip_norm=float(safeguards["gradient_clip_norm"]),
                separator=ws.separator,
                device=run_device(),
                on_epoch=report_epoch(runner, body.epochs * 2),
            )
            with ws.lock:
                ws.write_table("comparison", report["table"])
                ws.state["comparison_warnings"] = report["warnings"]
                ws.save()
            return {"warnings": len(report["warnings"])}

        return jobs.start("compare", work)

    # -- step 7: evaluation -----------------------------------------------------------

    @app.post("/api/evaluate")
    def evaluate(body: EvaluateBody):
        require_idle()
        require_training_allowed()
        if body.split not in ("train", "validation", "test"):
            fail("Split must be train, validation or test.")
        path = require_catalogue()
        preparation = require_preparation()
        if not preparation.rows_by_split.get(body.split):
            fail(
                f"The {body.split} split has no rows. In the Split step, keep "
                "train % + validation % below 100 so some rows are left for testing."
            )
        architecture = require_architecture()
        checkpoint = require_model()
        mode = training_mode_from_config(ws.state["training_config"])

        def work(runner):
            runner.report(f"Evaluating on the {body.split} split...", 0.1)
            common = dict(
                split=body.split, separator=ws.separator, device=run_device()
            )
            source = (path, architecture, preparation, checkpoint)
            if mode == "modern":
                report = evaluate_modern_committee(
                    *source,
                    error_columns=ws.state["error_columns"],
                    **common,
                    **uncertainty_options(),
                )
            elif mode == "legacy":
                report = evaluate_committee(*source, **common)
            else:
                report = evaluate_model(*source, **common)
            with ws.lock:
                ws.write_table("evaluation", report)
                ws.state["density_examples"] = clean_json(
                    report.attrs.get("density_examples", [])
                )
                ws.save()
            return {"rows": int(report["rows"].iloc[0])}

        return jobs.start("evaluate", work)

    # -- step 8: prediction -------------------------------------------------------------

    @app.post("/api/predict")
    def predict(
        file: UploadFile = UPLOADED_FILE, save_pdf: bool = True, index_column: str = ""
    ):
        require_idle()
        preparation = require_preparation()
        architecture = require_architecture()
        checkpoint = require_model()
        name = Path(file.filename or "catalogue.csv").name
        if not name.lower().endswith((".csv", ".tsv")):
            fail("Upload a .csv or .tsv file with a header row.")
        folder = ws.predictions_folder
        fingerprint = ws.model_fingerprint
        handle_number, upload_name = tempfile.mkstemp(
            dir=folder, prefix="input_", suffix=Path(name).suffix
        )
        upload = Path(upload_name)
        # mkstemp opens the file; write through that handle so Windows can
        # delete the file afterwards.
        with os.fdopen(handle_number, "wb") as handle:
            while block := file.file.read(1024 * 1024):
                handle.write(block)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = folder / f"predictions_{stamp}.csv"
        # Mixture models can also save the whole curve of every object.
        mixture = architecture.is_mixture
        pdf = folder / f"pdf_{stamp}.csv" if mixture and save_pdf else None
        separator = "\t" if name.lower().endswith(".tsv") else ","
        mode = training_mode_from_config(ws.state["training_config"])
        errors = dict(ws.state["error_columns"])

        def work(runner):
            runner.report("Writing predictions...", 0.1)
            common = dict(
                error_columns=errors,
                index_column=index_column,
                separator=separator,
                device=run_device(),
            )
            target = (upload, output, architecture, preparation, checkpoint)
            try:
                if mode == "modern":
                    result = write_modern_predictions_csv(
                        *target, **common, **uncertainty_options(), pdf_path=pdf
                    )
                elif mode == "legacy":
                    result = write_committee_predictions_csv(*target, **common)
                else:
                    result = write_predictions_csv(*target, **common)
            finally:
                upload.unlink(missing_ok=True)
            ws.record_predictions([output.name], fingerprint)
            examples = result.pop("density_examples", [])
            if mixture:
                with ws.lock:
                    ws.state["prediction_summary"] = clean_json(
                        {
                            "file": output.name,
                            "pdf_file": pdf.name if pdf else None,
                            "catalogue": name,
                            "rows": result["predicted_rows"],
                            "multi_peak_rows": result["multi_peak_rows"],
                            "examples": examples,
                            "index_column": result.get("index_column"),
                        }
                    )
                    ws.save()
            return {**result, "file": output.name}

        return jobs.start("predict", work)

    def prediction_file(name: str) -> Path:
        path = ws.predictions_folder / Path(name).name
        if not path.name.startswith(("predictions_", "pdf_")) or not path.exists():
            fail("Prediction file not found.", 404)
        return path

    @app.get("/api/predictions/pdf")
    def prediction_pdf(file: str, row: str = Query(..., min_length=1)):
        """The curves (one per target) of one object of a PDF file.

        row is its catalogue row, or its index if an index column was chosen.
        """
        path = prediction_file(file)
        if not path.name.startswith("pdf_"):
            fail("This is not a PDF file.")
        curves = read_pdf_row(path, row)
        if curves is None:
            fail(
                f"{row} is not in this prediction: it is not in the catalogue, or "
                "was skipped because an input is missing.",
                404,
            )
        return clean_json(curves)

    @app.post("/api/pdf-curves")
    def pdf_curves(body: PdfRowBody):
        """The curves of one line of any PDF file, for the PDF graph viewer.

        The viewer reads the file in the browser and sends only the line it
        shows, so files from elsewhere work too and nothing is stored.
        """
        try:
            return clean_json(pdf_row_curves(body.header, body.line))
        except ValueError as error:
            fail(str(error))

    @app.get("/api/download/predictions/{name}")
    def download_predictions(name: str):
        path = prediction_file(name)
        return FileResponse(path, filename=path.name, media_type="text/csv")

    # -- step 9: saving and opening --------------------------------------------------------

    def saved_training_config() -> dict:
        settings = uncertainty_options()
        preparation = require_preparation()
        return {
            **ws.state["training_config"],
            "prediction_error_columns": ws.state["error_columns"],
            "sigma_input_method": settings["sigma_input_method"],
            "mc_draws": settings["mc_draws"],
            "include_sigma_input_in_total": settings["include_sigma_input"],
            "chunk_rows": preparation.rows_per_batch,
            "training_batch_size": preparation.batch_size,
            "random_seed": preparation.random_seed,
            "train_fraction": preparation.train_fraction,
            "validation_fraction": preparation.validation_fraction,
            "test_fraction": preparation.test_fraction,
            # The scheduler choices in the form (lr_scheduler above is the
            # setting actually used for the saved model, or None).
            "lr_scheduler_settings": dict(ws.state["lr_scheduler"]),
            **data_settings(),
        }

    def data_settings() -> dict:
        """Data-step choices kept in project ZIPs (5.9.0): the row filters."""
        return {
            "row_filters": [dict(f) for f in ws.state["row_filters"]],
        }

    @app.get("/api/download/model")
    def download_model():
        checkpoint = require_model()
        architecture = require_architecture()
        preparation = require_preparation()
        config = saved_training_config()
        blob = create_model_bundle(
            architecture.to_export_config_dict(),
            preparation.to_config_dict(),
            checkpoint,
            training_config=clean_json(config),
            training_history=ws.read_table("history"),
            optimisation_results=ws.read_table("optimisation"),
            evaluation_report=ws.read_table("evaluation"),
            source_data_sha256=ws.state["catalogue_sha256"],
            bundle_metadata={
                "uncertainty_method": {
                    "modern": "Modern committee: sigma_model, sigma_learned and "
                    "sigma_input (Jacobian or Monte Carlo)",
                    "legacy": "ANNzPlus legacy committee Jacobian and scatter propagation",
                    "single": "Single-network Jacobian input-error propagation",
                }[training_mode_from_config(config)],
                "input_error_assumption": "Independent input errors",
                "created_by": "ANNzPlus Python web app",
            },
        )
        return Response(
            blob,
            media_type="application/zip",
            headers={
                "Content-Disposition": 'attachment; filename="annzplus_trained_model.annzmodel"'
            },
        )

    def matching_candidate_files() -> dict[str, bytes] | None:
        """Saved candidate results made from this catalogue (others are kept
        on disk but left out of the project)."""
        sha = ws.state["catalogue_sha256"]
        found = {}
        for item in ws.candidate_files():
            try:
                data = json.loads(item.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if sha and (data.get("identity") or {}).get("catalogue_sha256") == sha:
                found[item.name] = item.read_bytes()
        return found or None

    @app.get("/api/download/project")
    def download_project(include_data: bool = True, settings_only: bool = False):
        # settings_only is kept for scripts; the page no longer offers it
        # (a project ZIP without the catalogue does the same job).
        architecture = require_architecture()
        preparation = ws.preparation
        path = ws.catalogue_path
        data = (
            path.read_bytes() if (path and include_data and not settings_only) else None
        )
        blob = create_project_zip(
            architecture.to_export_config_dict(),
            data_preparation_config=preparation.to_config_dict()
            if preparation
            else None,
            data_source_name=ws.state["catalogue_name"]
            or ws.state["missing_catalogue_name"],
            data_source_bytes=data,
            data_source_sha256=ws.state["catalogue_sha256"],
            quality_summary=None if settings_only else ws.read_table("quality"),
            sample_correlations=None
            if settings_only
            else ws.read_table("correlations"),
            checkpoint_bytes=ws.checkpoint,
            training_history=ws.read_table("history"),
            training_config=clean_json(
                saved_training_config()
                if preparation
                else {**ws.state["training_config"], **data_settings()}
            ),
            optimisation_results=ws.read_table("optimisation"),
            candidate_results=None if settings_only else matching_candidate_files(),
        )
        filename = (
            "annzplus_settings.zip" if settings_only else "galaxy_analysis_project.zip"
        )
        return Response(
            blob,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/download/architecture")
    def download_architecture():
        architecture = require_architecture()
        return Response(
            json.dumps(architecture.to_export_config_dict(), indent=2),
            media_type="application/json",
            headers={
                "Content-Disposition": 'attachment; filename="architecture_config.json"'
            },
        )

    def restore_common(architecture: dict, training_config: dict) -> None:
        """Copy saved architecture and settings into the workspace state."""
        ws.state["inputs"] = list(architecture["input_columns"])
        ws.state["targets"] = list(architecture["target_columns"])
        ws.state["hidden_layers"] = [int(n) for n in architecture["hidden_layers"]]
        ws.state["hidden_activations"] = list(architecture["hidden_activations"])
        ws.state["training_config"] = training_config
        restored = Architecture.from_config_dict(architecture)
        ws.state["output_mode"] = restored.output_mode
        ws.state["n_components"] = restored.n_components
        ws.state["safeguards"]["sigma_floor"] = restored.sigma_floor
        for key, value in (training_config.get("safeguards") or {}).items():
            if key in ws.state["safeguards"] and value is not None:
                ws.state["safeguards"][key] = value
        saved_scheduler = training_config.get("lr_scheduler_settings") or {}
        for key, value in saved_scheduler.items():
            if key in ws.state["lr_scheduler"] and value is not None:
                ws.state["lr_scheduler"][key] = value
        ws.state["error_columns"] = dict(
            training_config.get("prediction_error_columns") or {}
        )
        # Columns saved in a project count as confirmed choices.
        ws.state["error_status"] = {}
        ws.state["uncertainty"] = {
            "sigma_input_method": training_config.get("sigma_input_method", "jacobian"),
            "mc_draws": int(training_config.get("mc_draws", 100)),
        }
        try:
            ws.state["row_filters"] = [
                dict(f)
                for f in normalise_row_filters(training_config.get("row_filters") or [])
            ]
        except (ValueError, TypeError, AttributeError):
            ws.state["row_filters"] = []

    @app.post("/api/open/project")
    def open_project(file: UploadFile = UPLOADED_FILE):
        require_idle()
        try:
            project = open_project_zip(file.file.read())
        except (ValueError, KeyError, TypeError) as exc:
            fail(f"Could not open project: {exc}")
        with ws.lock:
            ws.reset()
            if project.data_source_bytes is not None:
                ws.store_catalogue(
                    io.BytesIO(project.data_source_bytes),
                    project.data_source_name or "galaxies.csv",
                )
                header = pd.read_csv(ws.catalogue_path, sep=ws.separator, nrows=5)
                ws.state["columns"] = [
                    str(c).lstrip("#").strip() for c in header.columns
                ]
            else:
                # Remember which file belongs to this project, so that
                # uploading it keeps the split and the trained model.
                ws.state["catalogue_sha256"] = project.data_source_sha256
                ws.state["missing_catalogue_name"] = project.data_source_name
            restore_common(project.architecture, project.training_config or {})
            ws.state["preparation"] = project.data_preparation
            ws.checkpoint = project.checkpoint_bytes
            ws.write_table("history", project.training_history)
            ws.write_table("optimisation", project.optimisation_results)
            ws.write_table("quality", project.quality_summary)
            ws.write_table("correlations", project.sample_correlations)
            # Saved candidate results join the candidates folder; files
            # already there are kept as they are.
            for name, content in (project.candidate_results or {}).items():
                target = ws.candidates_folder / name
                if not target.exists():
                    ws.candidates_folder.mkdir(exist_ok=True)
                    target.write_bytes(content)
            ws.save()
        message = "Project opened."
        if project.data_source_bytes is None:
            named = f" ({project.data_source_name})" if project.data_source_name else ""
            message += (
                f" It has no catalogue inside: upload the same catalogue file{named}"
                " to keep its split and trained model."
            )
        return {"ok": True, "message": message}

    @app.post("/api/open/model")
    def open_model(file: UploadFile = UPLOADED_FILE):
        require_idle()
        try:
            bundle = open_model_bundle(file.file.read())
        except (ValueError, KeyError, TypeError) as exc:
            fail(f"Could not load trained model: {exc}")
        with ws.lock:
            ws.reset()
            restore_common(bundle.architecture, bundle.training_config)
            ws.state["preparation"] = bundle.data_preparation
            ws.state["model_loaded"] = True
            ws.checkpoint = bundle.checkpoint_bytes
            ws.write_table("history", bundle.training_history)
            ws.write_table("evaluation", bundle.evaluation_report)
            ws.save()
        return {
            "ok": True,
            "message": "Trained model loaded. Upload a catalogue in the Predict "
            "step to predict.",
        }

    # -- the page itself -------------------------------------------------------------------

    app.mount("/", PageFiles(directory=STATIC_FOLDER, html=True), name="static")
    return app
