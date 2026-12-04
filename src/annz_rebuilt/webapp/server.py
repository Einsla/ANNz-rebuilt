"""Local web server: the HTML page talks to the ML code through these URLs.

Every ``/api/...`` function below is a small adapter: it reads the request,
calls the same ``annz_rebuilt`` functions the Streamlit app uses, stores the
result in the Workspace, and answers with JSON. Slow steps run as background
jobs (see jobs.py). The server only listens on 127.0.0.1, so nothing is
reachable from other computers.
"""

from __future__ import annotations

import io
import json
import math
import os
import tempfile
from datetime import datetime
from pathlib import Path

# pydantic needs typing.Optional/List on Python 3.9 (no `X | None` there).
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import __version__
from ..architecture import SUPPORTED_ACTIVATIONS, NetworkStructure
from ..committee import (
    evaluate_committee,
    evaluate_modern_committee,
    train_committee,
    write_committee_predictions_csv,
    write_modern_predictions_csv,
)
from ..data_analysis import analyze_catalogue_csv
from ..data_preparation import fit_data_preparation
from ..model_bundle import create_model_bundle, open_model_bundle
from ..neural_network import evaluate_model, train_model, write_predictions_csv
from ..optimisation import MAX_SEARCH_CANDIDATES, run_activation_search
from ..project import create_project_zip, open_project_zip
from .jobs import JobRunner
from .workspace import TABLE_FILES, Workspace, training_mode_from_config

STATIC_FOLDER = Path(__file__).parent / "static"
DEVICE = "auto"  # CUDA when available, otherwise CPU.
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
    train_percent: int = Field(70, ge=50, le=90)
    validation_percent: int = Field(15, ge=0, le=40)
    random_seed: int = Field(42, ge=0)
    rows_per_batch: int = Field(50_000, ge=1_000, le=1_000_000)
    batch_size: int = Field(512, ge=1, le=65_536)


class AnalyseBody(BaseModel):
    rows_per_batch: int = Field(50_000, ge=1_000, le=1_000_000)


class NetworkBody(BaseModel):
    hidden_layers: List[int]
    hidden_activations: Optional[List[str]] = None


class SettingsBody(BaseModel):
    training_mode: Optional[str] = None
    error_columns: Optional[Dict[str, str]] = None
    sigma_input_method: Optional[str] = None
    mc_draws: Optional[int] = Field(None, ge=2, le=10_000)
    include_sigma_input: Optional[bool] = None


class OptimiseBody(BaseModel):
    optimizer: str = "adam"
    activation_choices: List[List[str]]
    learning_rates: List[float] = [0.0003, 0.001]
    max_epochs: int = Field(80, ge=1, le=1000)
    patience: Optional[int] = Field(10, ge=1, le=200)


class TrainBody(BaseModel):
    epochs: int = Field(10, ge=1, le=5000)
    learning_rate: float = Field(0.001, gt=0, le=1)
    optimizer: str = "adam"
    committee_size: int = Field(5, ge=1, le=20)
    input_noise: bool = False


class EvaluateBody(BaseModel):
    split: str = "test"


# ---------------------------------------------------------------------------
# The application
# ---------------------------------------------------------------------------


def create_app(workspace_folder: str | Path) -> FastAPI:
    """Build the web app around one workspace folder."""
    app = FastAPI(title="ANNzPlus Python", version=__version__)
    ws = Workspace(workspace_folder)
    jobs = JobRunner()
    app.state.workspace = ws
    app.state.jobs = jobs

    def require_idle():
        if jobs.busy:
            fail("A task is still running. Wait for it or press Stop.", 409)

    def require_catalogue() -> Path:
        path = ws.catalogue_path
        if path is None:
            fail("Upload a galaxy catalogue first.")
        return path

    def require_preparation():
        preparation = ws.preparation
        if preparation is None:
            fail("Prepare the data splits first (step 3).")
        return preparation

    def require_architecture():
        architecture = ws.architecture()
        if architecture is None:
            fail("Choose inputs, targets and a valid network first.")
        return architecture

    def require_model() -> bytes:
        checkpoint = ws.checkpoint
        if checkpoint is None:
            fail("Train a model (step 6) or load a saved model first.")
        return checkpoint

    def require_training_allowed():
        if ws.state["model_loaded"]:
            fail(
                "A saved model is loaded for prediction only. Press 'Start a new "
                "analysis' to train."
            )

    def uncertainty_options() -> dict:
        settings = ws.state["uncertainty"]
        return {
            "sigma_input_method": settings["sigma_input_method"],
            "mc_draws": int(settings["mc_draws"]),
            "include_sigma_input": bool(settings["include_sigma_input"]),
        }

    # -- reading the current state -------------------------------------------

    @app.get("/api/state")
    def get_state():
        preview = None
        path = ws.catalogue_path
        if path is not None:
            try:
                frame = pd.read_csv(path, sep=ws.separator, nrows=10)
                frame.columns = [str(c).lstrip("#").strip() for c in frame.columns]
                preview = table_json(frame)
            except Exception:  # an unreadable file is reported at upload time
                preview = None
        preparation = ws.preparation
        architecture = ws.architecture()
        trained_mode = training_mode_from_config(ws.state["training_config"])
        predictions_folder = ws.folder / "predictions"
        return JSONResponse(
            clean_json(
                {
                    "version": __version__,
                    "state": ws.state,
                    "workspace": str(ws.folder),
                    "has_catalogue": path is not None,
                    "preview": preview,
                    "preparation": None
                    if preparation is None
                    else {
                        "usable_rows": preparation.usable_rows,
                        "dropped_rows": preparation.dropped_rows,
                        "rows_by_split": preparation.rows_by_split,
                        "scaling": table_json(
                            pd.DataFrame(
                                [
                                    {
                                        "variable": name,
                                        "role": role,
                                        "training_mean": mean,
                                        "training_scale": scale,
                                    }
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
                                ]
                            )
                        ),
                    },
                    "architecture": None
                    if architecture is None
                    else architecture.to_export_config_dict(),
                    "activations": sorted(SUPPORTED_ACTIVATIONS),
                    "max_search_candidates": MAX_SEARCH_CANDIDATES,
                    "has_model": ws.checkpoint is not None,
                    "trained_mode": trained_mode if ws.checkpoint else None,
                    "tables": {
                        name: table_json(
                            ws.read_table(name), keep_index=(name == "correlations")
                        )
                        for name in TABLE_FILES
                    },
                    "predictions": sorted(
                        (p.name for p in predictions_folder.glob("predictions_*.csv")),
                        reverse=True,
                    ),
                    "job": jobs.snapshot(),
                }
            )
        )

    @app.get("/api/job")
    def get_job():
        return JSONResponse(clean_json(jobs.snapshot()))

    @app.post("/api/job/cancel")
    def cancel_job():
        jobs.cancel()
        return {"ok": True}

    @app.post("/api/reset")
    def reset():
        require_idle()
        ws.reset()
        return {"ok": True}

    # -- step 1: catalogue and variables -----------------------------------------

    @app.post("/api/catalogue")
    def upload_catalogue(file: UploadFile = UPLOADED_FILE):
        require_idle()
        name = Path(file.filename or "catalogue.csv").name
        if not name.lower().endswith((".csv", ".tsv")):
            fail("Upload a .csv or .tsv file with a header row.")
        with ws.lock:
            was_loaded = ws.state["model_loaded"]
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
            if not was_loaded:
                # A new training catalogue invalidates splits and trained models.
                ws.state["inputs"] = [c for c in ws.state["inputs"] if c in columns]
                ws.state["targets"] = [c for c in ws.state["targets"] if c in columns]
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
                ws.clear_model()
            ws.save()
        return {"ok": True}

    # -- step 2: analysis --------------------------------------------------------

    @app.post("/api/analyse")
    def analyse(body: AnalyseBody):
        require_idle()
        path = require_catalogue()
        selected = list(dict.fromkeys(ws.state["inputs"] + ws.state["targets"]))

        def work(runner):
            runner.report("Scanning the catalogue in batches...", 0.1)
            summary, sample, rows = analyze_catalogue_csv(
                path,
                separator=ws.separator,
                rows_per_batch=body.rows_per_batch,
                sample_columns=selected,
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
            return {"rows": rows}

        return jobs.start("analyse", work)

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
        with ws.lock:
            old = (ws.state["hidden_layers"], ws.state["hidden_activations"])
            ws.state["hidden_layers"] = layers
            if activations is not None:
                ws.state["hidden_activations"] = activations
            elif layers != old[0]:
                ws.state["hidden_activations"] = None
            if (ws.state["hidden_layers"], ws.state["hidden_activations"]) != old:
                ws.clear_model()
            ws.save()
        return {"ok": True}

    # -- settings: training mode, error columns, uncertainty -----------------------

    @app.post("/api/settings")
    def set_settings(body: SettingsBody):
        require_idle()
        with ws.lock:
            if body.training_mode is not None:
                if body.training_mode not in ("single", "legacy", "modern"):
                    fail("Training mode must be single, legacy or modern.")
                if (
                    ws.state["model_loaded"]
                    and body.training_mode != ws.state["training_mode"]
                ):
                    fail("The training mode of a loaded model cannot be changed.")
                if body.training_mode != ws.state["training_mode"]:
                    ws.state["training_mode"] = body.training_mode
                    if (
                        ws.checkpoint is not None
                        and training_mode_from_config(ws.state["training_config"])
                        != body.training_mode
                    ):
                        ws.clear_model()
            if body.error_columns is not None:
                mapping = {k: v for k, v in body.error_columns.items() if v}
                unknown = set(mapping).difference(ws.state["inputs"])
                if unknown:
                    fail("Error columns given for non-inputs: " + ", ".join(unknown))
                ws.state["error_columns"] = mapping
            settings = ws.state["uncertainty"]
            if body.sigma_input_method is not None:
                if body.sigma_input_method not in ("jacobian", "monte_carlo"):
                    fail("sigma_input method must be jacobian or monte_carlo.")
                settings["sigma_input_method"] = body.sigma_input_method
            if body.mc_draws is not None:
                settings["mc_draws"] = body.mc_draws
            if body.include_sigma_input is not None:
                settings["include_sigma_input"] = body.include_sigma_input
            ws.save()
        return {"ok": True}

    # -- step 5: activation search ---------------------------------------------------

    @app.post("/api/optimise")
    def optimise(body: OptimiseBody):
        require_idle()
        require_training_allowed()
        path = require_catalogue()
        preparation = require_preparation()
        try:
            structure = NetworkStructure(
                tuple(ws.state["inputs"]),
                tuple(ws.state["targets"]),
                tuple(ws.state["hidden_layers"]),
            )
        except ValueError as exc:
            fail(str(exc))
        if body.optimizer not in ("adam", "vmmin"):
            fail("Optimiser must be adam or vmmin.")
        if len(body.activation_choices) != len(structure.hidden_layers):
            fail("Choose activations for every hidden layer.")

        def work(runner):
            def on_candidate(index, total, activations, rate):
                runner.report(
                    f"Candidate {index + 1}/{total}: [{' / '.join(activations)}]"
                    + (f", learning rate {rate:g}" if body.optimizer == "adam" else ""),
                    index / total,
                )

            def on_epoch(event):
                loss = event["validation_loss"]
                runner.report(
                    f"Candidate {event['candidate']}/{event['candidates']} - "
                    f"step {event['epoch']}"
                    + (f" - validation loss {loss:.6g}" if loss is not None else "")
                )

            search = run_activation_search(
                path,
                structure,
                preparation,
                activation_choices=body.activation_choices,
                learning_rates=body.learning_rates,
                optimizer_name=body.optimizer,
                max_epochs=body.max_epochs,
                patience=body.patience,
                separator=ws.separator,
                device=DEVICE,
                on_candidate=on_candidate,
                on_epoch=on_epoch,
            )
            winner = search["architecture"]
            training = search["training"]
            with ws.lock:
                ws.state["hidden_activations"] = list(winner.effective_activations)
                ws.clear_model()
                ws.write_table("optimisation", search["results"])
                if ws.state["training_mode"] == "single":
                    # The winning network can be used or trained further directly.
                    ws.checkpoint = training["checkpoint_bytes"]
                    ws.write_table("history", training["history"])
                ws.state["training_config"] = {
                    "optimizer": body.optimizer,
                    "learning_rate": search["learning_rate"]
                    if body.optimizer == "adam"
                    else None,
                    "device": DEVICE,
                    "additional_epochs": 10,
                    "optimisation": search["config"],
                }
                if ws.state["training_mode"] != "single":
                    ws.checkpoint = None
                ws.save()
            return {
                "best_validation_loss": search["best_validation_loss"],
                "activations": list(winner.effective_activations),
            }

        return jobs.start("optimise", work)

    # -- step 6: training -------------------------------------------------------------

    @app.post("/api/train")
    def train(body: TrainBody):
        require_idle()
        require_training_allowed()
        path = require_catalogue()
        preparation = require_preparation()
        architecture = require_architecture()
        mode = ws.state["training_mode"]
        optimizer = "adam" if mode == "modern" else body.optimizer
        if optimizer not in ("adam", "vmmin"):
            fail("Optimiser must be adam or vmmin.")
        noise = dict(ws.state["error_columns"]) if body.input_noise else {}
        if mode == "modern" and body.input_noise and not noise:
            fail("Map at least one error column before using training noise.")
        members = body.committee_size if mode != "single" else 1
        total_steps = body.epochs * members
        step_name = "epoch" if optimizer == "adam" else "vmmin iteration"

        def work(runner):
            done = {"steps": 0}

            def on_epoch(event):
                done["steps"] += 1
                member = (
                    f"Member {event['member']}/{event['committee_size']} - "
                    if "member" in event
                    else ""
                )
                loss = event["validation_loss"]
                runner.report(
                    f"{member}{step_name} {event['epoch']}: training loss "
                    f"{event['training_loss']:.6g}; validation loss "
                    + (f"{loss:.6g}" if loss is not None else "n/a")
                    + f" ({event['device']})",
                    done["steps"] / total_steps,
                )

            if mode == "single":
                result = train_model(
                    path,
                    architecture,
                    preparation,
                    epochs=body.epochs,
                    learning_rate=body.learning_rate,
                    optimizer_name=optimizer,
                    checkpoint_bytes=ws.checkpoint,
                    separator=ws.separator,
                    device=DEVICE,
                    on_epoch=on_epoch,
                )
            else:
                result = train_committee(
                    path,
                    architecture,
                    preparation,
                    committee_size=members,
                    epochs=body.epochs,
                    learning_rate=body.learning_rate,
                    optimizer_name=optimizer,
                    separator=ws.separator,
                    device=DEVICE,
                    on_epoch=on_epoch,
                    committee_type=mode,
                    input_noise_columns=noise or None,
                )
            with ws.lock:
                ws.checkpoint = result["checkpoint_bytes"]
                ws.write_table("history", result["history"])
                ws.write_table("evaluation", None)
                ws.state["training_config"] = {
                    **ws.state["training_config"],
                    "optimizer": optimizer,
                    "learning_rate": body.learning_rate
                    if optimizer == "adam"
                    else None,
                    "device": DEVICE,
                    "additional_epochs": body.epochs,
                    "committee_size": members,
                    "committee_enabled": mode != "single",
                    "committee_type": mode if mode != "single" else None,
                    "output_mode": architecture.output_mode,
                    "input_noise_columns": noise,
                    "committee_members": result["members"].to_dict("records")
                    if mode != "single"
                    else None,
                }
                ws.save()
            return {
                "completed_epoch": result["completed_epoch"],
                "device": result["device"],
            }

        return jobs.start("train", work)

    # -- step 7: evaluation -----------------------------------------------------------

    @app.post("/api/evaluate")
    def evaluate(body: EvaluateBody):
        require_idle()
        require_training_allowed()
        if body.split not in ("train", "validation", "test"):
            fail("Split must be train, validation or test.")
        path = require_catalogue()
        preparation = require_preparation()
        architecture = require_architecture()
        checkpoint = require_model()
        mode = training_mode_from_config(ws.state["training_config"])

        def work(runner):
            runner.report(f"Evaluating on the {body.split} split...", 0.1)
            common = dict(split=body.split, separator=ws.separator, device=DEVICE)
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
            return {"rows": int(report["rows"].iloc[0])}

        return jobs.start("evaluate", work)

    # -- step 8: prediction -------------------------------------------------------------

    @app.post("/api/predict")
    def predict(file: UploadFile = UPLOADED_FILE):
        require_idle()
        preparation = require_preparation()
        architecture = require_architecture()
        checkpoint = require_model()
        name = Path(file.filename or "catalogue.csv").name
        if not name.lower().endswith((".csv", ".tsv")):
            fail("Upload a .csv or .tsv file with a header row.")
        folder = ws.folder / "predictions"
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
        separator = "\t" if name.lower().endswith(".tsv") else ","
        mode = training_mode_from_config(ws.state["training_config"])
        errors = dict(ws.state["error_columns"])

        def work(runner):
            runner.report("Writing predictions...", 0.1)
            common = dict(error_columns=errors, separator=separator, device=DEVICE)
            target = (upload, output, architecture, preparation, checkpoint)
            try:
                if mode == "modern":
                    result = write_modern_predictions_csv(
                        *target, **common, **uncertainty_options()
                    )
                elif mode == "legacy":
                    result = write_committee_predictions_csv(*target, **common)
                else:
                    result = write_predictions_csv(*target, **common)
            finally:
                upload.unlink(missing_ok=True)
            return {**result, "file": output.name}

        return jobs.start("predict", work)

    @app.get("/api/download/predictions/{name}")
    def download_predictions(name: str):
        path = ws.folder / "predictions" / Path(name).name
        if not path.name.startswith("predictions_") or not path.exists():
            fail("Prediction file not found.", 404)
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

    @app.get("/api/download/project")
    def download_project(include_data: bool = True, settings_only: bool = False):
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
            data_source_name=ws.state["catalogue_name"],
            data_source_bytes=data,
            data_source_sha256=ws.state["catalogue_sha256"],
            quality_summary=None if settings_only else ws.read_table("quality"),
            sample_correlations=None
            if settings_only
            else ws.read_table("correlations"),
            checkpoint_bytes=ws.checkpoint,
            training_history=ws.read_table("history"),
            training_config=clean_json(
                saved_training_config() if preparation else ws.state["training_config"]
            ),
            optimisation_results=ws.read_table("optimisation"),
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
        ws.state["hidden_activations"] = architecture.get("hidden_activations") or [
            architecture.get("activation", "tanh")
        ] * len(architecture["hidden_layers"])
        ws.state["training_config"] = training_config
        ws.state["training_mode"] = training_mode_from_config(training_config)
        ws.state["error_columns"] = dict(
            training_config.get("prediction_error_columns") or {}
        )
        ws.state["uncertainty"] = {
            "sigma_input_method": training_config.get("sigma_input_method", "jacobian"),
            "mc_draws": int(training_config.get("mc_draws", 100)),
            "include_sigma_input": bool(
                training_config.get("include_sigma_input_in_total", True)
            ),
        }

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
            restore_common(project.architecture, project.training_config or {})
            ws.state["preparation"] = project.data_preparation
            ws.checkpoint = project.checkpoint_bytes
            ws.write_table("history", project.training_history)
            ws.write_table("optimisation", project.optimisation_results)
            ws.write_table("quality", project.quality_summary)
            ws.write_table("correlations", project.sample_correlations)
            ws.save()
        message = "Project opened."
        if project.data_source_bytes is None:
            message += " It has no catalogue inside: upload the same catalogue file."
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
            "message": "Trained model loaded. Upload a catalogue in step 8 to predict.",
        }

    # -- the page itself -------------------------------------------------------------------

    app.mount("/", StaticFiles(directory=STATIC_FOLDER, html=True), name="static")
    return app
