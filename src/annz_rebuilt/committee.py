"""Committee training and uncertainty propagation.

Two committee types are available:

* ``legacy``: point-output members combined with the ANNzPlus C++ rules
  (sample-variance committee scatter, averaged-Jacobian error propagation).
* ``modern``: a deep ensemble of Gaussian (mean + learned width) members.
  prediction = mean of member mu, sigma_model = std of member mu,
  sigma_learned = sqrt(mean of member sigma^2), and sigma_input from either
  the averaged Jacobian or Monte Carlo perturbation of the inputs.
  Members with mixture output (several Gaussians per target) are pooled into
  one density instead, which can have several peaks; see _predict_mixture.
"""

from __future__ import annotations

import csv
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any, BinaryIO, Callable

import numpy as np
import pandas as pd

from .architecture import Architecture
from .data_preparation import DataPreparation, PredictionIndex, iter_prepared_batches
from .group_training import train_together
from .mixture import (
    MAX_REPORTED_PEAKS,
    describe_density,
    find_peaks,
    mixture_log_pdf,
    mixture_moments,
    mixture_pdf,
    mixture_quantiles,
)
from .neural_network import (
    _device,
    _read_checkpoint,
    _restore_model,
    _signature,
    _torch,
    split_mixture,
    split_output,
    train_model,
)
from .training_data import load_training_data

# Version 2 adds committee_type/output_mode metadata; version 1 is legacy-only.
COMMITTEE_FORMAT_VERSION = 2
SUPPORTED_COMMITTEE_FORMAT_VERSIONS = {1, COMMITTEE_FORMAT_VERSION}
COMMITTEE_TYPES = ("legacy", "modern")
SIGMA_INPUT_METHODS = ("jacobian", "monte_carlo")
# Upper bound on perturbed rows (rows x draws) sent through a member at once.
MONTE_CARLO_BLOCK_ELEMENTS = 65_536


def _pack_committee(member_checkpoints: list[bytes], metadata: dict) -> bytes:
    if len(member_checkpoints) < 1 or any(not item for item in member_checkpoints):
        raise ValueError("A committee must contain at least one trained member.")
    output = io.BytesIO()
    manifest = {
        "format_version": COMMITTEE_FORMAT_VERSION,
        "member_count": len(member_checkpoints),
        "metadata": metadata,
    }
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("committee.json", json.dumps(manifest, indent=2))
        for index, checkpoint in enumerate(member_checkpoints):
            archive.writestr(f"members/{index:03d}.pt", checkpoint)
    return output.getvalue()


def unpack_committee(blob: bytes) -> tuple[list[bytes], dict]:
    try:
        with zipfile.ZipFile(io.BytesIO(blob), "r") as archive:
            manifest = json.loads(archive.read("committee.json"))
            if (
                manifest.get("format_version")
                not in SUPPORTED_COMMITTEE_FORMAT_VERSIONS
            ):
                raise ValueError("Unsupported committee checkpoint format.")
            count = int(manifest["member_count"])
            if count < 1 or count > 100:
                raise ValueError("Invalid committee member count.")
            members = [archive.read(f"members/{i:03d}.pt") for i in range(count)]
            if any(not member for member in members):
                raise ValueError("A committee member checkpoint is empty.")
            metadata = dict(manifest.get("metadata") or {})
            # Format-1 committees predate modern committees.
            metadata.setdefault("committee_type", "legacy")
            metadata.setdefault("output_mode", "point")
            return members, metadata
    except (zipfile.BadZipFile, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(
            "The selected checkpoint is not a valid committee model."
        ) from exc


def trains_together(committee_size: int, resume_state: dict | None = None) -> bool:
    """Whether train_committee trains the members at once or in turn."""
    if resume_state is not None:
        return "together" in resume_state
    return committee_size > 1


def _member_record(index: int, seed: int, result: dict) -> dict:
    """What a committee keeps of a finished member."""
    return {
        "checkpoint_bytes": result["checkpoint_bytes"],
        "summary": {
            "member": index + 1,
            "seed": seed,
            "completed_epoch": result["completed_epoch"],
            "best_epoch": result["best_epoch"],
            "best_validation_loss": result["best_validation_loss"],
            "device": result["device"],
        },
        "notes": list(result.get("training_notes", [])),
        "data_location": result["data_location"],
    }


def _train_members_together(
    source,
    architecture,
    preparation,
    *,
    seeds,
    options,
    on_member,
    on_epoch,
    on_run_state,
    resume_state,
) -> list[dict]:
    """Train all members at once and return their records in order."""
    finished = {}
    unfinished = list(range(len(seeds)))
    states = None
    if resume_state is not None:
        finished = {
            record["summary"]["member"] - 1: record
            for record in resume_state["finished"]
        }
        states = resume_state["together"]
        unfinished = [state["member"] - 1 for state in states]

    def in_order():
        return [finished[index] for index in sorted(finished)]

    def member_epoch(position, event):
        if on_epoch:
            member = unfinished[position] + 1
            on_epoch({**event, "member": member, "committee_size": len(seeds)})

    def after_round(running, done):
        for position, result in done.items():
            index = unfinished[position]
            finished[index] = _member_record(index, seeds[index], result)
            if on_member:
                on_member(finished[index]["summary"])
        if on_run_state:
            together = [
                {**state, "member": unfinished[position] + 1}
                for position, state in running.items()
            ]
            on_run_state(
                {"finished": in_order(), "current": None, "together": together}
            )

    if unfinished:
        train_together(
            source,
            architecture,
            preparation,
            [seeds[index] for index in unfinished],
            on_epoch=member_epoch,
            on_round=after_round,
            resume_states=states,
            **options,
        )
    return in_order()


def _train_members_in_turn(
    source,
    architecture,
    preparation,
    *,
    seeds,
    options,
    on_member,
    on_epoch,
    on_run_state,
    resume_state,
) -> list[dict]:
    """Train one member after another and return their records."""
    finished = list(resume_state["finished"]) if resume_state else []
    current_state = resume_state["current"] if resume_state else None
    # The catalogue is read once and every member trains on the same rows.
    training_data = None
    if len(finished) < len(seeds):
        training_data = load_training_data(
            source,
            preparation,
            separator=options["separator"],
            device=options["device"],
            noise_columns=options["input_noise_columns"],
        )
    for index in range(len(finished), len(seeds)):

        def member_epoch(event, member=index + 1):
            if on_epoch:
                on_epoch({**event, "member": member, "committee_size": len(seeds)})

        def member_state(state):
            if on_run_state:
                on_run_state({"finished": list(finished), "current": state})

        result = train_model(
            source,
            architecture,
            preparation,
            initialization_seed=seeds[index],
            on_epoch=member_epoch,
            on_run_state=member_state,
            resume_state=current_state,
            training_data=training_data,
            **options,
        )
        current_state = None  # only the first member can be half trained
        finished.append(_member_record(index, seeds[index], result))
        if on_member:
            on_member(finished[-1]["summary"])
        if on_run_state:
            on_run_state({"finished": list(finished), "current": None})
    return finished


def train_committee(
    source: str | Path | BinaryIO,
    architecture: Architecture,
    preparation: DataPreparation,
    *,
    committee_size: int = 5,
    epochs: int = 100,
    learning_rate: float = 0.001,
    separator: str = ",",
    device: str = "auto",
    early_stopping_patience: int | None = None,
    base_seed: int | None = None,
    on_member: Callable[[dict], None] | None = None,
    on_epoch: Callable[[dict], None] | None = None,
    committee_type: str | None = None,
    input_noise_columns: dict[str, str] | None = None,
    on_run_state: Callable[[dict], None] | None = None,
    resume_state: dict | None = None,
    early_stopping_min_improvement: float = 0.0,
    early_stopping_after_min_lr: bool = False,
    **training_options,
) -> dict:
    """Train independent members against the same fixed data splits.

    committee_type defaults to the architecture's output mode: Gaussian
    members form a modern committee, point (baseline) members a legacy
    ANNzPlus committee.

    A modern committee needs a Gaussian-output architecture. It can
    optionally add input noise drawn from mapped 1-sigma error columns; each
    member redraws that noise every epoch from its own seed.
    training_options (Gaussian safeguards such as mse_warmup_epochs, beta_nll
    and gradient_clip_norm, and the optional lr_scheduler) are passed to
    train_model for every member, so each member gets its own scheduler.
    Training notes from all members are collected (without repeats) in the
    result's "training_notes".

    Two or more members are trained at the same time (group_training.py), and
    on_epoch is called for each of them after every epoch, with its "member"
    number.

    on_run_state is called after every epoch with
    {"finished": [...], "current": None, "together": [...]}: the finished
    members and the state of every member still in training (see train_model),
    with its "member" number. Giving such a state back as resume_state, with
    the same settings, carries on from there. A committee of one member, and a
    run paused by a version that trained the members in turn, has the state of
    its only unfinished member in "current" and no "together".
    """
    if not 1 <= committee_size <= 100:
        raise ValueError("Committee size must be between 1 and 100.")
    if committee_type is None:
        committee_type = "modern" if architecture.is_probabilistic else "legacy"
    committee_type = str(committee_type).strip().lower()
    if committee_type not in COMMITTEE_TYPES:
        raise ValueError("Committee type must be 'legacy' or 'modern'.")
    noise_columns = dict(input_noise_columns or {})
    if committee_type == "modern":
        if not architecture.is_probabilistic:
            raise ValueError(
                "A modern committee needs Gaussian or mixture members."
            )
    else:
        if architecture.is_probabilistic:
            raise ValueError(
                "The legacy committee uses point-output members. Choose the modern "
                "committee for Gaussian or mixture members."
            )
        if noise_columns:
            raise ValueError("Training-input noise is only used by modern committees.")
    seed = preparation.random_seed if base_seed is None else int(base_seed)
    options = {
        **training_options,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "early_stopping_patience": early_stopping_patience,
        "early_stopping_min_improvement": early_stopping_min_improvement,
        "early_stopping_after_min_lr": early_stopping_after_min_lr,
        "input_noise_columns": noise_columns or None,
        "separator": separator,
        "device": device,
    }
    train_members = (
        _train_members_together
        if trains_together(committee_size, resume_state)
        else _train_members_in_turn
    )
    finished = train_members(
        source,
        architecture,
        preparation,
        seeds=[seed + index * 104729 for index in range(committee_size)],
        options=options,
        on_member=on_member,
        on_epoch=on_epoch,
        on_run_state=on_run_state,
        resume_state=resume_state,
    )

    checkpoints = [member["checkpoint_bytes"] for member in finished]
    member_summaries = [member["summary"] for member in finished]
    # The notes of all members, each one once and in the order they came.
    training_notes = list(
        dict.fromkeys(note for member in finished for note in member["notes"])
    )
    histories: list[pd.DataFrame] = []
    torch, _ = _torch()
    signature = _signature(architecture, preparation)
    for number, blob in enumerate(checkpoints, start=1):
        # Reading each checkpoint also proves that a member kept from a paused
        # run was trained for this same network and data.
        history = pd.DataFrame(_read_checkpoint(blob, torch, "cpu", signature)["history"])
        history.insert(0, "member", number)
        histories.append(history)
    checkpoint = _pack_committee(
        checkpoints,
        {
            "committee_size": committee_size,
            "base_seed": seed,
            "members": member_summaries,
            "committee_type": committee_type,
            "output_mode": architecture.output_mode,
            "input_noise_columns": noise_columns,
        },
    )
    return {
        "checkpoint_bytes": checkpoint,
        "history": pd.concat(histories, ignore_index=True)
        if histories
        else pd.DataFrame(),
        "members": pd.DataFrame(member_summaries),
        "committee_size": committee_size,
        "completed_epoch": max(
            (row["completed_epoch"] for row in member_summaries), default=0
        ),
        "device": member_summaries[0]["device"] if member_summaries else str(device),
        "data_location": finished[-1].get("data_location"),
        "training_notes": training_notes,
    }


def predict_committee(
    inputs: np.ndarray,
    architecture: Architecture,
    preparation: DataPreparation,
    checkpoint_bytes: bytes,
    *,
    input_errors: np.ndarray | None = None,
    device: str = "auto",
) -> dict[str, np.ndarray]:
    """Return mean prediction and C++-style committee/input/combined errors.

    Input errors are 1-sigma uncertainties in the original input-column units.
    Missing input errors are represented by zero. Input errors are assumed
    independent, matching the diagonal covariance assumption in ANNzPlus.
    """
    values = np.asarray(inputs, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != architecture.n_inputs:
        raise ValueError("Input matrix shape does not match the saved architecture.")
    if not np.isfinite(values).all():
        raise ValueError("Prediction inputs must be finite.")
    if input_errors is None:
        errors = np.zeros_like(values)
    else:
        errors = np.asarray(input_errors, dtype=np.float64)
        if errors.shape != values.shape:
            raise ValueError("Input-error matrix must have the same shape as inputs.")
        if not np.isfinite(errors).all() or np.any(errors < 0):
            raise ValueError(
                "Input measurement errors must be finite and non-negative."
            )

    members, metadata = unpack_committee(checkpoint_bytes)
    if metadata.get("committee_type") == "modern":
        raise ValueError(
            "This is a modern committee; use predict_modern_committee instead."
        )
    torch, _ = _torch()
    target_device = _device(torch, device)
    x_mean = np.asarray(preparation.input_mean, dtype=np.float64)
    x_scale = np.asarray(preparation.input_scale, dtype=np.float64)
    y_mean = np.asarray(preparation.target_mean, dtype=np.float64)
    y_scale = np.asarray(preparation.target_scale, dtype=np.float64)
    normalized = (values - x_mean) / x_scale

    predictions = []
    jacobians = []
    for member_checkpoint in members:
        model, _ = _restore_model(
            member_checkpoint, architecture, preparation, torch, target_device
        )
        batch_predictions = []
        batch_jacobians = []
        for start in range(0, len(normalized), preparation.batch_size):
            stop = min(start + preparation.batch_size, len(normalized))
            x = (
                torch.as_tensor(
                    normalized[start:stop],
                    dtype=torch.float32,
                    device=target_device,
                )
                .detach()
                .requires_grad_(True)
            )
            output = model(x)
            batch_predictions.append(output.detach().cpu().numpy().astype(np.float64))
            target_jacobian = []
            for target_index in range(architecture.n_outputs):
                # autograd.grad obtains each member network sensitivity to its input features.
                gradient = torch.autograd.grad(
                    output[:, target_index].sum(),
                    x,
                    retain_graph=target_index < architecture.n_outputs - 1,
                    create_graph=False,
                )[0]
                target_jacobian.append(gradient.detach().cpu().numpy())
            # (rows, outputs, inputs), converted to original physical units.
            jac = np.stack(target_jacobian, axis=1)
            jac *= y_scale[None, :, None] / x_scale[None, None, :]
            batch_jacobians.append(jac)
        predictions.append(np.concatenate(batch_predictions, axis=0) * y_scale + y_mean)
        jacobians.append(np.concatenate(batch_jacobians, axis=0))

    member_values = np.stack(predictions, axis=0)
    # NumPy mean averages predictions from all independently trained committee members.
    mean_prediction = member_values.mean(axis=0)
    member_count = len(members)
    if member_count > 2:
        committee_variance = (
            member_count
            / (member_count - 1.0)
            * (np.square(member_values).mean(axis=0) - np.square(mean_prediction))
        )
        committee_variance = np.maximum(committee_variance, 0.0)
    else:
        # The original C++ deliberately suppresses committee error for M <= 2.
        committee_variance = np.zeros_like(mean_prediction)

    # Legacy C++ test.cpp averages member Jacobians before propagating errors.
    mean_jacobian = np.mean(np.stack(jacobians, axis=0), axis=0)
    propagated_variance = np.sum(np.square(mean_jacobian * errors[:, None, :]), axis=2)
    total_variance = committee_variance + propagated_variance
    return {
        "prediction": mean_prediction,
        "committee_std": np.sqrt(committee_variance),
        "input_error_std": np.sqrt(propagated_variance),
        "total_std": np.sqrt(total_variance),
        "mean_jacobian": mean_jacobian,
    }


def write_committee_predictions_csv(
    source: str | Path | BinaryIO,
    output_path: str | Path,
    architecture: Architecture,
    preparation: DataPreparation,
    checkpoint_bytes: bytes,
    *,
    error_columns: dict[str, str] | None = None,
    index_column: str | None = None,
    separator: str = ",",
    device: str = "auto",
) -> dict[str, int | str]:
    """Write mean predictions and separate/combined uncertainty columns.

    index_column: see write_modern_predictions_csv.
    """
    if hasattr(source, "seek"):
        source.seek(0)
    naming = PredictionIndex(source, separator, index_column)
    reader = pd.read_csv(
        source,
        sep=separator,
        chunksize=preparation.rows_per_batch,
        **naming.read_options,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    header = True
    error_columns = error_columns or {}
    unknown_inputs = set(error_columns).difference(architecture.input_columns)
    if unknown_inputs:
        raise ValueError(
            "Error mappings refer to non-input columns: "
            + ", ".join(sorted(unknown_inputs))
        )
    try:
        with output.open("w", encoding="utf-8", newline="") as handle:
            for chunk in reader:
                chunk.columns = [str(c).lstrip("#").strip() for c in chunk.columns]
                if len(set(chunk.columns)) != len(chunk.columns):
                    raise ValueError(
                        "Prediction column names must be unique after removing a leading #."
                    )
                needed = list(architecture.input_columns) + list(error_columns.values())
                missing = [name for name in needed if name not in chunk.columns]
                if missing:
                    raise ValueError(
                        "Missing input/error columns: " + ", ".join(missing)
                    )
                x = (
                    chunk.loc[:, list(architecture.input_columns)]
                    .apply(pd.to_numeric, errors="coerce")
                    .to_numpy(dtype=np.float64, na_value=np.nan)
                )
                valid = np.isfinite(x).all(axis=1)
                errors = np.zeros_like(x)
                for index, name in enumerate(architecture.input_columns):
                    error_name = error_columns.get(name)
                    if error_name:
                        column = pd.to_numeric(
                            chunk[error_name], errors="coerce"
                        ).to_numpy(dtype=np.float64)
                        valid &= np.isfinite(column) & (column >= 0)
                        errors[:, index] = np.where(np.isfinite(column), column, 0.0)
                row_numbers, labels = naming.values(chunk, valid)
                if not len(row_numbers):
                    skipped += len(chunk)
                    continue
                result = predict_committee(
                    x[valid],
                    architecture,
                    preparation,
                    checkpoint_bytes,
                    input_errors=errors[valid],
                    device=device,
                )
                frame = pd.DataFrame(
                    result["prediction"], columns=architecture.target_columns
                )
                for target_index, target in enumerate(architecture.target_columns):
                    frame[f"{target}_committee_std"] = result["committee_std"][
                        :, target_index
                    ]
                    frame[f"{target}_input_error_std"] = result["input_error_std"][
                        :, target_index
                    ]
                    frame[f"{target}_total_std"] = result["total_std"][:, target_index]
                naming.add_to(frame, labels)
                frame.to_csv(handle, index=False, header=header, lineterminator="\n")
                header = False
                written += len(frame)
                skipped += len(chunk) - len(frame)
    finally:
        reader.close()
    if not written:
        raise ValueError(
            "The prediction catalogue has no rows with valid inputs and errors."
        )
    return {
        "path": str(output.resolve()),
        "predicted_rows": written,
        "skipped_rows": skipped,
        **naming.summary(),
    }


def evaluate_committee(
    source: str | Path | BinaryIO,
    architecture: Architecture,
    preparation: DataPreparation,
    checkpoint_bytes: bytes,
    *,
    split: str = "test",
    separator: str = ",",
    device: str = "auto",
) -> pd.DataFrame:
    """Evaluate committee-mean predictions on a named prepared split."""
    if split not in {"train", "validation", "test"}:
        raise ValueError("Choose train, validation, or test.")
    count = 0
    sum_y = np.zeros(architecture.n_outputs, dtype=np.float64)
    sum_y2 = np.zeros_like(sum_y)
    sum_abs = np.zeros_like(sum_y)
    sum_sqerr = np.zeros_like(sum_y)
    sum_committee_std = np.zeros_like(sum_y)
    x_mean = np.asarray(preparation.input_mean)
    x_scale = np.asarray(preparation.input_scale)
    y_mean = np.asarray(preparation.target_mean)
    y_scale = np.asarray(preparation.target_scale)
    for x_scaled, y_scaled in iter_prepared_batches(
        source, preparation, split=split, separator=separator, shuffle_seed=None
    ):
        x_raw = x_scaled * x_scale + x_mean
        result = predict_committee(
            x_raw, architecture, preparation, checkpoint_bytes, device=device
        )
        actual = y_scaled * y_scale + y_mean
        error = result["prediction"] - actual
        count += len(actual)
        sum_y += actual.sum(axis=0)
        sum_y2 += np.square(actual).sum(axis=0)
        sum_abs += np.abs(error).sum(axis=0)
        sum_sqerr += np.square(error).sum(axis=0)
        sum_committee_std += result["committee_std"].sum(axis=0)
    if not count:
        raise ValueError(f"The {split} split has no rows to evaluate.")
    total = np.maximum(sum_y2 - np.square(sum_y) / count, 0.0)
    return pd.DataFrame(
        [
            {
                "target": name,
                "rows": count,
                "MAE": sum_abs[i] / count,
                "RMSE": np.sqrt(sum_sqerr[i] / count),
                "R2": 1.0 - sum_sqerr[i] / total[i] if total[i] > 0 else float("nan"),
                "mean_committee_std": sum_committee_std[i] / count,
            }
            for i, name in enumerate(architecture.target_columns)
        ]
    )


# ---------------------------------------------------------------------------
# Modern committee (deep ensemble of Gaussian members)
# ---------------------------------------------------------------------------


def combine_modern_committee(
    member_mu: np.ndarray, member_sigma: np.ndarray
) -> dict[str, np.ndarray]:
    """Combine Gaussian members; arrays have shape (members, rows, targets).

    prediction    = mean of member mu
    sigma_model   = standard deviation of member mu (population, ddof=0):
                    the committee disagreement
    sigma_learned = sqrt(mean of member sigma^2): the average learned width
    """
    mu = np.asarray(member_mu, dtype=np.float64)
    sigma = np.asarray(member_sigma, dtype=np.float64)
    if mu.ndim != 3 or mu.shape != sigma.shape or mu.shape[0] < 1:
        raise ValueError(
            "Member means and widths must share the shape (members, rows, targets)."
        )
    if not (np.isfinite(mu).all() and np.isfinite(sigma).all()) or np.any(sigma < 0):
        raise ValueError("Member means must be finite and widths finite and >= 0.")
    return {
        "prediction": mu.mean(axis=0),
        "sigma_model": mu.std(axis=0, ddof=0),
        "sigma_learned": np.sqrt(np.mean(np.square(sigma), axis=0)),
    }


def total_uncertainty(
    sigma_input: np.ndarray,
    sigma_model: np.ndarray,
    sigma_learned: np.ndarray,
    *,
    include_sigma_input: bool = True,
) -> np.ndarray:
    """sigma_total = sqrt(sigma_input^2 + sigma_model^2 + sigma_learned^2).

    With include_sigma_input=False the input term is left out, because a
    network trained with input noise already absorbs part of that scatter in
    sigma_learned.
    """
    variance = np.square(sigma_model) + np.square(sigma_learned)
    if include_sigma_input:
        variance = variance + np.square(sigma_input)
    return np.sqrt(variance)


def _validated_inputs(
    inputs: np.ndarray, input_errors: np.ndarray | None, architecture: Architecture
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(inputs, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != architecture.n_inputs:
        raise ValueError("Input matrix shape does not match the saved architecture.")
    if not np.isfinite(values).all():
        raise ValueError("Prediction inputs must be finite.")
    if input_errors is None:
        return values, np.zeros_like(values)
    errors = np.asarray(input_errors, dtype=np.float64)
    if errors.shape != values.shape:
        raise ValueError("Input-error matrix must have the same shape as inputs.")
    if not np.isfinite(errors).all() or np.any(errors < 0):
        raise ValueError("Input measurement errors must be finite and non-negative.")
    return values, errors


def _load_modern_members(checkpoint_bytes, architecture, preparation, torch, device):
    members, metadata = unpack_committee(checkpoint_bytes)
    if metadata.get("committee_type") != "modern":
        raise ValueError("This checkpoint is not a modern committee.")
    if not architecture.is_probabilistic:
        raise ValueError(
            "A modern committee needs a Gaussian or mixture architecture."
        )
    return [
        _restore_model(member, architecture, preparation, torch, device)[0]
        for member in members
    ]


def _check_uncertainty_options(sigma_input_method: str, mc_draws: int) -> str:
    method = str(sigma_input_method).strip().lower()
    if method not in SIGMA_INPUT_METHODS:
        raise ValueError("sigma_input method must be 'jacobian' or 'monte_carlo'.")
    if method == "monte_carlo" and not 2 <= int(mc_draws) <= 100_000:
        raise ValueError("Monte Carlo draws must be between 2 and 100000.")
    return method


def _monte_carlo_sigma_input(
    models, architecture, values, errors, scales, draws, rng, torch, device
) -> np.ndarray:
    """Spread of the committee-mean prediction over K perturbed input draws.

    Each object is copied K times, every input is perturbed by N(0, error),
    all copies go through every member in one vectorised pass, and the sample
    standard deviation over the K committee predictions is sigma_input.
    """
    x_mean, x_scale, y_mean, y_scale = scales
    rows, n_inputs = values.shape
    n_outputs = architecture.n_outputs
    block = max(1, MONTE_CARLO_BLOCK_ELEMENTS // draws)
    result = np.empty((rows, n_outputs))
    for start in range(0, rows, block):
        stop = min(start + block, rows)
        count = stop - start
        noise = rng.standard_normal((count, draws, n_inputs)) * errors[start:stop, None]
        perturbed = (values[start:stop, None, :] + noise - x_mean) / x_scale
        x = torch.as_tensor(
            perturbed.reshape(count * draws, n_inputs),
            dtype=torch.float32,
            device=device,
        )
        committee_sum = np.zeros((count, draws, n_outputs))
        with torch.no_grad():
            for model in models:
                mu, _ = split_output(model(x), architecture)
                committee_sum += (
                    mu.cpu().numpy().astype(np.float64).reshape(count, draws, -1)
                )
        committee_mean = committee_sum / len(models) * y_scale + y_mean
        result[start:stop] = committee_mean.std(axis=1, ddof=1)
    return result


def _mixture_input_sigmas(
    model, x_values, errors, architecture, *, method, draws, rng, torch, device
) -> np.ndarray:
    """How far input errors move the mean of each Gaussian of one member.

    x_values and errors are in scaled input units; the result (rows, targets,
    Gaussians) is in scaled target units. "jacobian" uses the slope of every
    mean, "monte_carlo" the spread of every mean over perturbed inputs. A
    member's Gaussians keep their identity while its inputs move, so the k-th
    mean can be followed from one input to the next.
    """
    rows, n_inputs = x_values.shape
    shape = (rows, architecture.n_outputs, architecture.n_components)
    if method == "jacobian":
        x = torch.as_tensor(x_values, dtype=torch.float32, device=device)
        x = x.detach().requires_grad_(True)
        means = split_mixture(model(x), architecture)[1].reshape(rows, -1)
        variance = np.empty((rows, means.shape[1]))
        for index in range(means.shape[1]):
            gradient = torch.autograd.grad(
                means[:, index].sum(), x, retain_graph=index < means.shape[1] - 1
            )[0]
            slope = gradient.cpu().numpy().astype(np.float64)
            variance[:, index] = np.sum(np.square(slope * errors), axis=1)
        return np.sqrt(variance).reshape(shape)
    result = np.empty(shape)
    block = max(1, MONTE_CARLO_BLOCK_ELEMENTS // draws)
    for start in range(0, rows, block):
        stop = min(start + block, rows)
        count = stop - start
        noise = rng.standard_normal((count, draws, n_inputs)) * errors[start:stop, None]
        x = torch.as_tensor(
            (x_values[start:stop, None, :] + noise).reshape(count * draws, n_inputs),
            dtype=torch.float32,
            device=device,
        )
        with torch.no_grad():
            means = split_mixture(model(x), architecture)[1]
        means = means.cpu().numpy().astype(np.float64)
        result[start:stop] = means.reshape(count, draws, *shape[1:]).std(axis=1, ddof=1)
    return result


def _predict_mixture(
    models,
    architecture,
    preparation,
    values,
    errors,
    *,
    sigma_input_method,
    mc_draws,
    include_sigma_input,
    rng,
    torch,
    device,
) -> dict[str, np.ndarray]:
    """Pool the Gaussians of all mixture members into one density per target.

    Every member counts equally: its weights are divided by the number of
    members, and all M x K Gaussians together are the committee's density
    p(target). Input errors widen each Gaussian, sigma_k^2 + sigma_input,k^2,
    because they blur where its mean lies (the weights are kept as they are).

    prediction is the centre of the most probable peak, not the mean of the
    whole density, which can fall between two peaks; "mean" holds that value.
    The widths split exactly: sigma_total^2 = sigma_model^2 + sigma_learned^2
    + sigma_input^2 is the variance of the density.
    """
    x_mean = np.asarray(preparation.input_mean, dtype=np.float64)
    x_scale = np.asarray(preparation.input_scale, dtype=np.float64)
    y_mean = np.asarray(preparation.target_mean, dtype=np.float64)
    y_scale = np.asarray(preparation.target_scale, dtype=np.float64)
    rows, n_outputs = len(values), architecture.n_outputs
    k, members = architecture.n_components, len(models)
    # (rows, targets, members, Gaussians), in original target units.
    weights = np.empty((rows, n_outputs, members, k))
    means, sigmas = np.empty_like(weights), np.empty_like(weights)
    input_sigmas = np.zeros_like(weights)
    has_errors = bool(np.any(errors > 0))
    normalized = (values - x_mean) / x_scale
    scaled_errors = errors / x_scale
    unit = y_scale[None, :, None]
    for index, model in enumerate(models):
        for start in range(0, rows, preparation.batch_size):
            part = slice(start, min(start + preparation.batch_size, rows))
            x = torch.as_tensor(normalized[part], dtype=torch.float32, device=device)
            with torch.no_grad():
                log_w, mu, sigma = (
                    a.cpu().numpy().astype(np.float64)
                    for a in split_mixture(model(x), architecture)
                )
            member_weights = np.exp(log_w)
            weights[part, :, index] = member_weights / member_weights.sum(
                axis=2, keepdims=True
            )
            means[part, :, index] = mu * unit + y_mean[None, :, None]
            sigmas[part, :, index] = sigma * unit
            if has_errors:
                input_sigmas[part, :, index] = unit * _mixture_input_sigmas(
                    model,
                    normalized[part],
                    scaled_errors[part],
                    architecture,
                    method=sigma_input_method,
                    draws=int(mc_draws),
                    rng=rng,
                    torch=torch,
                    device=device,
                )

    member_mean = np.sum(weights * means, axis=3)
    member_variance = np.sum(
        weights * (np.square(sigmas) + np.square(means - member_mean[..., None])),
        axis=3,
    )
    sigma_input = np.sqrt(np.sum(weights * np.square(input_sigmas), axis=(2, 3)) / members)
    if include_sigma_input:
        sigmas = np.sqrt(np.square(sigmas) + np.square(input_sigmas))
    pooled = (rows, n_outputs, members * k)
    weights = weights.reshape(pooled) / members
    means, sigmas = means.reshape(pooled), sigmas.reshape(pooled)

    result = {
        "sigma_input": sigma_input,
        "sigma_model": member_mean.std(axis=2, ddof=0),
        "sigma_learned": np.sqrt(member_variance.mean(axis=2)),
        "weights": weights,
        "means": means,
        "sigmas": sigmas,
    }
    columns: dict[str, list] = {
        name: []
        for name in ("mean", "sigma_total", "lower_68", "upper_68", "n_peaks")
    }
    peaks = {name: [] for name in ("centre", "probability", "sigma")}
    for target in range(n_outputs):
        density = weights[:, target], means[:, target], sigmas[:, target]
        mean, spread = mixture_moments(*density)
        columns["mean"].append(mean)
        columns["sigma_total"].append(spread)
        columns["lower_68"].append(mixture_quantiles(0.16, *density))
        columns["upper_68"].append(mixture_quantiles(0.84, *density))
        found = find_peaks(*density)
        columns["n_peaks"].append(found["count"])
        for name, values_by_target in peaks.items():
            values_by_target.append(found[name])
    result.update({name: np.stack(parts, axis=1) for name, parts in columns.items()})
    # Shape (rows, targets, MAX_REPORTED_PEAKS), most probable peak first.
    for name, parts in peaks.items():
        result[f"peak_{name}"] = np.stack(parts, axis=1)
    result["prediction"] = result["peak_centre"][:, :, 0]
    return result


def _predict_modern(
    models,
    architecture,
    preparation,
    values,
    errors,
    *,
    sigma_input_method,
    mc_draws,
    include_sigma_input,
    rng,
    torch,
    device,
) -> dict[str, np.ndarray]:
    if architecture.is_mixture:
        return _predict_mixture(
            models,
            architecture,
            preparation,
            values,
            errors,
            sigma_input_method=sigma_input_method,
            mc_draws=mc_draws,
            include_sigma_input=include_sigma_input,
            rng=rng,
            torch=torch,
            device=device,
        )
    x_mean = np.asarray(preparation.input_mean, dtype=np.float64)
    x_scale = np.asarray(preparation.input_scale, dtype=np.float64)
    y_mean = np.asarray(preparation.target_mean, dtype=np.float64)
    y_scale = np.asarray(preparation.target_scale, dtype=np.float64)
    rows = len(values)
    n_outputs = architecture.n_outputs
    has_errors = bool(np.any(errors > 0))
    use_jacobian = has_errors and sigma_input_method == "jacobian"
    member_mu = np.empty((len(models), rows, n_outputs))
    member_sigma = np.empty_like(member_mu)
    jacobian_sum = (
        np.zeros((rows, n_outputs, architecture.n_inputs)) if use_jacobian else None
    )
    normalized = (values - x_mean) / x_scale
    for index, model in enumerate(models):
        for start in range(0, rows, preparation.batch_size):
            stop = min(start + preparation.batch_size, rows)
            x = torch.as_tensor(
                normalized[start:stop], dtype=torch.float32, device=device
            )
            if use_jacobian:
                x = x.detach().requires_grad_(True)
                mu, sigma = split_output(model(x), architecture)
            else:
                with torch.no_grad():
                    mu, sigma = split_output(model(x), architecture)
            member_mu[index, start:stop] = (
                mu.detach().cpu().numpy().astype(np.float64) * y_scale + y_mean
            )
            member_sigma[index, start:stop] = (
                sigma.detach().cpu().numpy().astype(np.float64) * y_scale
            )
            if use_jacobian:
                gradients = []
                for target_index in range(n_outputs):
                    # Derivative of the member mean with respect to each input.
                    gradient = torch.autograd.grad(
                        mu[:, target_index].sum(),
                        x,
                        retain_graph=target_index < n_outputs - 1,
                    )[0]
                    gradients.append(gradient.detach().cpu().numpy())
                jacobian = np.stack(gradients, axis=1).astype(np.float64)
                # Convert from scaled to original input/output units.
                jacobian *= y_scale[None, :, None] / x_scale[None, None, :]
                jacobian_sum[start:stop] += jacobian

    combined = combine_modern_committee(member_mu, member_sigma)
    sigma_input = np.zeros((rows, n_outputs))
    if use_jacobian:
        # As in the legacy committee, member Jacobians are averaged first and
        # independent input errors are then added in quadrature.
        mean_jacobian = jacobian_sum / len(models)
        sigma_input = np.sqrt(
            np.sum(np.square(mean_jacobian * errors[:, None, :]), axis=2)
        )
    elif has_errors:
        sigma_input = _monte_carlo_sigma_input(
            models,
            architecture,
            values,
            errors,
            (x_mean, x_scale, y_mean, y_scale),
            int(mc_draws),
            rng,
            torch,
            device,
        )
    sigma_total = total_uncertainty(
        sigma_input,
        combined["sigma_model"],
        combined["sigma_learned"],
        include_sigma_input=include_sigma_input,
    )
    prediction = combined["prediction"]
    return {
        "prediction": prediction,
        "sigma_input": sigma_input,
        "sigma_model": combined["sigma_model"],
        "sigma_learned": combined["sigma_learned"],
        "sigma_total": sigma_total,
        "lower_68": prediction - sigma_total,
        "upper_68": prediction + sigma_total,
    }


def predict_modern_committee(
    inputs: np.ndarray,
    architecture: Architecture,
    preparation: DataPreparation,
    checkpoint_bytes: bytes,
    *,
    input_errors: np.ndarray | None = None,
    sigma_input_method: str = "jacobian",
    mc_draws: int = 100,
    include_sigma_input: bool = True,
    random_seed=None,
    device: str = "auto",
) -> dict[str, np.ndarray]:
    """Predict with a modern committee and return all uncertainty components.

    Inputs and input errors use the original column units. Returned arrays
    (rows, targets): prediction, sigma_input, sigma_model, sigma_learned,
    sigma_total, lower_68 and upper_68. random_seed makes Monte Carlo draws
    reproducible; it defaults to the data-preparation seed.

    For mixture networks prediction is the centre of the most probable peak
    and lower_68/upper_68 are the 16th and 84th percentiles of the pooled
    density. Extra arrays: mean and n_peaks (rows, targets); peak_centre,
    peak_probability and peak_sigma (rows, targets, peaks), NaN where an
    object has fewer peaks; and the pooled density itself as weights, means
    and sigmas (rows, targets, members x Gaussians).
    """
    values, errors = _validated_inputs(inputs, input_errors, architecture)
    if not len(values):
        raise ValueError("At least one prediction input row is required.")
    method = _check_uncertainty_options(sigma_input_method, mc_draws)
    torch, _ = _torch()
    target_device = _device(torch, device)
    models = _load_modern_members(
        checkpoint_bytes, architecture, preparation, torch, target_device
    )
    rng = np.random.default_rng(
        preparation.random_seed if random_seed is None else random_seed
    )
    return _predict_modern(
        models,
        architecture,
        preparation,
        values,
        errors,
        sigma_input_method=method,
        mc_draws=mc_draws,
        include_sigma_input=include_sigma_input,
        rng=rng,
        torch=torch,
        device=target_device,
    )


MODERN_OUTPUT_SUFFIXES = (
    "prediction",
    "sigma_input",
    "sigma_model",
    "sigma_learned",
    "sigma_total",
    "lower_68",
    "upper_68",
)


def modern_output_columns(architecture: Architecture) -> list[str]:
    """The endings of the prediction CSV columns written for every target."""
    if not architecture.is_mixture:
        return list(MODERN_OUTPUT_SUFFIXES)
    return [
        *MODERN_OUTPUT_SUFFIXES,
        "mean",
        "n_peaks",
        *(
            f"peak{number}{part}"
            for number in range(1, MAX_REPORTED_PEAKS + 1)
            for part in ("", "_probability", "_sigma")
        ),
    ]


def _output_column(result: dict, suffix: str, target: int) -> np.ndarray:
    """One prediction CSV column, by its modern_output_columns ending."""
    if suffix.startswith("peak"):
        number, _, part = suffix.removeprefix("peak").partition("_")
        return result[f"peak_{part or 'centre'}"][:, target, int(number) - 1]
    return result[suffix][:, target]


MAX_DENSITY_EXAMPLES = 4


def _density_example(result: dict, row: int, target: int, architecture) -> dict:
    """One predicted object ready for drawing: its curve, mean and peaks."""
    return describe_density(
        architecture.target_columns[target],
        *(result[name][row, target] for name in ("weights", "means", "sigmas")),
    )


def pdf_columns(architecture: Architecture, members: int) -> list[str]:
    """Column names of the PDF file: weight, mean and sigma of each Gaussian."""
    return [
        f"{target}_{part}{number}"
        for target in architecture.target_columns
        for number in range(1, members * architecture.n_components + 1)
        for part in ("weight", "mean", "sigma")
    ]


def pdf_row_curves(header: list[str], line: list) -> list[dict]:
    """The curves of one line of a PDF file, one per target.

    header and line are the file's first line and the object's line, both
    including the first column (source_row or the index column). Also lists
    each Gaussian of the mixture under "gaussians", with its own share of the
    density at the curve's x values.
    """
    columns = header[1:]
    targets = [name[: -len("_weight1")] for name in columns if name.endswith("_weight1")]
    names = [
        f"{target}_{part}{number}"
        for target in targets
        for number in range(1, len(columns) // (3 * len(targets)) + 1)
        for part in ("weight", "mean", "sigma")
    ]
    if not targets or columns != names:
        raise ValueError(
            "This is not a full PDF file. Choose a pdf_<time>.csv file written by "
            "the Predict step (its columns are source_row or your index column, then "
            "<target>_weight1, <target>_mean1, <target>_sigma1 and so on)."
        )
    if len(line) != len(header):
        raise ValueError("This row does not have a value in every column.")
    try:
        values = np.array(line[1:], dtype=np.float64)
    except ValueError:
        raise ValueError("This row holds a value that is not a number.") from None
    curves = []
    for target, table in zip(targets, values.reshape(len(targets), -1, 3)):
        weights, means, sigmas = table.T
        if not np.isfinite(table).all() or (sigmas <= 0).any() or (weights < 0).any():
            raise ValueError("This row holds a weight, mean or sigma that is not valid.")
        curve = describe_density(target, weights, means, sigmas)
        x = np.array(curve["x"])[None, :]
        curve["gaussians"] = [
            {
                "weight": float(w),
                "mean": float(m),
                "sigma": float(s),
                "density": mixture_pdf(x, *np.array([[[w]], [[m]], [[s]]]))[0].tolist(),
            }
            for w, m, s in table
        ]
        curves.append(curve)
    return curves


def read_pdf_row(path: str | Path, row: int | str) -> list[dict] | None:
    """The curves of one object of a PDF file, one per target.

    row is the value in the file's first column: the catalogue row, or the
    object's index when an index column was chosen (the first match if it is
    repeated). None if it is not in the file. See write_modern_predictions_csv.
    """
    wanted = str(row)
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        for line in reader:
            if line and line[0] == wanted:
                return pdf_row_curves(header, line)
    return None


def write_modern_predictions_csv(
    source: str | Path | BinaryIO,
    output_path: str | Path,
    architecture: Architecture,
    preparation: DataPreparation,
    checkpoint_bytes: bytes,
    *,
    error_columns: dict[str, str] | None = None,
    index_column: str | None = None,
    sigma_input_method: str = "jacobian",
    mc_draws: int = 100,
    include_sigma_input: bool = True,
    random_seed=None,
    separator: str = ",",
    device: str = "auto",
    pdf_path: str | Path | None = None,
) -> dict[str, Any]:
    """Write modern-committee predictions and uncertainties in chunks.

    Columns: source_row, then for each target <target>_prediction,
    _sigma_input, _sigma_model, _sigma_learned, _sigma_total, _lower_68 and
    _upper_68. Rows with invalid inputs or invalid mapped errors are skipped.
    Mixture networks add <target>_mean, _n_peaks and, for up to three peaks,
    _peak1, _peak1_probability, _peak1_sigma and so on (blank when absent);
    the returned "multi_peak_rows" counts rows with more than one peak and
    "density_examples" holds a few curves for drawing: the first objects with
    several peaks, or the first objects of all if none has several.

    index_column names a catalogue column, such as an object ID, whose values
    replace source_row as the first column of the files. They are copied as
    text. The result then also counts the rows whose value is blank or repeated.

    pdf_path (mixture networks only) also saves the full density of every
    object: source_row, then <target>_weight1, _mean1, _sigma1, _weight2 and so
    on, the Gaussians whose sum is the density. Read one back with
    read_pdf_row.
    """
    method = _check_uncertainty_options(sigma_input_method, mc_draws)
    error_columns = dict(error_columns or {})
    unknown_inputs = set(error_columns).difference(architecture.input_columns)
    if unknown_inputs:
        raise ValueError(
            "Error mappings refer to non-input columns: "
            + ", ".join(sorted(unknown_inputs))
        )
    torch, _ = _torch()
    target_device = _device(torch, device)
    if pdf_path is not None and not architecture.is_mixture:
        raise ValueError("Only mixture networks have a density file to save.")
    models = _load_modern_members(
        checkpoint_bytes, architecture, preparation, torch, target_device
    )
    base_seed = preparation.random_seed if random_seed is None else int(random_seed)
    if hasattr(source, "seek"):
        source.seek(0)
    naming = PredictionIndex(source, separator, index_column)
    reader = pd.read_csv(
        source,
        sep=separator,
        chunksize=preparation.rows_per_batch,
        **naming.read_options,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    header = True
    suffixes = modern_output_columns(architecture)
    multi_peak_rows = 0
    several: list[dict] = []
    first: list[dict] = []
    try:
        text = {"mode": "w", "encoding": "utf-8", "newline": ""}
        pdf_target = Path(pdf_path or os.devnull)
        with output.open(**text) as handle, pdf_target.open(**text) as pdf_handle:
            for chunk_index, chunk in enumerate(reader):
                chunk.columns = [str(c).lstrip("#").strip() for c in chunk.columns]
                if len(set(chunk.columns)) != len(chunk.columns):
                    raise ValueError(
                        "Prediction column names must be unique after removing a leading #."
                    )
                needed = list(architecture.input_columns) + list(error_columns.values())
                missing = [name for name in needed if name not in chunk.columns]
                if missing:
                    raise ValueError(
                        "Missing input/error columns: " + ", ".join(missing)
                    )
                x = (
                    chunk.loc[:, list(architecture.input_columns)]
                    .apply(pd.to_numeric, errors="coerce")
                    .to_numpy(dtype=np.float64, na_value=np.nan)
                )
                valid = np.isfinite(x).all(axis=1)
                errors = np.zeros_like(x)
                for index, name in enumerate(architecture.input_columns):
                    error_name = error_columns.get(name)
                    if error_name:
                        column = pd.to_numeric(
                            chunk[error_name], errors="coerce"
                        ).to_numpy(dtype=np.float64)
                        valid &= np.isfinite(column) & (column >= 0)
                        errors[:, index] = np.where(np.isfinite(column), column, 0.0)
                row_numbers, labels = naming.values(chunk, valid)
                if not len(row_numbers):
                    skipped += len(chunk)
                    continue
                result = _predict_modern(
                    models,
                    architecture,
                    preparation,
                    x[valid],
                    errors[valid],
                    sigma_input_method=method,
                    mc_draws=mc_draws,
                    include_sigma_input=include_sigma_input,
                    # One reproducible random stream per chunk.
                    rng=np.random.default_rng([base_seed, chunk_index]),
                    torch=torch,
                    device=target_device,
                )
                frame = pd.DataFrame()
                for target_index, target in enumerate(architecture.target_columns):
                    for suffix in suffixes:
                        frame[f"{target}_{suffix}"] = _output_column(
                            result, suffix, target_index
                        )
                naming.add_to(frame, labels)
                if architecture.is_mixture:
                    multi_peak_rows += int((result["n_peaks"] > 1).any(axis=1).sum())
                    for examples, chosen in (
                        (several, result["n_peaks"] > 1),
                        (first, result["n_peaks"] == 1),
                    ):
                        missing_examples = MAX_DENSITY_EXAMPLES - len(examples)
                        for row, target_index in np.argwhere(chosen)[:missing_examples]:
                            examples.append(
                                {
                                    **_density_example(
                                        result, row, target_index, architecture
                                    ),
                                    "source_row": int(row_numbers[row]),
                                    **({"index": labels[row]} if naming.column else {}),
                                }
                            )
                    if pdf_path is not None:
                        parts = [result[n] for n in ("weights", "means", "sigmas")]
                        # (rows, targets, Gaussians, 3) flattened row by row.
                        table = np.stack(parts, axis=3).reshape(len(row_numbers), -1)
                        pdf = pd.DataFrame(
                            table, columns=pdf_columns(architecture, len(models))
                        )
                        naming.add_to(pdf, labels)
                        pdf.to_csv(
                            pdf_handle,
                            index=False,
                            header=header,
                            lineterminator="\n",
                            float_format="%.7g",
                        )
                frame.to_csv(handle, index=False, header=header, lineterminator="\n")
                header = False
                written += len(frame)
                skipped += len(chunk) - len(frame)
    finally:
        reader.close()
    if not written:
        raise ValueError(
            "The prediction catalogue has no rows with valid inputs and errors."
        )
    return {
        "path": str(output.resolve()),
        "predicted_rows": written,
        "skipped_rows": skipped,
        **naming.summary(),
        **(
            {
                "multi_peak_rows": multi_peak_rows,
                "density_examples": several or first,
            }
            if architecture.is_mixture
            else {}
        ),
    }


def _add_mixture_scores(sums: dict, result: dict, actual: np.ndarray) -> None:
    """Add one batch to the scores that only mixture networks have."""
    sums["mean_sqerr"] += np.square(result["mean"] - actual).sum(axis=0)
    sums["multi_peak"] += (result["n_peaks"] > 1).sum(axis=0)
    z = (actual - result["mean"]) / result["sigma_total"]
    sums["nll_one_gaussian"] += (
        0.5 * np.square(z) + np.log(result["sigma_total"]) + 0.5 * np.log(2 * np.pi)
    ).sum(axis=0)
    for target in range(actual.shape[1]):
        density = [result[name][:, target] for name in ("weights", "means", "sigmas")]
        sums["nll"][target] -= mixture_log_pdf(actual[:, target], *density).sum()


def _collect_density_examples(examples, result, actual, architecture) -> None:
    """Keep the first evaluated objects with several peaks, for drawing.

    They are taken in catalogue order, not picked by how well they turned out.
    """
    for row, target in np.argwhere(result["n_peaks"] > 1):
        if len(examples) >= MAX_DENSITY_EXAMPLES:
            return
        example = _density_example(result, row, target, architecture)
        examples.append({**example, "truth": float(actual[row, target])})


def evaluate_modern_committee(
    source: str | Path | BinaryIO,
    architecture: Architecture,
    preparation: DataPreparation,
    checkpoint_bytes: bytes,
    *,
    split: str = "test",
    error_columns: dict[str, str] | None = None,
    sigma_input_method: str = "jacobian",
    mc_draws: int = 100,
    include_sigma_input: bool = True,
    random_seed=None,
    separator: str = ",",
    device: str = "auto",
) -> pd.DataFrame:
    """Evaluate a modern committee, including the 68% coverage check.

    coverage_68 is the fraction of objects whose true value lies within
    prediction +/- sigma_total; it should be close to 0.68 when the
    uncertainties are well sized. sigma_input needs mapped error columns in
    the evaluated catalogue; without them it is zero.

    For mixture networks MAE, RMSE and R2 use the prediction (the most
    probable peak) and coverage_68 the 16th to 84th percentiles. Added:
    RMSE_of_mean (error of the mean of the whole density), multi_peak_percent
    (objects with more than one peak), NLL (minus the mean log density at the
    true value, lower is better) and NLL_one_gaussian (the same with one
    Gaussian of equal mean and sigma_total: what the peaks add). A few of the
    evaluated objects with several peaks are kept for drawing in the table's
    ``attrs["density_examples"]``.
    """
    if split not in {"train", "validation", "test"}:
        raise ValueError("Choose train, validation, or test.")
    method = _check_uncertainty_options(sigma_input_method, mc_draws)
    error_columns = dict(error_columns or {})
    torch, _ = _torch()
    target_device = _device(torch, device)
    models = _load_modern_members(
        checkpoint_bytes, architecture, preparation, torch, target_device
    )
    base_seed = preparation.random_seed if random_seed is None else int(random_seed)
    x_mean = np.asarray(preparation.input_mean, dtype=np.float64)
    x_scale = np.asarray(preparation.input_scale, dtype=np.float64)
    y_mean = np.asarray(preparation.target_mean, dtype=np.float64)
    y_scale = np.asarray(preparation.target_scale, dtype=np.float64)
    n_outputs = architecture.n_outputs
    count = 0
    sums = {
        name: np.zeros(n_outputs)
        for name in (
            "y",
            "y2",
            "abs",
            "sqerr",
            "covered",
            "sigma_input",
            "sigma_model",
            "sigma_learned",
            "sigma_total",
            "mean_sqerr",
            "multi_peak",
            "nll",
            "nll_one_gaussian",
        )
    }
    examples: list[dict] = []
    for batch_index, batch in enumerate(
        iter_prepared_batches(
            source,
            preparation,
            split=split,
            separator=separator,
            shuffle_seed=None,
            error_columns=error_columns or None,
        )
    ):
        if not len(batch[0]):
            continue
        x_raw = batch[0] * x_scale + x_mean
        actual = batch[1] * y_scale + y_mean
        errors = batch[2] * x_scale if error_columns else np.zeros_like(x_raw)
        result = _predict_modern(
            models,
            architecture,
            preparation,
            x_raw,
            errors,
            sigma_input_method=method,
            mc_draws=mc_draws,
            include_sigma_input=include_sigma_input,
            rng=np.random.default_rng([base_seed, batch_index]),
            torch=torch,
            device=target_device,
        )
        error = result["prediction"] - actual
        count += len(actual)
        sums["y"] += actual.sum(axis=0)
        sums["y2"] += np.square(actual).sum(axis=0)
        sums["abs"] += np.abs(error).sum(axis=0)
        sums["sqerr"] += np.square(error).sum(axis=0)
        if architecture.is_mixture:
            inside = (actual >= result["lower_68"]) & (actual <= result["upper_68"])
            sums["covered"] += inside.sum(axis=0)
            _add_mixture_scores(sums, result, actual)
            _collect_density_examples(examples, result, actual, architecture)
        else:
            sums["covered"] += (np.abs(error) <= result["sigma_total"]).sum(axis=0)
        for name in ("sigma_input", "sigma_model", "sigma_learned", "sigma_total"):
            sums[name] += result[name].sum(axis=0)
    if not count:
        raise ValueError(f"The {split} split has no rows to evaluate.")
    total = np.maximum(sums["y2"] - np.square(sums["y"]) / count, 0.0)
    rows = []
    for i, name in enumerate(architecture.target_columns):
        rows.append(
            {
                "target": name,
                "rows": count,
                "MAE": sums["abs"][i] / count,
                "RMSE": float(np.sqrt(sums["sqerr"][i] / count)),
                "R2": 1.0 - sums["sqerr"][i] / total[i]
                if total[i] > 0
                else float("nan"),
                "mean_sigma_input": sums["sigma_input"][i] / count,
                "mean_sigma_model": sums["sigma_model"][i] / count,
                "mean_sigma_learned": sums["sigma_learned"][i] / count,
                "mean_sigma_total": sums["sigma_total"][i] / count,
                "coverage_68": sums["covered"][i] / count,
                **(
                    {
                        "multi_peak_percent": 100.0 * sums["multi_peak"][i] / count,
                        "RMSE_of_mean": float(np.sqrt(sums["mean_sqerr"][i] / count)),
                        "NLL": sums["nll"][i] / count,
                        "NLL_one_gaussian": sums["nll_one_gaussian"][i] / count,
                    }
                    if architecture.is_mixture
                    else {}
                ),
                "sigma_input_method": method
                if error_columns
                else "none (no errors mapped)",
                "sigma_input_in_total": bool(include_sigma_input),
            }
        )
    report = pd.DataFrame(rows)
    if architecture.is_mixture:
        report.attrs["density_examples"] = examples
    return report
