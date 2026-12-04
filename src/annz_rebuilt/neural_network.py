"""Build, train, evaluate and use one neural network.

Reading guide (see docs/ML_GUIDE.md for the ideas behind each step):

* build_network        - stack of layers: inputs -> hidden layers -> outputs.
* split_output         - for Gaussian networks, split raw output into mean and width.
* train_model          - entry point; sends the work to Adam or legacy vmmin.
    _train_adam        - the epoch loop for Adam, built from the helpers below:
      _start_or_resume_adam, _run_one_adam_epoch, _BestModelTracker
    _train_vmmin       - the legacy ANNzPlus variable-metric optimiser.
* evaluate_model       - error metrics (MAE, RMSE, R2, Q2, photo-z) on a split.
* predict_single       - predictions plus Jacobian input-error propagation.
* write_predictions_csv - predict a whole catalogue chunk by chunk.

All data inside the network is in "scaled" units: each column has its
training mean subtracted and is divided by its training standard deviation.
Results are converted back to the original units before they are returned.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import BinaryIO, Callable

import numpy as np
import pandas as pd

from .architecture import Architecture
from .data_preparation import DataPreparation, iter_prepared_batches

# Smallest learned width (in scaled target units) a Gaussian network can output.
SIGMA_FLOOR = 1e-6


def _torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError(
            "Install the dependencies in requirements.txt to train a network."
        ) from exc
    return torch, nn


def _device(torch, requested: str):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was selected but no CUDA GPU is available.")
    return torch.device(requested)


def build_network(architecture: Architecture):
    """Make a fully connected regression network from the saved layer settings."""
    _, nn = _torch()
    activations = {
        "leaky_relu": lambda: nn.LeakyReLU(0.01),
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
        "mish": nn.Mish,
        "softplus": nn.Softplus,
        "silu": nn.SiLU,
    }
    layers = []
    width = architecture.n_inputs
    for next_width, activation_name in zip(
        architecture.hidden_layers, architecture.effective_activations
    ):
        if activation_name not in activations:
            raise ValueError(f"Unsupported activation: {activation_name}")
        # nn.Linear creates a fully connected layer; the activation adds a non-linear transformation.
        layers.extend((nn.Linear(width, next_width), activations[activation_name]()))
        width = next_width
    # Point networks output one value per target. Gaussian networks output two:
    # the first block is the mean, the second becomes the learned width.
    layers.append(nn.Linear(width, architecture.n_network_outputs))
    # Sequential chains the layer objects in order to form the network forward pass.
    return nn.Sequential(*layers)


def split_output(raw, architecture: Architecture):
    """Return (mean, learned sigma) from raw network output, in scaled units.

    For point networks sigma is None. For Gaussian networks softplus keeps the
    width positive and SIGMA_FLOOR keeps it away from zero.
    """
    if not architecture.is_probabilistic:
        return raw, None
    _, nn = _torch()
    n = architecture.n_outputs
    sigma = nn.functional.softplus(raw[:, n:]) + SIGMA_FLOOR
    return raw[:, :n], sigma


def _gaussian_nll(mu, target, sigma, reduction: str = "mean"):
    """Gaussian negative log-likelihood without the constant log(2*pi) term."""
    _, nn = _torch()
    return nn.functional.gaussian_nll_loss(
        mu, target, sigma.square(), full=False, eps=SIGMA_FLOOR**2, reduction=reduction
    )


def _signature(architecture: Architecture, preparation: DataPreparation) -> str:
    config = {
        "architecture": architecture.to_config_dict(),
        "preparation": preparation.to_config_dict(),
    }
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def _read_checkpoint(blob: bytes, torch, device, signature: str):
    try:
        state = torch.load(io.BytesIO(blob), map_location=device, weights_only=True)
    except Exception as exc:
        raise ValueError("Could not read this model checkpoint.") from exc
    if not isinstance(state, dict):
        raise ValueError("The checkpoint has an invalid structure.")
    if state.get("signature") != signature:
        raise ValueError(
            "Checkpoint settings do not match this network and prepared dataset."
        )
    return state


def _pack_checkpoint(
    torch,
    model,
    optimizer,
    epoch: int,
    signature: str,
    history: list[dict],
    optimizer_name: str = "adam",
    extra_state: dict | None = None,
) -> bytes:
    buffer = io.BytesIO()
    state = {
        "format_version": 1,
        "epoch": epoch,
        "signature": signature,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "optimizer_name": optimizer_name,
        "history": history,
    }
    if extra_state:
        state.update(extra_state)
    torch.save(state, buffer)
    return buffer.getvalue()


def _restore_model(blob: bytes, architecture, preparation, torch, device):
    signature = _signature(architecture, preparation)
    state = _read_checkpoint(blob, torch, device, signature)
    model = build_network(architecture).to(device)
    model.load_state_dict(state["model_state"])
    model.eval()
    return model, state


def _validation_losses(
    model, source, preparation, separator, torch, device, architecture=None
) -> tuple[float | None, float | None]:
    """Return validation (MSE of the mean, Gaussian NLL or None)."""
    probabilistic = architecture is not None and architecture.is_probabilistic
    total = 0.0
    nll_total = 0.0
    rows = 0
    model.eval()
    with torch.no_grad():
        for x_np, y_np in iter_prepared_batches(
            source, preparation, split="validation", separator=separator
        ):
            if not len(x_np):
                continue
            parameter_dtype = next(model.parameters()).dtype
            x = torch.as_tensor(x_np, dtype=parameter_dtype, device=device)
            y = torch.as_tensor(y_np, dtype=parameter_dtype, device=device)
            raw = model(x)
            if probabilistic:
                mu, sigma = split_output(raw, architecture)
                nll_total += _gaussian_nll(mu, y, sigma, reduction="sum").item()
            else:
                mu = raw
            total += torch.square(mu - y).sum().item()
            rows += len(x_np)
    if not rows:
        return None, None
    values = rows * len(preparation.target_columns)
    return total / values, (nll_total / values if probabilistic else None)


def _validation_loss(
    model, source, preparation, separator, torch, device
) -> float | None:
    """Validation MSE for point networks (used by Adam point training and vmmin)."""
    return _validation_losses(model, source, preparation, separator, torch, device)[0]


def train_model(
    source: str | Path | BinaryIO,
    architecture: Architecture,
    preparation: DataPreparation,
    *,
    epochs: int = 10,
    learning_rate: float = 0.001,
    optimizer_name: str = "adam",
    checkpoint_bytes: bytes | None = None,
    separator: str = ",",
    device: str = "auto",
    early_stopping_patience: int | None = None,
    initialization_seed: int | None = None,
    on_epoch: Callable[[dict], None] | None = None,
    input_noise_columns: dict[str, str] | None = None,
) -> dict:
    """Dispatch training to Adam or the legacy ANNzPlus vmmin implementation.

    Gaussian (probabilistic) networks and training-input noise are Adam-only.
    input_noise_columns maps model input names to 1-sigma error columns; when
    given, Gaussian noise with those widths is added to the training inputs and
    redrawn every epoch.
    """
    optimizer_name = str(optimizer_name).strip().lower()
    if optimizer_name not in {"adam", "vmmin"}:
        raise ValueError("Choose either Adam or legacy ANNzPlus vmmin.")
    if epochs < 1:
        raise ValueError("Maximum training iterations must be positive.")
    if tuple(architecture.input_columns) != preparation.input_columns:
        raise ValueError("Network inputs do not match the prepared data.")
    if tuple(architecture.target_columns) != preparation.target_columns:
        raise ValueError("Network targets do not match the prepared data.")
    if early_stopping_patience is not None and early_stopping_patience < 1:
        raise ValueError("Early-stopping patience must be at least one.")
    input_noise_columns = dict(input_noise_columns or {})
    unknown_noise = set(input_noise_columns).difference(architecture.input_columns)
    if unknown_noise:
        raise ValueError(
            "Input-noise mappings refer to non-input columns: "
            + ", ".join(sorted(unknown_noise))
        )
    if optimizer_name == "vmmin" and architecture.is_probabilistic:
        raise ValueError(
            "Gaussian (mean + learned width) networks are trained with Adam only. "
            "Choose Adam or a point-output network for legacy vmmin."
        )
    if optimizer_name == "vmmin" and input_noise_columns:
        raise ValueError("Training-input noise is only available with Adam.")
    if optimizer_name == "adam":
        return _train_adam(
            source,
            architecture,
            preparation,
            epochs=epochs,
            learning_rate=learning_rate,
            checkpoint_bytes=checkpoint_bytes,
            separator=separator,
            device=device,
            early_stopping_patience=early_stopping_patience,
            initialization_seed=initialization_seed,
            on_epoch=on_epoch,
            input_noise_columns=input_noise_columns,
        )
    elif optimizer_name == "vmmin":
        return _train_vmmin(
            source,
            architecture,
            preparation,
            epochs=epochs,
            checkpoint_bytes=checkpoint_bytes,
            separator=separator,
            device=device,
            early_stopping_patience=early_stopping_patience,
            initialization_seed=initialization_seed,
            on_epoch=on_epoch,
        )


def _check_adam_settings(learning_rate, early_stopping_patience, preparation) -> None:
    """Reject settings that would make Adam training meaningless."""
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be positive and finite.")
    if early_stopping_patience is not None and preparation.validation_fraction <= 0:
        raise ValueError("Early stopping requires a non-empty validation split.")


def _start_or_resume_adam(
    checkpoint_bytes, model, optimizer, learning_rate, torch, device, signature
) -> dict:
    """Prepare the starting point for Adam training.

    Without a checkpoint we start from the freshly initialised weights. With an
    Adam checkpoint we restore weights, optimiser memory and history, so the
    run continues where it stopped. With a vmmin checkpoint we keep only the
    weights and start a fresh Adam history.
    """
    if not checkpoint_bytes:
        start = _pack_checkpoint(torch, model, optimizer, 0, signature, [], "adam")
        return {"history": [], "epoch": 0, "best_epoch": 0, "checkpoint": start}

    state = _read_checkpoint(checkpoint_bytes, torch, device, signature)
    model.load_state_dict(state["model_state"])
    if state.get("optimizer_name", "adam") == "adam":
        optimizer.load_state_dict(state["optimizer_state"])
        epoch = int(state["epoch"])
        resumed = {
            "history": list(state.get("history", [])),
            "epoch": epoch,
            "best_epoch": int(state.get("best_epoch", epoch)),
            "checkpoint": checkpoint_bytes,
        }
    else:
        # Keep the trained weights, but give Adam a clean start after a switch.
        start = _pack_checkpoint(torch, model, optimizer, 0, signature, [], "adam")
        resumed = {"history": [], "epoch": 0, "best_epoch": 0, "checkpoint": start}
    # The learning rate chosen now wins over the one stored in the checkpoint.
    for parameter_group in optimizer.param_groups:
        parameter_group["lr"] = learning_rate
    return resumed


def _run_one_adam_epoch(
    model,
    optimizer,
    architecture,
    source,
    preparation,
    *,
    epoch,
    separator,
    torch,
    nn,
    device,
    noise_columns,
    noise_seed,
) -> float:
    """Show every training row to the network once and return the mean loss.

    The training split is read in mini-batches. For each mini-batch the
    network predicts, the loss measures how wrong it was, backward() works out
    which direction to move each weight, and optimizer.step() moves them.
    """
    model.train()
    loss_sum = 0.0
    row_count = 0
    # A fresh, reproducible noise stream for every (seed, epoch) pair.
    noise_rng = np.random.default_rng([noise_seed, epoch]) if noise_columns else None
    for batch in iter_prepared_batches(
        source,
        preparation,
        split="train",
        separator=separator,
        shuffle_seed=preparation.random_seed + epoch,
        error_columns=noise_columns or None,
    ):
        inputs_scaled, targets_scaled = batch[0], batch[1]
        if not len(inputs_scaled):
            continue
        if noise_rng is not None:
            # batch[2] holds 1-sigma input errors already in scaled units.
            inputs_scaled = (
                inputs_scaled
                + noise_rng.standard_normal(inputs_scaled.shape) * batch[2]
            )
        x = torch.as_tensor(inputs_scaled, dtype=torch.float32, device=device)
        y = torch.as_tensor(targets_scaled, dtype=torch.float32, device=device)
        # Clear gradients from the previous mini-batch; PyTorch otherwise adds them up.
        optimizer.zero_grad(set_to_none=True)
        if architecture.is_probabilistic:
            # Gaussian NLL trains both the mean and the learned width.
            mu, sigma = split_output(model(x), architecture)
            loss = _gaussian_nll(mu, y, sigma)
        else:
            # Mean squared difference between predictions and known targets.
            loss = nn.functional.mse_loss(model(x), y)
        # backward() uses automatic differentiation to find each weight's gradient.
        loss.backward()
        # step() nudges every weight a little in the direction that lowers the loss.
        optimizer.step()
        # The loss is already a mean over rows and targets, so weight it by rows.
        loss_sum += loss.detach().item() * len(inputs_scaled)
        row_count += len(inputs_scaled)
    if row_count == 0:
        raise ValueError("The training split contains no usable rows.")
    return loss_sum / row_count


class _BestModelTracker:
    """Remember the checkpoint with the lowest validation score seen so far."""

    def __init__(self, initial_score, best_epoch, checkpoint):
        self.score = initial_score if initial_score is not None else float("inf")
        self.epoch = best_epoch
        self.checkpoint = checkpoint

    @property
    def has_score(self) -> bool:
        return self.score < float("inf")

    def offer(self, epoch, score, checkpoint) -> bool:
        """Keep this epoch if it beats the best score; return True if it did."""
        if score is not None and score < self.score:
            self.score, self.epoch, self.checkpoint = score, epoch, checkpoint
            return True
        return False


def _train_adam(
    source,
    architecture,
    preparation,
    *,
    epochs,
    learning_rate,
    checkpoint_bytes,
    separator,
    device,
    early_stopping_patience,
    initialization_seed,
    on_epoch,
    input_noise_columns=None,
) -> dict:
    """Train the network with PyTorch's mini-batch Adam optimiser.

    Each epoch: (1) run every training mini-batch through the network and
    update the weights, (2) score the network on the validation split,
    (3) remember the best-scoring weights, (4) optionally stop early when the
    validation score has not improved for `early_stopping_patience` epochs.

    Point networks minimise MSE. Gaussian networks minimise the Gaussian
    negative log-likelihood, and the best epoch is chosen by validation NLL.
    The returned checkpoint holds the best weights but the full history.
    """
    _check_adam_settings(learning_rate, early_stopping_patience, preparation)
    torch, nn = _torch()
    target_device = _device(torch, device)
    seed = (
        preparation.random_seed
        if initialization_seed is None
        else int(initialization_seed)
    )
    # The seed fixes the random starting weights, so runs are repeatable.
    torch.manual_seed(seed)
    model = build_network(architecture).to(target_device)
    # Adam adjusts every weight and bias returned by model.parameters().
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    signature = _signature(architecture, preparation)
    start = _start_or_resume_adam(
        checkpoint_bytes,
        model,
        optimizer,
        learning_rate,
        torch,
        target_device,
        signature,
    )
    history = start["history"]

    def score_on_validation():
        """Return (selection score, validation MSE) for the current weights."""
        if not architecture.is_probabilistic:
            mse = _validation_loss(
                model, source, preparation, separator, torch, target_device
            )
            return mse, mse
        mse, nll = _validation_losses(
            model, source, preparation, separator, torch, target_device, architecture
        )
        return nll, mse

    best = _BestModelTracker(
        score_on_validation()[0], start["best_epoch"], start["checkpoint"]
    )
    latest = start["checkpoint"]
    epochs_without_improvement = 0
    stopped_early = False
    completed_epoch = start["epoch"]
    for epoch in range(start["epoch"] + 1, start["epoch"] + epochs + 1):
        training_loss = _run_one_adam_epoch(
            model,
            optimizer,
            architecture,
            source,
            preparation,
            epoch=epoch,
            separator=separator,
            torch=torch,
            nn=nn,
            device=target_device,
            noise_columns=dict(input_noise_columns or {}),
            noise_seed=seed,
        )
        validation_loss, validation_mse = score_on_validation()
        record = {
            "epoch": epoch,
            "training_loss": training_loss,
            "validation_loss": validation_loss,
        }
        if architecture.is_probabilistic:
            record["loss_type"] = "gaussian_nll"
            record["validation_mse"] = validation_mse
        history.append(record)
        latest = _pack_checkpoint(
            torch, model, optimizer, epoch, signature, history, "adam"
        )
        completed_epoch = epoch
        if best.offer(epoch, validation_loss, latest):
            epochs_without_improvement = 0
        elif early_stopping_patience is not None and validation_loss is not None:
            epochs_without_improvement += 1
        if on_epoch:
            on_epoch(
                {**record, "checkpoint_bytes": latest, "device": str(target_device)}
            )
        if (
            early_stopping_patience is not None
            and validation_loss is not None
            and epochs_without_improvement >= early_stopping_patience
        ):
            stopped_early = True
            break

    # Return the best-validation weights (or the last ones if there is no
    # validation split), packed with the complete history of this run.
    selected_state = _read_checkpoint(
        best.checkpoint if best.has_score else latest,
        torch,
        target_device,
        signature,
    )
    model.load_state_dict(selected_state["model_state"])
    if selected_state.get("optimizer_state") is not None:
        optimizer.load_state_dict(selected_state["optimizer_state"])
    best_epoch = best.epoch if best.has_score else completed_epoch
    return {
        "checkpoint_bytes": _pack_checkpoint(
            torch,
            model,
            optimizer,
            completed_epoch,
            signature,
            history,
            "adam",
            {"best_epoch": best_epoch},
        ),
        "history": pd.DataFrame(history),
        "completed_epoch": completed_epoch,
        "best_epoch": best_epoch,
        "best_validation_loss": best.score if best.has_score else None,
        "stopped_early": stopped_early,
        "device": str(target_device),
    }


def evaluate_model(
    source: str | Path | BinaryIO,
    architecture: Architecture,
    preparation: DataPreparation,
    checkpoint_bytes: bytes,
    *,
    split: str = "test",
    separator: str = ",",
    device: str = "auto",
    redshift_targets: tuple[str, ...] | list[str] | None = None,
) -> pd.DataFrame:
    """Calculate predictive Q2, R2, MAE/RMSE and ANNz+ photo-z metrics.

    Q2 uses the training-target mean as its reference (external predictive
    coefficient of determination). R2 uses the evaluated split's own mean.
    Photo-z metrics are calculated only for explicitly selected redshift
    targets, or automatically for conventional redshift column names.
    """
    if split not in {"train", "validation", "test"}:
        raise ValueError("Choose train, validation, or test.")
    aliases = {"z", "redshift", "z_spec", "zspec", "specz", "spec_z"}
    if redshift_targets is None:
        photoz_names = {
            name
            for name in architecture.target_columns
            if name.strip().lower() in aliases
        }
    else:
        photoz_names = set(redshift_targets)
        unknown = photoz_names.difference(architecture.target_columns)
        if unknown:
            raise ValueError(
                "Redshift metrics requested for non-target columns: "
                + ", ".join(sorted(unknown))
            )
    torch, _ = _torch()
    target_device = _device(torch, device)
    model, _ = _restore_model(
        checkpoint_bytes, architecture, preparation, torch, target_device
    )
    count = 0
    mean = np.asarray(preparation.target_mean, dtype=np.float64)
    scale = np.asarray(preparation.target_scale, dtype=np.float64)
    sums = np.zeros(architecture.n_outputs)
    squares = np.zeros(architecture.n_outputs)
    abs_error = np.zeros(architecture.n_outputs)
    sq_error = np.zeros(architecture.n_outputs)
    photoz_residuals = {name: [] for name in photoz_names}
    outlier_counts = {name: 0 for name in photoz_names}
    with torch.no_grad():
        for x_np, y_scaled in iter_prepared_batches(
            source, preparation, split=split, separator=separator
        ):
            if not len(x_np):
                continue
            x = torch.as_tensor(x_np, dtype=torch.float32, device=target_device)
            mu, _ = split_output(model(x), architecture)
            predicted = mu.cpu().numpy().astype(np.float64) * scale + mean
            actual = np.asarray(y_scaled, dtype=np.float64) * scale + mean
            error = predicted - actual
            count += len(actual)
            sums += actual.sum(axis=0)
            squares += np.square(actual).sum(axis=0)
            abs_error += np.abs(error).sum(axis=0)
            sq_error += np.square(error).sum(axis=0)
            for i, name in enumerate(architecture.target_columns):
                if name in photoz_names:
                    denominator = 1.0 + actual[:, i]
                    if np.any(denominator <= 0.0):
                        raise ValueError(
                            f"Cannot calculate normalized photo-z metrics for {name!r}: "
                            "target redshift must be greater than -1."
                        )
                    delta = error[:, i] / denominator
                    photoz_residuals[name].append(delta)
                    outlier_counts[name] += int(np.count_nonzero(np.abs(delta) >= 0.15))
    if count == 0:
        raise ValueError(f"The {split} split has no rows to evaluate.")
    split_total = np.maximum(squares - np.square(sums) / count, 0.0)
    # External predictive Q2 is referenced to the training-set target mean.
    q2_total = np.maximum(squares - 2.0 * mean * sums + count * np.square(mean), 0.0)
    result = []
    for i, name in enumerate(architecture.target_columns):
        row = {
            "target": name,
            "rows": count,
            "MAE": abs_error[i] / count,
            "RMSE": np.sqrt(sq_error[i] / count),
            "R2": 1 - sq_error[i] / split_total[i]
            if split_total[i] > 0
            else float("nan"),
            "Q2": 1 - sq_error[i] / q2_total[i] if q2_total[i] > 0 else float("nan"),
        }
        if name in photoz_names:
            delta = np.concatenate(photoz_residuals[name])
            row.update(
                {
                    "sigma_RMS": float(np.sqrt(np.mean(np.square(delta)))),
                    "sigma_68": float(
                        (np.quantile(delta, 0.841) - np.quantile(delta, 0.159)) / 2.0
                    ),
                    "outlier_fraction_percent": 100.0 * outlier_counts[name] / count,
                }
            )
        result.append(row)
    return pd.DataFrame(result)


def predict_single(
    inputs: np.ndarray,
    architecture: Architecture,
    preparation: DataPreparation,
    checkpoint_bytes: bytes,
    *,
    input_errors: np.ndarray | None = None,
    device: str = "auto",
) -> dict[str, np.ndarray]:
    """Predict with one network and propagate independent input errors via its Jacobian."""
    values = np.asarray(inputs, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != architecture.n_inputs:
        raise ValueError("Input matrix shape does not match the saved architecture.")
    if len(values) == 0:
        raise ValueError("At least one prediction input row is required.")
    if not np.isfinite(values).all():
        raise ValueError("Prediction inputs must be finite.")
    has_errors = input_errors is not None
    if has_errors:
        errors = np.asarray(input_errors, dtype=np.float64)
        if errors.shape != values.shape:
            raise ValueError("Input-error matrix must have the same shape as inputs.")
        if not np.isfinite(errors).all() or np.any(errors < 0):
            raise ValueError(
                "Input measurement errors must be finite and non-negative."
            )
    else:
        errors = np.zeros_like(values)

    torch, _ = _torch()
    target_device = _device(torch, device)
    model, _ = _restore_model(
        checkpoint_bytes, architecture, preparation, torch, target_device
    )
    x_mean = np.asarray(preparation.input_mean, dtype=np.float64)
    x_scale = np.asarray(preparation.input_scale, dtype=np.float64)
    y_mean = np.asarray(preparation.target_mean, dtype=np.float64)
    y_scale = np.asarray(preparation.target_scale, dtype=np.float64)
    predictions, propagated = [], []
    for start in range(0, len(values), preparation.batch_size):
        stop = min(start + preparation.batch_size, len(values))
        normalized = (values[start:stop] - x_mean) / x_scale
        if has_errors:
            x = (
                torch.as_tensor(normalized, dtype=torch.float32, device=target_device)
                .detach()
                .requires_grad_(True)
            )
            output, _ = split_output(model(x), architecture)
            gradients = []
            for target_index in range(architecture.n_outputs):
                # autograd.grad calculates derivatives of the output with respect to each input feature.
                # These derivatives form the Jacobian used to propagate measurement errors.
                gradient = torch.autograd.grad(
                    output[:, target_index].sum(),
                    x,
                    retain_graph=target_index < architecture.n_outputs - 1,
                    create_graph=False,
                )[0]
                gradients.append(gradient.detach().cpu().numpy())
            jacobian = np.stack(gradients, axis=1)
            jacobian *= y_scale[None, :, None] / x_scale[None, None, :]
            propagated.append(
                np.sum(np.square(jacobian * errors[start:stop, None, :]), axis=2)
            )
        else:
            with torch.no_grad():
                output, _ = split_output(
                    model(
                        torch.as_tensor(
                            normalized, dtype=torch.float32, device=target_device
                        )
                    ),
                    architecture,
                )
            propagated.append(np.zeros((stop - start, architecture.n_outputs)))
        predictions.append(output.detach().cpu().numpy().astype(np.float64))
    prediction = np.concatenate(predictions, axis=0) * y_scale + y_mean
    input_error_std = np.sqrt(np.concatenate(propagated, axis=0))
    return {"prediction": prediction, "input_error_std": input_error_std}


def write_predictions_csv(
    source: str | Path | BinaryIO,
    output_path: str | Path,
    architecture: Architecture,
    preparation: DataPreparation,
    checkpoint_bytes: bytes,
    *,
    error_columns: dict[str, str] | None = None,
    separator: str = ",",
    device: str = "auto",
) -> dict[str, int | str]:
    """Predict a catalogue in chunks and optionally export Jacobian uncertainties."""
    if hasattr(source, "seek"):
        source.seek(0)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Read prediction data in bounded-size DataFrame chunks to control memory use.
    reader = pd.read_csv(source, sep=separator, chunksize=preparation.rows_per_batch)
    offset = written = skipped = 0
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
                values = (
                    chunk.loc[:, list(architecture.input_columns)]
                    .apply(pd.to_numeric, errors="coerce")
                    .to_numpy(dtype="float64", na_value=np.nan)
                )
                errors = np.zeros_like(values)
                valid = np.isfinite(values).all(axis=1)
                for index, input_name in enumerate(architecture.input_columns):
                    error_name = error_columns.get(input_name)
                    if error_name:
                        column = pd.to_numeric(
                            chunk[error_name], errors="coerce"
                        ).to_numpy(dtype=np.float64)
                        valid &= np.isfinite(column) & (column >= 0)
                        errors[:, index] = np.where(np.isfinite(column), column, 0.0)
                source_rows = np.arange(offset + 1, offset + len(chunk) + 1)[valid]
                offset += len(chunk)
                if not len(source_rows):
                    skipped += len(chunk)
                    continue
                result = predict_single(
                    values[valid],
                    architecture,
                    preparation,
                    checkpoint_bytes,
                    input_errors=errors[valid] if error_columns else None,
                    device=device,
                )
                frame = pd.DataFrame(
                    result["prediction"], columns=architecture.target_columns
                )
                if error_columns:
                    for target_index, target in enumerate(architecture.target_columns):
                        frame[f"{target}_input_error_std"] = result["input_error_std"][
                            :, target_index
                        ]
                frame.insert(0, "source_row", source_rows)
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
    }


def _train_vmmin(
    source,
    architecture,
    preparation,
    *,
    epochs,
    checkpoint_bytes,
    separator,
    device,
    early_stopping_patience,
    initialization_seed,
    on_epoch,
):
    """Train using the original ANNzPlus variable-metric algorithm.

    The legacy optimiser is full-objective, not mini-batch SGD. Source data is
    reread in bounded chunks for each objective and gradient evaluation.
    """
    from .vmmin_training import train_with_vmmin

    torch, _ = _torch()
    target_device = _device(torch, device)
    torch.manual_seed(
        preparation.random_seed
        if initialization_seed is None
        else int(initialization_seed)
    )
    model = build_network(architecture).to(target_device).double()
    signature = _signature(architecture, preparation)
    history = []
    previous_iterations = 0
    previous_best_epoch = 0
    initial_alpha = 1.0
    initial_beta = 1.0
    if checkpoint_bytes:
        state = _read_checkpoint(checkpoint_bytes, torch, target_device, signature)
        model.load_state_dict(state["model_state"])
        history = list(state.get("history", []))
        previous_iterations = int(state.get("epoch", 0))
        previous_best_epoch = int(state.get("best_epoch", previous_iterations))
        if state.get("optimizer_name") == "vmmin":
            initial_alpha = float(state.get("vmmin_alpha", 1.0))
            initial_beta = float(state.get("vmmin_beta", 1.0))
    initial_weights = np.concatenate(
        [p.detach().cpu().numpy().reshape(-1) for p in model.parameters()]
    ).astype(np.float64)

    # vmmin is a full-objective optimiser. Patience-based early stopping is not
    # part of the original C++ algorithm; validation RMS is tracked for model
    # selection, but it does not alter the optimiser's trajectory.
    if early_stopping_patience is not None:
        raise ValueError(
            "Legacy vmmin follows its own objective/convergence rules and does "
            "not use validation-loss patience. Disable early stopping for vmmin."
        )

    initial_validation_loss = _validation_loss(
        model, source, preparation, separator, torch, target_device
    )
    best_validation_loss = (
        initial_validation_loss if initial_validation_loss is not None else float("inf")
    )
    best_iteration = previous_best_epoch
    best_alpha = initial_alpha
    best_beta = initial_beta
    best_checkpoint = _pack_checkpoint(
        torch,
        model,
        None,
        previous_iterations,
        signature,
        history,
        "vmmin",
        {"vmmin_alpha": initial_alpha, "vmmin_beta": initial_beta},
    )
    latest = best_checkpoint

    def callback(index, weights, objective_value, current_alpha, current_beta):
        nonlocal latest, best_checkpoint, best_validation_loss, best_iteration
        nonlocal best_alpha, best_beta
        iteration = previous_iterations + index
        validation_loss = _validation_loss(
            model, source, preparation, separator, torch, target_device
        )
        record = {
            "epoch": iteration,
            "training_loss": float(objective_value),
            "validation_loss": validation_loss,
        }
        history.append(record)
        latest = _pack_checkpoint(
            torch,
            model,
            None,
            iteration,
            signature,
            history,
            "vmmin",
            {"vmmin_alpha": current_alpha, "vmmin_beta": current_beta},
        )
        if validation_loss is not None and validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_iteration = iteration
            best_checkpoint = latest
            best_alpha = current_alpha
            best_beta = current_beta
        if on_epoch:
            on_epoch(
                {
                    **record,
                    "checkpoint_bytes": latest,
                    "device": str(target_device),
                }
            )

    outcome = train_with_vmmin(
        torch=torch,
        model=model,
        source=source,
        preparation=preparation,
        separator=separator,
        device=target_device,
        initial_weights=initial_weights,
        max_iterations=epochs,
        initial_alpha=initial_alpha,
        initial_beta=initial_beta,
        on_iteration=callback,
    )
    completed = previous_iterations + outcome["iterations"]
    latest = _pack_checkpoint(
        torch,
        model,
        None,
        completed,
        signature,
        history,
        "vmmin",
        {"vmmin_alpha": outcome["alpha"], "vmmin_beta": outcome["beta"]},
    )
    if np.isfinite(best_validation_loss):
        selected_source = best_checkpoint
        selected_alpha, selected_beta = best_alpha, best_beta
        selected_best_epoch = best_iteration
    else:
        selected_source = latest
        selected_alpha, selected_beta = outcome["alpha"], outcome["beta"]
        selected_best_epoch = completed
    selected_state = _read_checkpoint(selected_source, torch, target_device, signature)
    model.load_state_dict(selected_state["model_state"])
    selected = _pack_checkpoint(
        torch,
        model,
        None,
        completed,
        signature,
        history,
        "vmmin",
        {
            "vmmin_alpha": selected_alpha,
            "vmmin_beta": selected_beta,
            "best_epoch": selected_best_epoch,
        },
    )
    return {
        "checkpoint_bytes": selected,
        "history": pd.DataFrame(history),
        "completed_epoch": completed,
        "best_epoch": selected_best_epoch,
        "best_validation_loss": (
            best_validation_loss if np.isfinite(best_validation_loss) else None
        ),
        "stopped_early": False,
        "device": str(target_device),
        "converged": outcome["converged"],
        "weight_decay_alpha": outcome["alpha"],
        "weight_decay_beta": outcome["beta"],
    }
