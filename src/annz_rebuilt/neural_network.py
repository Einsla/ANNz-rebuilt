"""Build, train, evaluate and use one neural network.

Reading guide (see docs/learn/ml-guide.md for the ideas behind each step):

* build_network        - stack of layers: inputs -> hidden layers -> outputs.
* split_output         - for Gaussian networks, split raw output into mean and width.
* split_mixture        - for mixture networks, weights, means and widths.
* train_model          - entry point: checks the settings, then trains with Adam.
    _train_adam        - the epoch loop for Adam, built from the helpers below:
      _run_one_adam_epoch - show every training row once and update the weights
      _AdamRun            - one network's scheduler, early stopping and best epoch
      (committees use group_training.py, which trains their networks at once)
      (training_data.py keeps the rows in GPU memory or RAM between epochs)
      _make_lr_scheduler - optional ReduceLROnPlateau (off by default)
* evaluate_model       - error metrics (MAE, RMSE, R2, photo-z) on a split.
* predict_single       - predictions plus Jacobian input-error propagation.
* write_predictions_csv - predict a whole catalogue chunk by chunk.

All data inside the network is in "scaled" units: each column has its
training mean subtracted and is divided by its training standard deviation.
Results are converted back to the original units before they are returned.
"""

from __future__ import annotations

import io
import json
import warnings
from pathlib import Path
from typing import BinaryIO, Callable

import numpy as np
import pandas as pd

from .architecture import Architecture
from .data_preparation import DataPreparation, PredictionIndex, iter_prepared_batches
from .training_data import TrainingData, load_training_data

# Default gradient-norm limit for Gaussian training (point training: off).
# The 1/sigma^2 term of the NLL can produce very large gradients early on.
DEFAULT_GAUSSIAN_CLIP_NORM = 5.0

# Optional learning-rate scheduler (ReduceLROnPlateau). It is off unless
# train_model receives lr_scheduler={...}; these are the defaults for any
# setting left out. When the validation loss has not improved for `patience`
# epochs, the learning rate is multiplied by `factor`, but never below
# `min_lr`.
DEFAULT_LR_SCHEDULER = {"factor": 0.5, "patience": 10, "min_lr": 1e-6}
# A fourth setting may be given: "min_improvement", how much the loss must drop
# to count as better. Without it that is 0.01% of the size of the best loss.

# Checkpoint key for the scheduler's memory. It is only written when the
# scheduler is on; checkpoints without it simply start a fresh scheduler.
LR_SCHEDULER_STATE_KEY = "lr_scheduler_state"


def _torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError(
            "Install the dependencies in requirements.txt to train a network."
        ) from exc
    return torch, nn


DEVICE_CHOICES = ("auto", "cpu", "cuda")


def device_info() -> dict:
    """What this computer's PyTorch can compute on.

    ``gpu_build`` is True for the CUDA (GPU) build of PyTorch, and
    ``gpu_available`` is True when that build also finds a working NVIDIA GPU.
    The answer does not change while the app runs, so it is worked out once.
    """
    global _DEVICE_INFO
    if _DEVICE_INFO is None:
        info = {"gpu_build": False, "gpu_available": False, "gpu_name": None}
        try:
            torch, _ = _torch()
            info["gpu_build"] = bool(torch.version.cuda)
            if torch.cuda.is_available():
                info["gpu_available"] = True
                info["gpu_name"] = torch.cuda.get_device_name(0)
        except Exception:  # no PyTorch or a broken driver: CPU only
            pass
        _DEVICE_INFO = info
    return dict(_DEVICE_INFO)


_DEVICE_INFO: dict | None = None


def device_info_if_ready() -> dict | None:
    """The answer of :func:`device_info` if it is known, else None.

    Finding out loads PyTorch, which takes several seconds (more for the GPU
    build). The web app asks this instead so the page never waits for it;
    the app loads PyTorch in the background at start-up.
    """
    return None if _DEVICE_INFO is None else dict(_DEVICE_INFO)


def _device(torch, requested: str):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was selected but no CUDA GPU is available.")
    return torch.device(requested)


def build_network(architecture: Architecture):
    """Make a fully connected regression network from the saved layer settings."""
    torch, nn = _torch()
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
        architecture.hidden_layers, architecture.hidden_activations
    ):
        if activation_name not in activations:
            raise ValueError(f"Unsupported activation: {activation_name}")
        # nn.Linear creates a fully connected layer; the activation adds a non-linear transformation.
        layers.extend((nn.Linear(width, next_width), activations[activation_name]()))
        width = next_width
    # Point networks output one value per target. Gaussian networks output two:
    # the first block is the mean, the second becomes the learned width.
    # Mixture networks output a weight, mean and width for every Gaussian.
    layers.append(nn.Linear(width, architecture.n_network_outputs))
    if architecture.is_mixture:
        # Start the Gaussians of each target at different places (-1 to 1
        # training standard deviations); from identical starts they tend to
        # stay together and behave like one Gaussian.
        n = architecture.n_outputs * architecture.n_components
        starts = torch.linspace(-1.0, 1.0, architecture.n_components)
        with torch.no_grad():
            layers[-1].bias[n : 2 * n] = starts.repeat(architecture.n_outputs)
    # Sequential chains the layer objects in order to form the network forward pass.
    return nn.Sequential(*layers)


def split_output(raw, architecture: Architecture):
    """Return (mean, learned sigma) from raw network output, in scaled units.

    For point networks sigma is None. For Gaussian networks softplus keeps the
    width positive and architecture.sigma_floor keeps it away from zero. For
    mixture networks these are the mean and standard deviation of the whole
    mixture; use split_mixture for the separate Gaussians.
    """
    if not architecture.is_probabilistic:
        return raw, None
    if architecture.is_mixture:
        log_weights, means, sigmas = split_mixture(raw, architecture)
        weights = log_weights.exp()
        mean = (weights * means).sum(dim=2)
        spread = sigmas.square() + (means - mean.unsqueeze(2)).square()
        return mean, (weights * spread).sum(dim=2).sqrt()
    _, nn = _torch()
    n = architecture.n_outputs
    sigma = nn.functional.softplus(raw[:, n:]) + architecture.sigma_floor
    return raw[:, :n], sigma


def split_mixture(raw, architecture: Architecture):
    """Return (log weights, means, sigmas) of a mixture network, scaled units.

    Each has shape (rows, targets, Gaussians). log_softmax makes the weights
    of every target positive with sum 1; the widths work as in split_output.
    """
    _, nn = _torch()
    shape = (-1, 3, architecture.n_outputs, architecture.n_components)
    logits, means, widths = raw.reshape(shape).unbind(dim=1)
    sigmas = nn.functional.softplus(widths) + architecture.sigma_floor
    return nn.functional.log_softmax(logits, dim=2), means, sigmas


def _mixture_nll(raw, target, architecture: Architecture, reduction: str = "mean"):
    """Mixture negative log-likelihood without the constant log(2*pi) term.

    -log of the sum over Gaussians of weight * N(target; mean, sigma). The
    dropped constant is the same as in _gaussian_nll, so the validation losses
    of Gaussian and mixture networks can be compared directly.
    """
    torch, _ = _torch()
    log_weights, means, sigmas = split_mixture(raw, architecture)
    z = (target.unsqueeze(2) - means) / sigmas
    # logsumexp adds the Gaussians without underflow far from every peak.
    loss = -torch.logsumexp(log_weights - sigmas.log() - 0.5 * z.square(), dim=2)
    return _reduce(loss, reduction)


def _gaussian_nll(mu, target, sigma, reduction: str = "mean", beta: float = 0.0):
    """Gaussian negative log-likelihood without the constant log(2*pi) term.

    0.5 * (log(sigma^2) + (target - mu)^2 / sigma^2) per value. With beta > 0
    this is beta-NLL (Seitzer et al. 2022): each value is weighted by
    sigma^(2*beta), held constant for the gradient, which stops the network
    from fitting the mean poorly wherever it has learned a large width.
    beta = 0 is the ordinary NLL.
    """
    variance = sigma.square()
    loss = 0.5 * (variance.log() + (target - mu).square() / variance)
    if beta:
        loss = loss * variance.detach() ** beta
    return _reduce(loss, reduction)


def _reduce(loss, reduction: str):
    if reduction == "none":
        return loss
    return loss.sum() if reduction == "sum" else loss.mean()


def _training_loss(
    raw, target, architecture, nn, *, mse_warmup, beta_nll, reduction="mean"
):
    """The loss that training lowers, for the raw output of a network."""
    if architecture.is_probabilistic and mse_warmup:
        # Warm-start: fit the mean first, before learning the width.
        mu, _ = split_output(raw, architecture)
        return nn.functional.mse_loss(mu, target, reduction=reduction)
    if architecture.is_mixture:
        # Mixture NLL trains the weights, means and widths together.
        return _mixture_nll(raw, target, architecture, reduction=reduction)
    if architecture.is_probabilistic:
        # Gaussian NLL trains both the mean and the learned width.
        mu, sigma = split_output(raw, architecture)
        return _gaussian_nll(mu, target, sigma, beta=beta_nll, reduction=reduction)
    # Mean squared difference between predictions and known targets.
    return nn.functional.mse_loss(raw, target, reduction=reduction)


def _signature(architecture: Architecture, preparation: DataPreparation) -> str:
    config = {
        "architecture": architecture.to_config_dict(),
        "preparation": preparation.to_config_dict(),
    }
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


# Version 2 (ANNzPlus Python 5.0.0): Adam-only checkpoints. Version 1 could
# also hold legacy vmmin state, which no longer exists.
CHECKPOINT_FORMAT_VERSION = 2

# The keys every checkpoint holds. Extra values passed to _pack_checkpoint
# (such as best_epoch) must use other names so they cannot replace these.
STANDARD_CHECKPOINT_KEYS = frozenset(
    {
        "format_version",
        "epoch",
        "signature",
        "model_state",
        "optimizer_state",
        "history",
    }
)


def _read_checkpoint(blob: bytes, torch, device, signature: str):
    try:
        state = torch.load(io.BytesIO(blob), map_location=device, weights_only=True)
    except Exception as exc:
        raise ValueError("Could not read this model checkpoint.") from exc
    if not isinstance(state, dict):
        raise ValueError("The checkpoint has an invalid structure.")
    if state.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            "This checkpoint was written by ANNzPlus Python before version 5.0.0 "
            "(possibly by the removed vmmin optimiser) and can no longer be "
            "used. Train the model again."
        )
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
    extra_state: dict | None = None,
) -> bytes:
    """Save weights, Adam's memory and the loss history as bytes.

    extra_state adds more values (for example best_epoch). It may not reuse a
    standard checkpoint key; that raises ValueError instead of silently
    replacing the real value.
    """
    if extra_state:
        clashes = sorted(STANDARD_CHECKPOINT_KEYS.intersection(extra_state))
        if clashes:
            raise ValueError(
                "extra_state cannot replace standard checkpoint key(s): "
                + ", ".join(clashes)
            )
    buffer = io.BytesIO()
    state = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "epoch": epoch,
        "signature": signature,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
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
    model, data: TrainingData, torch, architecture=None
) -> tuple[float | None, float | None]:
    """Return validation (MSE of the mean, Gaussian/mixture NLL or None)."""
    probabilistic = architecture is not None and architecture.is_probabilistic
    squares = []
    nlls = []
    rows = 0
    model.eval()
    with torch.no_grad():
        for x, y in data.validation_batches():
            raw = model(x)
            if probabilistic:
                mu, sigma = split_output(raw, architecture)
                nlls.append(
                    _mixture_nll(raw, y, architecture, reduction="sum")
                    if architecture.is_mixture
                    else _gaussian_nll(mu, y, sigma, reduction="sum")
                )
            else:
                mu = raw
            squares.append(torch.square(mu - y).sum())
            rows += len(x)
    if not rows:
        return None, None
    values = rows * len(data.preparation.target_columns)
    return (
        sum(_to_numbers(squares, torch)) / values,
        sum(_to_numbers(nlls, torch)) / values if probabilistic else None,
    )


def _to_numbers(losses: list, torch) -> list[float]:
    """Fetch many one-number tensors at once: the GPU is waited for only here."""
    return torch.stack(losses).tolist() if losses else []


def _validation_loss(model, data: TrainingData, torch) -> float | None:
    """Validation MSE of the network's (mean) prediction."""
    return _validation_losses(model, data, torch)[0]


def train_model(
    source: str | Path | BinaryIO,
    architecture: Architecture,
    preparation: DataPreparation,
    *,
    epochs: int = 10,
    learning_rate: float = 0.001,
    checkpoint_bytes: bytes | None = None,
    separator: str = ",",
    device: str = "auto",
    early_stopping_patience: int | None = None,
    initialization_seed: int | None = None,
    on_epoch: Callable[[dict], None] | None = None,
    input_noise_columns: dict[str, str] | None = None,
    mse_warmup_epochs: int = 0,
    beta_nll: float = 0.0,
    gradient_clip_norm: float | None = None,
    lr_scheduler: dict | None = None,
    on_run_state: Callable[[dict], None] | None = None,
    resume_state: dict | None = None,
    early_stopping_min_improvement: float = 0.0,
    early_stopping_after_min_lr: bool = False,
    training_data: TrainingData | None = None,
) -> dict:
    """Check the settings, then train the network with Adam.

    input_noise_columns maps model input names to 1-sigma error columns; when
    given, Gaussian noise with those widths is added to the training inputs and
    redrawn every epoch.

    Gaussian-training safeguards (the sigma floor is part of the Architecture):
    mse_warmup_epochs - train only the mean with MSE for the first N epochs of
        the run history; these epochs are never chosen as the best epoch and
        do not count towards early stopping. Default 0 (off).
    beta_nll - 0 is the ordinary Gaussian NLL; 0.5 is the usual beta-NLL.
        Not defined for mixture networks.
    gradient_clip_norm - largest allowed gradient norm per update. None uses
        the default for the output mode (5.0 for Gaussian, off for point);
        0 turns clipping off.

    lr_scheduler - None (default) keeps the learning rate constant. A dict
        turns on ReduceLROnPlateau with keys factor, patience and min_lr
        (defaults in DEFAULT_LR_SCHEDULER; {} uses all defaults). It watches
        the same validation loss as early stopping. With min_improvement in
        it, a loss counts as better when it is lower than the best one by more
        than that; without it, by 0.01% of its size. The scheduler is not stepped during
        MSE warm-start epochs. Without a validation split it is switched off
        and the result's "training_notes" says so.

    early_stopping_min_improvement - how much the validation loss must drop,
        in total since the count last restarted, before the early-stopping
        count restarts. 0 (default) restarts it at any drop. The network with
        the lowest loss is kept either way. The on_epoch event holds the count
        as "epochs_without_improvement".

    early_stopping_after_min_lr - with the scheduler, count only the epochs
        trained at its minimum learning rate, so a network cannot stop while
        the rate can still drop. Until then "epochs_without_improvement" is
        None. A constant learning rate is counted from the start. Expect many
        more epochs; the limit set by epochs still holds.

    on_run_state - called after every epoch (after on_epoch) with everything
        needed to carry on from there: the latest and the best weights and the
        early-stopping count. Raise an exception in it to pause the run.
    resume_state - such a state. The run then goes on exactly as if it had
        never stopped, up to the last epoch planned at its start, so give the
        same settings as before; epochs is not used. This differs from
        checkpoint_bytes, which starts a new run of more epochs from a
        finished model.

    training_data - the rows from load_training_data, to share them between
        several networks. It must be loaded with the same preparation, device
        and input_noise_columns. None loads them for this network alone.
    """
    settings = _checked_settings(
        architecture,
        preparation,
        epochs=epochs,
        learning_rate=learning_rate,
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_improvement=early_stopping_min_improvement,
        early_stopping_after_min_lr=early_stopping_after_min_lr,
        input_noise_columns=input_noise_columns,
        mse_warmup_epochs=mse_warmup_epochs,
        beta_nll=beta_nll,
        gradient_clip_norm=gradient_clip_norm,
        lr_scheduler=lr_scheduler,
    )
    return _train_adam(
        source,
        architecture,
        preparation,
        settings,
        checkpoint_bytes=checkpoint_bytes,
        separator=separator,
        device=device,
        initialization_seed=initialization_seed,
        on_epoch=on_epoch,
        on_run_state=on_run_state,
        resume_state=resume_state,
        training_data=training_data,
    )


def _checked_settings(
    architecture: Architecture,
    preparation: DataPreparation,
    *,
    epochs: int,
    learning_rate: float,
    early_stopping_patience: int | None = None,
    early_stopping_min_improvement: float = 0.0,
    early_stopping_after_min_lr: bool = False,
    input_noise_columns: dict[str, str] | None = None,
    mse_warmup_epochs: int = 0,
    beta_nll: float = 0.0,
    gradient_clip_norm: float | None = None,
    lr_scheduler: dict | None = None,
) -> dict:
    """Check the training settings (see train_model) and fill in defaults."""
    if epochs < 1:
        raise ValueError("The number of training epochs must be positive.")
    if tuple(architecture.input_columns) != preparation.input_columns:
        raise ValueError("Network inputs do not match the prepared data.")
    if tuple(architecture.target_columns) != preparation.target_columns:
        raise ValueError("Network targets do not match the prepared data.")
    if early_stopping_patience is not None and early_stopping_patience < 1:
        raise ValueError("Early-stopping patience must be at least one.")
    if not (
        np.isfinite(early_stopping_min_improvement)
        and early_stopping_min_improvement >= 0
    ):
        raise ValueError("The minimum improvement must be 0 or positive.")
    input_noise_columns = dict(input_noise_columns or {})
    unknown_noise = set(input_noise_columns).difference(architecture.input_columns)
    if unknown_noise:
        raise ValueError(
            "Input-noise mappings refer to non-input columns: "
            + ", ".join(sorted(unknown_noise))
        )
    if mse_warmup_epochs < 0:
        raise ValueError("MSE warm-start epochs cannot be negative.")
    if not 0.0 <= beta_nll <= 1.0:
        raise ValueError("beta-NLL must be between 0 and 1.")
    if not architecture.is_probabilistic and (mse_warmup_epochs or beta_nll):
        raise ValueError("MSE warm-start and beta-NLL only apply to Gaussian networks.")
    if architecture.is_mixture and beta_nll:
        raise ValueError("beta-NLL is not available for mixture networks; use 0.")
    if gradient_clip_norm is None:
        gradient_clip_norm = (
            DEFAULT_GAUSSIAN_CLIP_NORM if architecture.is_probabilistic else 0.0
        )
    if gradient_clip_norm < 0 or not np.isfinite(gradient_clip_norm):
        raise ValueError("The gradient clipping norm must be 0 (off) or positive.")
    _check_adam_settings(learning_rate, early_stopping_patience, preparation)
    return {
        "epochs": int(epochs),
        "learning_rate": learning_rate,
        "early_stopping_patience": early_stopping_patience,
        "early_stopping_min_improvement": float(early_stopping_min_improvement),
        "early_stopping_after_min_lr": bool(early_stopping_after_min_lr),
        "input_noise_columns": input_noise_columns,
        "mse_warmup_epochs": int(mse_warmup_epochs),
        "beta_nll": float(beta_nll),
        "gradient_clip_norm": float(gradient_clip_norm),
        "lr_scheduler": normalise_lr_scheduler(lr_scheduler, learning_rate),
    }


def normalise_lr_scheduler(settings: dict | None, learning_rate: float) -> dict | None:
    """Fill in defaults and check the scheduler settings (None = off)."""
    if settings is None:
        return None
    settings = dict(settings)
    min_improvement = settings.pop("min_improvement", None)
    unknown = set(settings).difference(DEFAULT_LR_SCHEDULER)
    if unknown:
        raise ValueError(
            "Unknown learning-rate scheduler setting(s): " + ", ".join(sorted(unknown))
        )
    merged = {**DEFAULT_LR_SCHEDULER, **settings}
    factor = float(merged["factor"])
    patience = merged["patience"]
    min_lr = float(merged["min_lr"])
    if not 0.0 < factor < 1.0:
        raise ValueError("The scheduler factor must be between 0 and 1.")
    if int(patience) != patience or patience < 1:
        raise ValueError("The scheduler patience must be a whole number of at least 1.")
    if not np.isfinite(min_lr) or min_lr < 0:
        raise ValueError("The scheduler minimum learning rate must be 0 or positive.")
    if min_lr > learning_rate:
        raise ValueError(
            "The scheduler minimum learning rate cannot be larger than the "
            "starting learning rate."
        )
    checked = {"factor": factor, "patience": int(patience), "min_lr": min_lr}
    if min_improvement is not None:
        if not (np.isfinite(min_improvement) and min_improvement >= 0):
            raise ValueError("The minimum improvement must be 0 or positive.")
        checked["min_improvement"] = float(min_improvement)
    return checked


def _make_lr_scheduler(
    torch,
    optimizer,
    settings,
    saved_state,
    *,
    has_validation,
    early_stopping_patience,
    early_stopping_after_min_lr=False,
):
    """Build the optional ReduceLROnPlateau scheduler.

    Returns (scheduler or None, notes). On resume, the saved plateau memory
    (best loss so far, epochs without improvement, cooldown) is restored, then
    the settings chosen now replace the saved factor, patience and min_lr. The
    learning rate itself has already been set to the newly chosen value, so any
    later reduction starts from that value.
    """
    notes: list[str] = []
    if settings is None:
        return None, notes
    if not has_validation:
        notes.append(
            "Learning-rate scheduler disabled: it needs a validation split to "
            "watch, and this dataset has none."
        )
        return None, notes
    if (
        early_stopping_patience is not None
        and not early_stopping_after_min_lr
        and settings["patience"] >= early_stopping_patience
    ):
        message = (
            f"Scheduler patience ({settings['patience']}) is not smaller than "
            f"early-stopping patience ({early_stopping_patience}): training will "
            "usually stop before the learning rate gets a chance to drop."
        )
        warnings.warn(message, UserWarning, stacklevel=5)
        notes.append(message)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=settings["factor"],
        patience=settings["patience"],
        min_lr=settings["min_lr"],
    )
    if saved_state:
        scheduler.load_state_dict(saved_state)
        scheduler.factor = settings["factor"]
        scheduler.patience = settings["patience"]
        scheduler.min_lrs = [settings["min_lr"]] * len(optimizer.param_groups)
    # _step_lr_scheduler works out the threshold. Set after loading, because
    # states saved by older versions hold "rel".
    scheduler.threshold_mode = "abs"
    return scheduler, notes


def _step_lr_scheduler(scheduler, validation_loss, min_improvement=None) -> None:
    """Tell the scheduler this epoch's loss; it may lower the learning rate.

    A loss counts as better when it is lower than the best one by more than
    min_improvement or, without one, 0.01% of the size of that best loss. PyTorch's own relative threshold
    multiplies the best loss by 0.9999, which is a *higher* loss when it is
    negative (as an NLL can be), so a flat loss would count as better.
    """
    best = scheduler.best
    if min_improvement is not None:
        scheduler.threshold = min_improvement
    else:
        scheduler.threshold = 1e-4 * abs(best) if np.isfinite(best) else 0.0
    scheduler.step(validation_loss)


def _at_minimum_lr(scheduler) -> bool:
    """True when the scheduler cannot lower the learning rate any further.

    It skips a drop that is no larger than its ``eps``, so the last rate can be
    slightly above the minimum. The same test is used here.
    """
    return all(
        group["lr"] - max(group["lr"] * scheduler.factor, min_lr) <= scheduler.eps
        for group, min_lr in zip(scheduler.optimizer.param_groups, scheduler.min_lrs)
    )


def _check_adam_settings(learning_rate, early_stopping_patience, preparation) -> None:
    """Reject settings that would make Adam training meaningless."""
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be positive and finite.")
    if early_stopping_patience is not None and preparation.validation_fraction <= 0:
        raise ValueError("Early stopping requires a non-empty validation split.")


def _start_or_resume_adam(
    checkpoint_bytes,
    model,
    optimizer,
    learning_rate,
    torch,
    device,
    signature,
    keep_learning_rate=False,
) -> dict:
    """Prepare the starting point for Adam training.

    Without a checkpoint we start from the freshly initialised weights. With a
    checkpoint we restore weights, Adam's memory and the history, so the run
    continues where it stopped. keep_learning_rate is for a paused run: the
    scheduler may have lowered the rate already, and it must stay lowered.
    """
    if not checkpoint_bytes:
        start = _pack_checkpoint(torch, model, optimizer, 0, signature, [])
        return {
            "history": [],
            "epoch": 0,
            "best_epoch": 0,
            "checkpoint": start,
            "lr_scheduler_state": None,
        }

    state = _read_checkpoint(checkpoint_bytes, torch, device, signature)
    model.load_state_dict(state["model_state"])
    optimizer.load_state_dict(state["optimizer_state"])
    epoch = int(state["epoch"])
    resumed = {
        "history": list(state.get("history", [])),
        "epoch": epoch,
        "best_epoch": int(state.get("best_epoch", epoch)),
        "checkpoint": checkpoint_bytes,
        "lr_scheduler_state": state.get(LR_SCHEDULER_STATE_KEY),
    }
    if not keep_learning_rate:
        # The learning rate chosen now wins over the one in the checkpoint.
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = learning_rate
    return resumed


def _run_one_adam_epoch(
    model,
    optimizer,
    architecture,
    data: TrainingData,
    *,
    epoch,
    torch,
    nn,
    noise_seed,
    mse_warmup=False,
    beta_nll=0.0,
    gradient_clip_norm=None,
) -> float:
    """Show every training row to the network once and return the mean loss.

    The training split comes in mini-batches. For each mini-batch the
    network predicts, the loss measures how wrong it was, backward() works out
    which direction to move each weight, and optimizer.step() moves them.

    Gaussian safeguards: with mse_warmup the mean is trained with MSE only
    (the width is left alone); beta_nll > 0 uses beta-NLL; gradient_clip_norm
    limits the size of each update.
    """
    model.train()
    losses = []
    batch_rows = []
    # A new row order every epoch; input noise has its own reproducible stream
    # for every (seed, epoch) pair.
    for x, y in data.train_batches(
        shuffle_seed=data.preparation.random_seed + epoch,
        noise_seed=[noise_seed, epoch],
    ):
        # Clear gradients from the previous mini-batch; PyTorch otherwise adds them up.
        optimizer.zero_grad(set_to_none=True)
        loss = _training_loss(
            model(x),
            y,
            architecture,
            nn,
            mse_warmup=mse_warmup,
            beta_nll=beta_nll,
        )
        # backward() uses automatic differentiation to find each weight's gradient.
        loss.backward()
        if gradient_clip_norm:
            # Shrink the whole update if its size (norm) exceeds the limit.
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
        # step() nudges every weight a little in the direction that lowers the loss.
        optimizer.step()
        # The loss is already a mean over rows and targets, so weight it by rows.
        losses.append(loss.detach())
        batch_rows.append(len(x))
    if not batch_rows:
        raise ValueError("The training split contains no usable rows.")
    values = _to_numbers(losses, torch)
    return sum(v * n for v, n in zip(values, batch_rows)) / sum(batch_rows)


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


class _PatienceCounter:
    """Count the epochs without a real improvement, for early stopping.

    ``reference`` is the score at which the count last restarted. It only moves
    when a score is at least ``min_improvement`` lower, so small gains that add
    up to that amount count as progress. It can therefore be a little above the
    best score, which any lower score replaces.
    """

    def __init__(self, min_improvement, reference, count=0):
        self.min_improvement = min_improvement
        self.reference = reference if reference is not None else float("inf")
        self.count = count

    def add(self, score, counting=True) -> None:
        """Take in an epoch's score. Without ``counting`` the count stays 0."""
        if score is None:
            return
        gain = self.reference - score
        if gain > 0 and gain >= self.min_improvement:
            self.reference = score
            self.count = 0
        elif counting:
            self.count += 1


class _AdamRun:
    """One network's training run: everything about it except the arithmetic.

    It holds the network and its Adam optimiser, the learning-rate scheduler,
    the loss history, the best epoch so far and the early-stopping count. Whoever
    computes the epochs calls start_score once (unless the run is resumed) and
    then finish_epoch after every epoch until next_epoch is None.
    """

    def __init__(
        self,
        architecture,
        preparation,
        settings,
        *,
        torch,
        model_device,
        reported_device,
        seed,
        data_location,
        checkpoint_bytes=None,
        resume_state=None,
        on_epoch=None,
    ):
        self.architecture = architecture
        self.settings = settings
        self.seed = seed
        self._torch = torch
        self._device = reported_device
        self._data_location = data_location
        self._on_epoch = on_epoch
        # The seed fixes the random starting weights, so runs are repeatable.
        torch.manual_seed(seed)
        self.model = build_network(architecture).to(model_device)
        # Adam adjusts every weight and bias returned by model.parameters().
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=settings["learning_rate"]
        )
        self._signature = _signature(architecture, preparation)
        start = _start_or_resume_adam(
            resume_state["latest"] if resume_state else checkpoint_bytes,
            self.model,
            self.optimizer,
            settings["learning_rate"],
            torch,
            model_device,
            self._signature,
            keep_learning_rate=resume_state is not None,
        )
        self.history = start["history"]
        self.scheduler, self.training_notes = _make_lr_scheduler(
            torch,
            self.optimizer,
            settings["lr_scheduler"],
            start["lr_scheduler_state"],
            has_validation=preparation.validation_fraction > 0,
            early_stopping_patience=settings["early_stopping_patience"],
            early_stopping_after_min_lr=settings["early_stopping_after_min_lr"],
        )
        self._latest = start["checkpoint"]
        self.completed_epoch = start["epoch"]
        self._first_best_epoch = start["best_epoch"]
        self.resumed = resume_state is not None
        if resume_state:
            # A paused run: the best epoch so far and the early-stopping count
            # are known, and the last epoch was fixed when the run started.
            self._best = _BestModelTracker(
                resume_state["best_score"],
                resume_state["best_epoch"],
                resume_state["best"],
            )
            self._waiting = _PatienceCounter(
                settings["early_stopping_min_improvement"],
                # Runs paused by older versions have no reference of their own.
                resume_state.get("improvement_reference", resume_state["best_score"]),
                int(resume_state["epochs_without_improvement"]),
            )
            self._last_epoch = int(resume_state["last_epoch"])
        else:
            self._last_epoch = start["epoch"] + settings["epochs"]
            self.start_score(None)

    def start_score(self, score) -> None:
        """The validation score before the first epoch."""
        if self.is_warmup(self.completed_epoch + 1):
            # Warm-start epochs are not comparable with NLL epochs, so the best
            # epoch is only chosen once the NLL phase has started.
            score = None
        self._best = _BestModelTracker(score, self._first_best_epoch, self._latest)
        self._waiting = _PatienceCounter(
            self.settings["early_stopping_min_improvement"], score
        )

    def is_warmup(self, epoch) -> bool:
        return (
            self.architecture.is_probabilistic
            and epoch <= self.settings["mse_warmup_epochs"]
        )

    @property
    def learning_rate(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    @property
    def stopped_early(self) -> bool:
        patience = self.settings["early_stopping_patience"]
        return patience is not None and self._waiting.count >= patience

    @property
    def next_epoch(self) -> int | None:
        """The epoch to train next, or None when the run is over."""
        if self.stopped_early or self.completed_epoch >= self._last_epoch:
            return None
        return self.completed_epoch + 1

    def finish_epoch(self, training_loss, validation_loss, validation_mse) -> None:
        """Record an epoch whose weights are in the model and the optimiser."""
        architecture, settings = self.architecture, self.settings
        epoch = self.completed_epoch + 1
        warmup = self.is_warmup(epoch)
        record = {
            "epoch": epoch,
            "training_loss": training_loss,
            "validation_loss": validation_loss,
            # The rate used for this epoch's updates (before any drop).
            "learning_rate": self.learning_rate,
        }
        if architecture.is_probabilistic:
            record["loss_type"] = (
                "mse_warmup"
                if warmup
                else "mixture_nll"
                if architecture.is_mixture
                else ("beta_nll" if settings["beta_nll"] else "gaussian_nll")
            )
            record["validation_mse"] = validation_mse
        self.history.append(record)
        # Judged by the rate this epoch was trained with, before any drop.
        counting = (
            not settings["early_stopping_after_min_lr"]
            or self.scheduler is None
            or _at_minimum_lr(self.scheduler)
        )
        if self.scheduler is not None and not warmup and validation_loss is not None:
            # Lowers the learning rate if the validation loss has plateaued.
            _step_lr_scheduler(
                self.scheduler,
                validation_loss,
                settings["lr_scheduler"].get("min_improvement"),
            )
        self._latest = _pack_checkpoint(
            self._torch,
            self.model,
            self.optimizer,
            epoch,
            self._signature,
            self.history,
            None
            if self.scheduler is None
            else {LR_SCHEDULER_STATE_KEY: self.scheduler.state_dict()},
        )
        self.completed_epoch = epoch
        if not warmup:
            # Warm-start epochs are never selected and never count down.
            self._best.offer(epoch, validation_loss, self._latest)
            if settings["early_stopping_patience"] is not None:
                self._waiting.add(validation_loss, counting)
        if self._on_epoch:
            self._on_epoch(
                {
                    **record,
                    "checkpoint_bytes": self._latest,
                    "device": str(self._device),
                    "data_location": self._data_location,
                    "epochs_without_improvement": self._waiting.count
                    if counting
                    else None,
                    "last": self.next_epoch is None,
                }
            )

    def state(self) -> dict:
        """What resume_state needs to go on from here (see train_model)."""
        best, reference = self._best, self._waiting.reference
        return {
            "latest": self._latest,
            "best": best.checkpoint,
            "best_epoch": best.epoch,
            "best_score": best.score if best.has_score else None,
            "epochs_without_improvement": self._waiting.count,
            "improvement_reference": reference if reference < float("inf") else None,
            "last_epoch": self._last_epoch,
        }

    def result(self) -> dict:
        """The best-validation weights (or the last ones if there is no
        validation split), packed with the complete history of this run."""
        architecture, settings, best = self.architecture, self.settings, self._best
        selected_state = _read_checkpoint(
            best.checkpoint if best.has_score else self._latest,
            self._torch,
            next(self.model.parameters()).device,
            self._signature,
        )
        self.model.load_state_dict(selected_state["model_state"])
        self.optimizer.load_state_dict(selected_state["optimizer_state"])
        best_epoch = best.epoch if best.has_score else self.completed_epoch
        final_extra = {"best_epoch": best_epoch}
        if self.scheduler is not None and selected_state.get(LR_SCHEDULER_STATE_KEY):
            # Keep the scheduler memory that belongs to the selected weights.
            final_extra[LR_SCHEDULER_STATE_KEY] = selected_state[LR_SCHEDULER_STATE_KEY]
        return {
            "checkpoint_bytes": _pack_checkpoint(
                self._torch,
                self.model,
                self.optimizer,
                self.completed_epoch,
                self._signature,
                self.history,
                final_extra,
            ),
            "history": pd.DataFrame(self.history),
            "completed_epoch": self.completed_epoch,
            "best_epoch": best_epoch,
            "best_validation_loss": best.score if best.has_score else None,
            "stopped_early": self.stopped_early,
            "device": str(self._device),
            "data_location": self._data_location,
            "training_notes": self.training_notes,
            "training_settings": {
                "output_mode": architecture.output_mode,
                "n_components": architecture.n_components
                if architecture.is_mixture
                else None,
                "sigma_floor": architecture.sigma_floor
                if architecture.is_probabilistic
                else None,
                "mse_warmup_epochs": settings["mse_warmup_epochs"],
                "beta_nll": settings["beta_nll"],
                "gradient_clip_norm": settings["gradient_clip_norm"] or None,
                "lr_scheduler": dict(settings["lr_scheduler"])
                if self.scheduler is not None
                else None,
            },
        }


def _train_adam(
    source,
    architecture,
    preparation,
    settings,
    *,
    checkpoint_bytes,
    separator,
    device,
    initialization_seed,
    on_epoch,
    on_run_state=None,
    resume_state=None,
    training_data=None,
) -> dict:
    """Train the network with PyTorch's mini-batch Adam optimiser.

    Each epoch: (1) run every training mini-batch through the network and
    update the weights, (2) score the network on the validation split,
    (3) remember the best-scoring weights, (4) optionally stop early when the
    validation score has not improved by `early_stopping_min_improvement` for
    `early_stopping_patience` epochs (with `early_stopping_after_min_lr`, only
    epochs at the scheduler's minimum learning rate count).
    With the optional scheduler, step (2) is also used to lower the learning
    rate when the validation score stops improving.

    Point networks minimise MSE. Gaussian and mixture networks minimise their
    negative log-likelihood, and the best epoch is chosen by validation NLL.
    The returned checkpoint holds the best weights but the full history.
    """
    torch, nn = _torch()
    target_device = _device(torch, device)
    noise_columns = settings["input_noise_columns"]
    if training_data is None:
        training_data = load_training_data(
            source,
            preparation,
            separator=separator,
            device=device,
            noise_columns=noise_columns,
        )
    else:
        training_data.check(preparation, target_device, noise_columns)
    run = _AdamRun(
        architecture,
        preparation,
        settings,
        torch=torch,
        model_device=target_device,
        reported_device=target_device,
        seed=preparation.random_seed
        if initialization_seed is None
        else int(initialization_seed),
        data_location=training_data.location,
        checkpoint_bytes=checkpoint_bytes,
        resume_state=resume_state,
        on_epoch=on_epoch,
    )

    def score_on_validation():
        """Return (selection score, validation MSE) for the current weights."""
        if not architecture.is_probabilistic:
            mse = _validation_loss(run.model, training_data, torch)
            return mse, mse
        mse, nll = _validation_losses(run.model, training_data, torch, architecture)
        return nll, mse

    if not run.resumed:
        run.start_score(score_on_validation()[0])
    while run.next_epoch is not None:
        epoch = run.next_epoch
        training_loss = _run_one_adam_epoch(
            run.model,
            run.optimizer,
            architecture,
            training_data,
            epoch=epoch,
            torch=torch,
            nn=nn,
            noise_seed=run.seed,
            mse_warmup=run.is_warmup(epoch),
            beta_nll=settings["beta_nll"],
            gradient_clip_norm=settings["gradient_clip_norm"],
        )
        run.finish_epoch(training_loss, *score_on_validation())
        if on_run_state:
            on_run_state(run.state())
    return run.result()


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
    """Calculate R2, MAE/RMSE and ANNz+ photo-z metrics.

    R2 uses the evaluated split's own mean. Photo-z metrics are calculated only for explicitly selected redshift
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
    index_column: str | None = None,
    separator: str = ",",
    device: str = "auto",
) -> dict[str, int | str]:
    """Predict a catalogue in chunks and optionally export Jacobian uncertainties.

    index_column names a catalogue column whose values replace source_row, the
    row number, as the first column of the file.
    """
    if hasattr(source, "seek"):
        source.seek(0)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Read prediction data in bounded-size DataFrame chunks to control memory use.
    naming = PredictionIndex(source, separator, index_column)
    reader = pd.read_csv(
        source,
        sep=separator,
        chunksize=preparation.rows_per_batch,
        **naming.read_options,
    )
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
                row_numbers, labels = naming.values(chunk, valid)
                if not len(row_numbers):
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
