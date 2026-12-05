"""Health check: compare a Gaussian network with the point (MSE) baseline.

Both networks use the same data split, architecture, activations, seed,
epochs and learning rate; only the output differs. On a held-out split we
then compare

* RMSE and bias (mean of prediction - truth) of both predictions;
* the Gaussian's typical learned width with the point model's RMS residual
  (an honest sigma_learned should be about the size of the real scatter);
* the Gaussian's 68% coverage: the fraction of objects whose true value lies
  within mu +/- sigma_learned (about 0.68 if the widths are well sized).

A Gaussian network that predicts clearly worse than the point baseline, or
whose coverage is far from 0.68, is a sign that something needs attention
(learning rate, epochs, warm-start, beta-NLL or the sigma floor).
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, Callable, Sequence

import numpy as np
import pandas as pd

from .architecture import DEFAULT_SIGMA_FLOOR, NetworkStructure
from .data_preparation import DataPreparation, iter_prepared_batches
from .neural_network import _device, _restore_model, _torch, split_output, train_model

DEFAULT_RMSE_TOLERANCE = 0.10  # warn if the Gaussian RMSE is >10% worse
DEFAULT_COVERAGE_RANGE = (0.60, 0.76)  # warn if 68% coverage falls outside


def compare_point_and_gaussian(
    source: str | Path | BinaryIO,
    network_structure: NetworkStructure,
    preparation: DataPreparation,
    *,
    hidden_activations: Sequence[str],
    epochs: int = 50,
    learning_rate: float = 0.001,
    early_stopping_patience: int | None = None,
    seed: int | None = None,
    split: str = "test",
    sigma_floor: float = DEFAULT_SIGMA_FLOOR,
    mse_warmup_epochs: int = 0,
    beta_nll: float = 0.0,
    gradient_clip_norm: float | None = None,
    rmse_tolerance: float = DEFAULT_RMSE_TOLERANCE,
    coverage_range: tuple[float, float] = DEFAULT_COVERAGE_RANGE,
    separator: str = ",",
    device: str = "auto",
    on_epoch: Callable[[dict], None] | None = None,
) -> dict:
    """Train a point and a Gaussian network identically and compare them.

    Returns a dict with "table" (one row per target and model), "warnings"
    (plain-language strings, empty if all is well) and "training" (best
    epoch and device for each model).
    """
    if split not in {"train", "validation", "test"}:
        raise ValueError("Choose train, validation, or test.")
    point = network_structure.with_activations(hidden_activations, "point")
    gaussian = network_structure.with_activations(
        hidden_activations, "gaussian", sigma_floor=sigma_floor
    )
    common = dict(
        epochs=epochs,
        learning_rate=learning_rate,
        separator=separator,
        device=device,
        early_stopping_patience=early_stopping_patience,
        initialization_seed=seed,
    )

    def tagged(model_name):
        def report(event):
            if on_epoch:
                on_epoch({**event, "model": model_name})

        return report

    point_result = train_model(
        source, point, preparation, on_epoch=tagged("point"), **common
    )
    gaussian_result = train_model(
        source,
        gaussian,
        preparation,
        on_epoch=tagged("gaussian"),
        mse_warmup_epochs=mse_warmup_epochs,
        beta_nll=beta_nll,
        gradient_clip_norm=gradient_clip_norm,
        **common,
    )

    torch, _ = _torch()
    target_device = _device(torch, device)
    point_model = _restore_model(
        point_result["checkpoint_bytes"], point, preparation, torch, target_device
    )[0]
    gaussian_model = _restore_model(
        gaussian_result["checkpoint_bytes"], gaussian, preparation, torch, target_device
    )[0]
    y_mean = np.asarray(preparation.target_mean, dtype=np.float64)
    y_scale = np.asarray(preparation.target_scale, dtype=np.float64)
    n_targets = len(preparation.target_columns)
    sums = {
        key: np.zeros(n_targets)
        for key in (
            "point_err",
            "point_sq",
            "gauss_err",
            "gauss_sq",
            "sigma",
            "sigma_sq",
            "covered",
        )
    }
    rows = 0
    with torch.no_grad():
        for batch in iter_prepared_batches(
            source, preparation, split=split, separator=separator
        ):
            if not len(batch[0]):
                continue
            x = torch.as_tensor(batch[0], dtype=torch.float32, device=target_device)
            truth = batch[1] * y_scale + y_mean
            point_pred = (
                point_model(x).cpu().numpy().astype(np.float64) * y_scale + y_mean
            )
            mu, sigma = split_output(gaussian_model(x), gaussian)
            mu = mu.cpu().numpy().astype(np.float64) * y_scale + y_mean
            sigma = sigma.cpu().numpy().astype(np.float64) * y_scale
            point_residual = point_pred - truth
            gauss_residual = mu - truth
            sums["point_err"] += point_residual.sum(axis=0)
            sums["point_sq"] += np.square(point_residual).sum(axis=0)
            sums["gauss_err"] += gauss_residual.sum(axis=0)
            sums["gauss_sq"] += np.square(gauss_residual).sum(axis=0)
            sums["sigma"] += sigma.sum(axis=0)
            sums["sigma_sq"] += np.square(sigma).sum(axis=0)
            sums["covered"] += (np.abs(gauss_residual) <= sigma).sum(axis=0)
            rows += len(truth)
    if not rows:
        raise ValueError(f"The {split} split has no rows to compare on.")

    table = []
    warnings = []
    low, high = coverage_range
    for i, target in enumerate(preparation.target_columns):
        point_rmse = float(np.sqrt(sums["point_sq"][i] / rows))
        gauss_rmse = float(np.sqrt(sums["gauss_sq"][i] / rows))
        coverage = float(sums["covered"][i] / rows)
        table.append(
            {
                "target": target,
                "model": "point (baseline)",
                "rows": rows,
                "RMSE": point_rmse,
                "bias": float(sums["point_err"][i] / rows),
                "rms_residual": point_rmse,
                "mean_sigma_learned": None,
                "rms_sigma_learned": None,
                "coverage_68": None,
            }
        )
        table.append(
            {
                "target": target,
                "model": "gaussian",
                "rows": rows,
                "RMSE": gauss_rmse,
                "bias": float(sums["gauss_err"][i] / rows),
                "rms_residual": gauss_rmse,
                "mean_sigma_learned": float(sums["sigma"][i] / rows),
                "rms_sigma_learned": float(np.sqrt(sums["sigma_sq"][i] / rows)),
                "coverage_68": coverage,
            }
        )
        if point_rmse > 0 and gauss_rmse > point_rmse * (1 + rmse_tolerance):
            warnings.append(
                f"{target}: the Gaussian RMSE ({gauss_rmse:.4g}) is "
                f"{100 * (gauss_rmse / point_rmse - 1):.0f}% worse than the point "
                f"baseline ({point_rmse:.4g}). Try more epochs, an MSE warm-start, "
                "beta-NLL (0.5) or a different learning rate."
            )
        if not low <= coverage <= high:
            direction = "too small" if coverage < low else "too large"
            warnings.append(
                f"{target}: 68% coverage is {coverage:.2f} (expected about 0.68, "
                f"range {low:.2f}-{high:.2f}), so sigma_learned looks {direction}."
            )
    return {
        "table": pd.DataFrame(table),
        "warnings": warnings,
        "training": {
            name: {
                "best_epoch": result["best_epoch"],
                "completed_epoch": result["completed_epoch"],
                "device": result["device"],
            }
            for name, result in (("point", point_result), ("gaussian", gaussian_result))
        },
    }
