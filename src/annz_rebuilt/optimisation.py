"""Activation-function and learning-rate search shared by both interfaces.

The network shape (number of hidden layers and neurons per layer) stays fixed.
For each hidden layer the user picks one or more allowed activation functions;
every combination is trained once per learning rate with Adam, and the
candidate with the lowest validation loss wins. Candidates are trained in the
chosen output mode, so Gaussian candidates are ranked by validation NLL and
point candidates by validation MSE.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import BinaryIO, Callable, Sequence

import pandas as pd

from .architecture import DEFAULT_SIGMA_FLOOR, NetworkStructure
from .data_preparation import DataPreparation
from .neural_network import train_model

MAX_SEARCH_CANDIDATES = 24


def plan_activation_search(
    activation_choices: Sequence[Sequence[str]],
    learning_rates: Sequence[float],
) -> list[tuple[tuple[str, ...], float]]:
    """List every (activations per layer, learning rate) candidate to train."""
    if not activation_choices or not all(activation_choices):
        raise ValueError("Choose at least one activation for every hidden layer.")
    rates = [float(rate) for rate in learning_rates]
    if not rates:
        raise ValueError("Choose at least one learning rate.")
    return [
        (tuple(combination), rate)
        for combination in product(*activation_choices)
        for rate in rates
    ]


def run_activation_search(
    source: str | Path | BinaryIO,
    network_structure: NetworkStructure,
    preparation: DataPreparation,
    *,
    activation_choices: Sequence[Sequence[str]],
    learning_rates: Sequence[float],
    output_mode: str = "gaussian",
    sigma_floor: float = DEFAULT_SIGMA_FLOOR,
    max_epochs: int = 80,
    patience: int | None = 10,
    separator: str = ",",
    device: str = "auto",
    on_candidate: Callable[[int, int, tuple[str, ...], float], None] | None = None,
    on_epoch: Callable[[dict], None] | None = None,
    lr_scheduler: dict | None = None,
    use_lr_scheduler: bool = False,
    **training_options,
) -> dict:
    """Train every candidate and return the ranked results and the winner.

    training_options (e.g. Gaussian safeguards) are passed to train_model.
    The search keeps a constant learning rate by default, so candidates are
    compared on their starting learning rate alone. With use_lr_scheduler=True
    every candidate is trained with the lr_scheduler settings ({} or None
    means the defaults).
    Returned keys: results (DataFrame ranked by validation loss), architecture
    (winning Architecture), training (the winner's train_model result),
    learning_rate, best_validation_loss and config (a JSON-ready summary that
    is stored with saved projects).
    """
    if preparation.validation_fraction <= 0:
        raise ValueError("Optimisation needs a validation split above 0%.")
    candidates = plan_activation_search(activation_choices, learning_rates)
    if len(candidates) > MAX_SEARCH_CANDIDATES:
        raise ValueError(
            f"{len(candidates)} candidates planned; reduce the activation choices "
            f"or learning rates to {MAX_SEARCH_CANDIDATES} or fewer."
        )
    search_scheduler = None
    if use_lr_scheduler:
        search_scheduler = dict(lr_scheduler or {})
    rows = []
    best = None
    best_score = float("inf")
    for index, (activations, rate) in enumerate(candidates):
        if on_candidate:
            on_candidate(index, len(candidates), activations, rate)
        architecture = network_structure.with_activations(
            activations, output_mode, sigma_floor=sigma_floor
        )

        def candidate_epoch(event, index=index):
            if on_epoch:
                on_epoch(
                    {**event, "candidate": index + 1, "candidates": len(candidates)}
                )

        result = train_model(
            source,
            architecture,
            preparation,
            epochs=int(max_epochs),
            learning_rate=rate,
            separator=separator,
            device=device,
            early_stopping_patience=int(patience) if patience else None,
            on_epoch=candidate_epoch,
            lr_scheduler=search_scheduler,
            **training_options,
        )
        score = result["best_validation_loss"]
        row = {
            "hidden_layers": str(list(network_structure.hidden_layers)),
            "output_mode": architecture.output_mode,
            "learning_rate": rate,
            "best_epoch": result["best_epoch"],
            "epochs_run": result["completed_epoch"],
            "validation_loss": score,
            "stopped_early": result["stopped_early"],
        }
        row.update(
            {f"layer_{i + 1}_activation": name for i, name in enumerate(activations)}
        )
        rows.append(row)
        if score is not None and score < best_score:
            best_score = score
            best = {"architecture": architecture, "training": result, "rate": rate}

    if best is None:
        raise ValueError(
            "No candidate produced a validation score. Check the validation split."
        )
    winner = best["architecture"]
    config = {
        "completed": True,
        "mode": "per_layer_activation_grid",
        "activation_candidates_by_layer": [list(c) for c in activation_choices],
        "learning_rates": [float(r) for r in learning_rates],
        "network_structure": network_structure.to_config_dict(),
        "fixed_hidden_layers": list(network_structure.hidden_layers),
        "output_mode": winner.output_mode,
        "max_epochs": int(max_epochs),
        "patience": int(patience) if patience is not None else None,
        "selection_metric": "validation_gaussian_nll"
        if winner.is_probabilistic
        else "validation_mean_squared_error",
        "best_validation_loss": float(best_score),
        "best_epoch": int(best["training"]["best_epoch"]),
        "best_learning_rate": float(best["rate"]),
        "best_hidden_layers": list(winner.hidden_layers),
        "best_hidden_activations": list(winner.hidden_activations),
        "lr_scheduler": best["training"]["training_settings"]["lr_scheduler"],
    }
    return {
        "results": pd.DataFrame(rows).sort_values(
            "validation_loss", na_position="last"
        ),
        "architecture": winner,
        "training": best["training"],
        "learning_rate": best["rate"],
        "best_validation_loss": best_score,
        "config": config,
    }
