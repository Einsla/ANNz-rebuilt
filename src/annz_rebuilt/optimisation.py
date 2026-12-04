"""Activation-function search shared by the Streamlit app and the web app.

The network shape (number of hidden layers and neurons per layer) stays fixed.
For each hidden layer the user picks one or more allowed activation functions;
every combination is trained once (and, for Adam, once per learning rate) and
the candidate with the lowest validation loss wins.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import BinaryIO, Callable, Sequence

import pandas as pd

from .architecture import NetworkStructure
from .data_preparation import DataPreparation
from .neural_network import train_model

MAX_SEARCH_CANDIDATES = 24


def plan_activation_search(
    activation_choices: Sequence[Sequence[str]],
    learning_rates: Sequence[float],
    optimizer_name: str,
) -> list[tuple[tuple[str, ...], float]]:
    """List every (activations per layer, learning rate) candidate to train.

    vmmin chooses its own step length, so it uses a single placeholder rate.
    """
    if not activation_choices or not all(activation_choices):
        raise ValueError("Choose at least one activation for every hidden layer.")
    rates = (
        [float(rate) for rate in learning_rates] if optimizer_name == "adam" else [1.0]
    )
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
    optimizer_name: str = "adam",
    max_epochs: int = 80,
    patience: int | None = 10,
    separator: str = ",",
    device: str = "auto",
    on_candidate: Callable[[int, int, tuple[str, ...], float], None] | None = None,
    on_epoch: Callable[[dict], None] | None = None,
) -> dict:
    """Train every candidate and return the ranked results and the winner.

    Returned keys: results (DataFrame ranked by validation loss), architecture
    (winning Architecture), training (the winner's train_model result),
    learning_rate, best_validation_loss and config (a JSON-ready summary that
    is stored with saved projects).
    """
    if preparation.validation_fraction <= 0:
        raise ValueError("Optimisation needs a validation split above 0%.")
    candidates = plan_activation_search(
        activation_choices, learning_rates, optimizer_name
    )
    if len(candidates) > MAX_SEARCH_CANDIDATES:
        raise ValueError(
            f"{len(candidates)} candidates planned; reduce the activation choices "
            f"or learning rates to {MAX_SEARCH_CANDIDATES} or fewer."
        )
    rows = []
    best = None
    best_score = float("inf")
    for index, (activations, rate) in enumerate(candidates):
        if on_candidate:
            on_candidate(index, len(candidates), activations, rate)
        architecture = network_structure.with_activations(activations)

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
            optimizer_name=optimizer_name,
            separator=separator,
            device=device,
            early_stopping_patience=(
                int(patience) if optimizer_name == "adam" and patience else None
            ),
            on_epoch=candidate_epoch,
        )
        score = result["best_validation_loss"]
        row = {
            "hidden_layers": str(list(network_structure.hidden_layers)),
            "learning_rate": rate if optimizer_name == "adam" else None,
            "optimizer": optimizer_name,
            "best_step": result["best_epoch"],
            "steps_run": result["completed_epoch"],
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
        "learning_rates": [float(r) for r in learning_rates]
        if optimizer_name == "adam"
        else [],
        "network_structure": network_structure.to_config_dict(),
        "fixed_hidden_layers": list(network_structure.hidden_layers),
        "max_epochs": int(max_epochs),
        "patience": int(patience)
        if optimizer_name == "adam" and patience is not None
        else None,
        "optimizer": optimizer_name,
        "selection_metric": "validation_mean_squared_error",
        "best_validation_loss": float(best_score),
        "best_epoch": int(best["training"]["best_epoch"]),
        "best_learning_rate": float(best["rate"]) if optimizer_name == "adam" else None,
        "best_hidden_layers": list(winner.hidden_layers),
        "best_hidden_activations": list(winner.effective_activations),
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
