"""Activation-function and learning-rate search shared by both interfaces.

The network shape (number of hidden layers and neurons per layer) stays fixed.
For each hidden layer the user picks one or more allowed activation functions;
every combination is trained once per learning rate with Adam, and the
candidate with the lowest validation loss wins. Candidates are trained in the
chosen output mode, so Gaussian candidates are ranked by validation NLL and
point candidates by validation MSE.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import BinaryIO, Callable, Sequence

import pandas as pd

from . import __version__
from .architecture import (
    DEFAULT_MIXTURE_COMPONENTS,
    DEFAULT_SIGMA_FLOOR,
    Architecture,
    NetworkStructure,
)
from .data_preparation import DataPreparation
from .group_training import train_together
from .neural_network import train_model
from .training_data import load_training_data

MAX_SEARCH_CANDIDATES = 24
# The largest network of a group trained together, relative to the smallest.
MAX_SIZE_RATIO = 4
SELECTION_METRICS = {
    "gaussian": "validation_gaussian_nll",
    "mixture": "validation_mixture_nll",
    "point": "validation_mean_squared_error",
}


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
    n_components: int = DEFAULT_MIXTURE_COMPONENTS,
    max_epochs: int = 100,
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
    means the defaults), and its early-stopping count starts only at the minimum
    learning rate, so max_epochs usually ends it.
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
    training_data = load_training_data(
        source,
        preparation,
        separator=separator,
        device=device,
        noise_columns=training_options.get("input_noise_columns"),
    )
    for index, (activations, rate) in enumerate(candidates):
        if on_candidate:
            on_candidate(index, len(candidates), activations, rate)
        architecture = network_structure.with_activations(
            activations,
            output_mode,
            sigma_floor=sigma_floor,
            n_components=n_components,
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
            early_stopping_after_min_lr=search_scheduler is not None,
            on_epoch=candidate_epoch,
            lr_scheduler=search_scheduler,
            training_data=training_data,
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
        "selection_metric": SELECTION_METRICS[winner.output_mode],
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


# ---------------------------------------------------------------------------
# Comparing candidate networks, with saved results
# ---------------------------------------------------------------------------
#
# A candidate is a list of hidden-layer sizes plus, for each layer, the
# activations to try there (one name fixes the layer). Every combination is
# trained once per learning rate. Each result is written as one JSON file in a
# "candidates" folder. The file records everything the result depends on (the
# "identity": catalogue fingerprint, split and scaling, inputs and targets,
# output mode, safeguards and search settings); a later search with exactly the
# same identity and candidate reuses the file instead of training again.

CANDIDATE_RESULT_FORMAT = 1


def plan_candidate_search(
    candidates: Sequence[dict],
    learning_rates: Sequence[float],
) -> list[tuple[tuple[int, ...], tuple[str, ...], float]]:
    """List every (hidden layers, activations, learning rate) to train.

    Each candidate is {"hidden_layers": [10, 5], "activations": [["tanh"],
    ["tanh", "relu"]]}: per layer, the activations to try. Duplicates are
    dropped, keeping the first.
    """
    rates = [float(rate) for rate in learning_rates]
    if not rates:
        raise ValueError("Choose at least one learning rate.")
    if not candidates:
        raise ValueError("Add at least one candidate network.")
    planned = []
    for number, candidate in enumerate(candidates, start=1):
        layers = tuple(int(n) for n in candidate.get("hidden_layers") or [])
        options = candidate.get("activations") or []
        if not layers:
            raise ValueError(f"Candidate {number} has no hidden layers.")
        if any(n < 1 for n in layers):
            raise ValueError(
                f"Candidate {number}: every layer needs 1 or more neurons."
            )
        if len(options) != len(layers) or not all(options):
            raise ValueError(
                f"Candidate {number}: choose at least one activation for every layer."
            )
        for combination in product(*options):
            for rate in rates:
                item = (layers, tuple(combination), rate)
                if item not in planned:
                    planned.append(item)
    return planned


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def candidate_result_key(
    identity: dict, hidden_layers, hidden_activations, learning_rate: float
) -> str:
    """A fingerprint of one candidate under one identity (hex SHA-256)."""
    payload = {
        "identity": json.loads(_canonical(identity)),
        "hidden_layers": [int(n) for n in hidden_layers],
        "hidden_activations": list(hidden_activations),
        "learning_rate": float(learning_rate),
    }
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def candidate_result_filename(hidden_layers, hidden_activations, rate, key) -> str:
    """A readable file name, e.g. 10-10_tanh-relu_lr0.001_3fa2c1d9e0.json."""
    layers = "-".join(str(int(n)) for n in hidden_layers)
    activations = "-".join(hidden_activations)
    return f"{layers}_{activations}_lr{float(rate):g}_{key[:10]}.json"


def load_candidate_result(folder: Path | None, key: str, identity: dict) -> dict | None:
    """The saved result with this key, if its identity matches exactly."""
    if folder is None or not Path(folder).is_dir():
        return None
    for path in Path(folder).glob(f"*_{key[:10]}.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (
            data.get("format") == CANDIDATE_RESULT_FORMAT
            and data.get("key") == key
            and _canonical(data.get("identity")) == _canonical(identity)
        ):
            return data
    return None


def _parameter_count(network: Architecture) -> int:
    sizes = [network.n_inputs, *network.hidden_layers, network.n_network_outputs]
    return sum((a + 1) * b for a, b in zip(sizes, sizes[1:]))


def _groups(architectures: dict[int, Architecture]) -> list[list[int]]:
    """Which candidates to train at the same time.

    They need the same number of layers. A small network takes the space of the
    largest one in its group, so very different sizes are kept apart.
    """
    order = sorted(
        architectures,
        key=lambda index: (
            len(architectures[index].hidden_layers),
            _parameter_count(architectures[index]),
            architectures[index].hidden_activations,
        ),
    )
    groups: list[list[int]] = []
    for index in order:
        network = architectures[index]
        first = architectures[groups[-1][0]] if groups else None
        if (
            first is not None
            and len(first.hidden_layers) == len(network.hidden_layers)
            and _parameter_count(network) <= MAX_SIZE_RATIO * _parameter_count(first)
        ):
            groups[-1].append(index)
        else:
            groups.append([index])
    # Networks with the same activations next to each other run fastest.
    return [
        sorted(
            group, key=lambda index: (architectures[index].hidden_activations, index)
        )
        for group in groups
    ]


def run_candidate_search(
    source: str | Path | BinaryIO,
    input_columns: Sequence[str],
    target_columns: Sequence[str],
    preparation: DataPreparation,
    *,
    candidates: Sequence[dict],
    learning_rates: Sequence[float],
    output_mode: str = "gaussian",
    sigma_floor: float = DEFAULT_SIGMA_FLOOR,
    n_components: int = DEFAULT_MIXTURE_COMPONENTS,
    max_epochs: int = 100,
    patience: int | None = 10,
    separator: str = ",",
    device: str = "auto",
    on_plan: Callable[[list[tuple], list[list[int]], dict[int, dict]], None]
    | None = None,
    on_candidate: Callable[[int, int, tuple, tuple, float, bool], None] | None = None,
    on_epoch: Callable[[dict], None] | None = None,
    lr_scheduler: dict | None = None,
    use_lr_scheduler: bool = False,
    results_folder: str | Path | None = None,
    identity: dict | None = None,
    **training_options,
) -> dict:
    """Rank candidate networks by validation loss, reusing saved results.

    results_folder: where one JSON file per trained candidate is written and
    looked up (None = never save or reuse). identity: what the results depend
    on; a saved file is reused only when its identity is identical (the
    search settings below are always added to it).
    Networks with the same number of layers and similar sizes are trained at
    the same time; every result is saved as soon as its network has finished.
    With use_lr_scheduler=True the early-stopping count of a network starts only at
    its minimum learning rate, so max_epochs usually ends it.
    on_plan(networks, groups, saved) is called once before the training: every
    (hidden layers, activations, learning rate), the indexes that train together
    in the order of training, and the reused results by index.
    Returned keys: results (DataFrame ranked by validation loss, with a
    "result" column saying "saved" or "trained"), hidden_layers,
    hidden_activations and learning_rate of the winner, best_validation_loss,
    reused and trained (counts) and config (JSON-ready summary).
    """
    if preparation.validation_fraction <= 0:
        raise ValueError("Comparing networks needs a validation split above 0%.")
    planned = plan_candidate_search(candidates, learning_rates)
    if len(planned) > MAX_SEARCH_CANDIDATES:
        raise ValueError(
            f"{len(planned)} networks planned; reduce the candidates, the "
            f"activations to try or the learning rates to {MAX_SEARCH_CANDIDATES} "
            "or fewer."
        )
    search_scheduler = dict(lr_scheduler or {}) if use_lr_scheduler else None
    full_identity = {
        "format": CANDIDATE_RESULT_FORMAT,
        **json.loads(_canonical(identity or {})),
        "input_columns": list(input_columns),
        "target_columns": list(target_columns),
        "output_mode": output_mode,
        "sigma_floor": float(sigma_floor),
        "max_epochs": int(max_epochs),
        "patience": int(patience) if patience else None,
        "lr_scheduler": json.loads(_canonical(search_scheduler)),
        "training_options": json.loads(_canonical(training_options)),
    }
    if output_mode == "mixture":
        # Only added for mixtures, so results saved before still match.
        full_identity["n_components"] = int(n_components)
    if search_scheduler is not None and output_mode != "point":
        # Up to 5.12.1 the scheduler misread negative losses, so results
        # saved with it then are not reused.
        full_identity["lr_scheduler_rule"] = 2
    if search_scheduler is not None and patience:
        # Before, the count started at the first epoch, so networks could stop
        # sooner. Those saved results are not reused.
        full_identity["early_stopping_rule"] = "after_min_lr"
    folder = Path(results_folder) if results_folder is not None else None
    keys = [
        candidate_result_key(full_identity, layers, activations, rate)
        for layers, activations, rate in planned
    ]
    outcomes: dict[int, dict] = {}
    for index, key in enumerate(keys):
        saved = load_candidate_result(folder, key, full_identity)
        if saved is not None:
            outcomes[index] = saved["result"]
            if on_candidate:
                on_candidate(index, len(planned), *planned[index], True)
    from_file = set(outcomes)

    def keep(index, result) -> None:
        """Note the result of a network that has just been trained, and save it."""
        layers, activations, rate = planned[index]
        outcome = outcomes[index] = {
            "validation_loss": result["best_validation_loss"],
            "best_epoch": result["best_epoch"],
            "epochs_run": result["completed_epoch"],
            "stopped_early": result["stopped_early"],
            "lr_scheduler": result["training_settings"]["lr_scheduler"],
        }
        if folder is None or outcome["validation_loss"] is None:
            return
        folder.mkdir(parents=True, exist_ok=True)
        record = {
            "format": CANDIDATE_RESULT_FORMAT,
            "key": keys[index],
            "hidden_layers": list(layers),
            "hidden_activations": list(activations),
            "learning_rate": rate,
            "result": outcome,
            "identity": full_identity,
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "annzplus_version": __version__,
        }
        name = candidate_result_filename(layers, activations, rate, keys[index])
        (folder / name).write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )

    def architecture_of(index):
        layers, activations, _ = planned[index]
        return NetworkStructure(
            tuple(input_columns), tuple(target_columns), tuple(layers)
        ).with_activations(
            activations,
            output_mode,
            sigma_floor=sigma_floor,
            n_components=n_components,
        )

    to_train = [index for index in range(len(planned)) if index not in outcomes]
    groups = _groups({index: architecture_of(index) for index in to_train})
    if on_plan:
        on_plan(planned, groups, dict(outcomes))
    if to_train:
        training_data = load_training_data(
            source,
            preparation,
            separator=separator,
            device=device,
            noise_columns=training_options.get("input_noise_columns"),
        )
    for group in groups:

        def candidate_epoch(position, event, group=group):
            if on_epoch:
                on_epoch(
                    {
                        **event,
                        "candidate": group[position] + 1,
                        "candidates": len(planned),
                        "group": [index + 1 for index in group],
                    }
                )

        def finished(states, results, group=group):
            for position, result in results.items():
                keep(group[position], result)

        if on_candidate:
            for index in group:
                on_candidate(index, len(planned), *planned[index], False)
        train_together(
            source,
            [architecture_of(index) for index in group],
            preparation,
            # The same seed for every candidate, as in train_model.
            [preparation.random_seed] * len(group),
            epochs=int(max_epochs),
            learning_rate=[planned[index][2] for index in group],
            separator=separator,
            device=device,
            early_stopping_patience=int(patience) if patience else None,
            early_stopping_after_min_lr=search_scheduler is not None,
            on_epoch=candidate_epoch,
            on_round=finished,
            lr_scheduler=search_scheduler,
            training_data=training_data,
            **training_options,
        )

    rows = []
    best = None
    reused, trained = len(from_file), len(to_train)
    for index, (layers, activations, rate) in enumerate(planned):
        outcome = outcomes[index]
        score = outcome["validation_loss"]
        rows.append(
            {
                "hidden_layers": "-".join(str(n) for n in layers),
                "activations": " / ".join(activations),
                "learning_rate": rate,
                "validation_loss": score,
                "best_epoch": outcome["best_epoch"],
                "epochs_run": outcome["epochs_run"],
                "stopped_early": outcome["stopped_early"],
                "result": "saved" if index in from_file else "trained",
            }
        )
        if score is not None and (best is None or score < best["score"]):
            best = {
                "score": score,
                "layers": list(layers),
                "activations": list(activations),
                "rate": rate,
                "outcome": outcome,
            }
    if best is None:
        raise ValueError(
            "No candidate produced a validation score. Check the validation split."
        )
    config = {
        "completed": True,
        "mode": "candidate_comparison",
        "candidates": [
            {
                "hidden_layers": [int(n) for n in c.get("hidden_layers") or []],
                "activations": [list(o) for o in c.get("activations") or []],
            }
            for c in candidates
        ],
        "learning_rates": [float(r) for r in learning_rates],
        "output_mode": output_mode,
        "max_epochs": int(max_epochs),
        "patience": int(patience) if patience is not None else None,
        "selection_metric": SELECTION_METRICS[output_mode],
        "best_validation_loss": float(best["score"]),
        "best_epoch": int(best["outcome"]["best_epoch"]),
        "best_learning_rate": float(best["rate"]),
        "best_hidden_layers": best["layers"],
        "best_hidden_activations": best["activations"],
        "lr_scheduler": best["outcome"].get("lr_scheduler"),
        "reused_results": reused,
        "trained_candidates": trained,
    }
    return {
        "results": pd.DataFrame(rows).sort_values(
            "validation_loss", na_position="last"
        ),
        "hidden_layers": best["layers"],
        "hidden_activations": best["activations"],
        "learning_rate": best["rate"],
        "best_validation_loss": best["score"],
        "reused": reused,
        "trained": trained,
        "config": config,
    }
