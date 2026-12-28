"""Core components for local galaxy neural-network analysis.

The names below load their module the first time they are used (for example
``from annz_rebuilt import train_model``), so ``import annz_rebuilt`` itself is
quick. That keeps the web app's start-up short: it only loads what the page
needs at first.
"""

from __future__ import annotations

import importlib

__version__ = "5.12.0"

# Each public name and the module (in this package) that defines it.
_PUBLIC = {
    "Architecture": "architecture",
    "DataPreparation": "data_preparation",
    "NetworkStructure": "architecture",
    "ProjectArchive": "project",
    "analyze_catalogue_csv": "data_analysis",
    "architecture_from_selections": "architecture",
    "build_network": "neural_network",
    "combine_modern_committee": "committee",
    "compare_point_and_gaussian": "baseline",
    "create_project_zip": "project",
    "evaluate_model": "neural_network",
    "evaluate_modern_committee": "committee",
    "fit_data_preparation": "data_preparation",
    "iter_prepared_batches": "data_preparation",
    "open_project_zip": "project",
    "predict_modern_committee": "committee",
    "total_uncertainty": "committee",
    "train_model": "neural_network",
    "write_modern_predictions_csv": "committee",
    "write_predictions_csv": "neural_network",
}

__all__ = [
    "Architecture",
    "NetworkStructure",
    "DataPreparation",
    "ProjectArchive",
    "analyze_catalogue_csv",
    "architecture_from_selections",
    "build_network",
    "combine_modern_committee",
    "compare_point_and_gaussian",
    "create_project_zip",
    "evaluate_model",
    "evaluate_modern_committee",
    "fit_data_preparation",
    "iter_prepared_batches",
    "open_project_zip",
    "predict_modern_committee",
    "total_uncertainty",
    "train_model",
    "write_modern_predictions_csv",
    "write_predictions_csv",
]


def __getattr__(name: str):
    module_name = _PUBLIC.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f".{module_name}", __name__), name)
    globals()[name] = value  # later look-ups skip this function
    return value


def __dir__():
    return sorted(set(globals()) | set(_PUBLIC))
