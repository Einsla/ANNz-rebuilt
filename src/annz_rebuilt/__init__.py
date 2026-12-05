"""Core components for local galaxy neural-network analysis."""

from .architecture import Architecture, NetworkStructure, architecture_from_selections
from .baseline import compare_point_and_gaussian
from .committee import (
    combine_modern_committee,
    evaluate_modern_committee,
    predict_modern_committee,
    total_uncertainty,
    write_modern_predictions_csv,
)
from .data_analysis import analyze_catalogue_csv
from .data_preparation import (
    DataPreparation,
    fit_data_preparation,
    iter_prepared_batches,
)
from .neural_network import (
    build_network,
    evaluate_model,
    train_model,
    write_predictions_csv,
)
from .project import ProjectArchive, create_project_zip, open_project_zip

__version__ = "5.0.0"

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
