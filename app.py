"""Local Streamlit app for galaxy data preparation and neural-network analysis."""

from __future__ import annotations

import hashlib
import io
import json
import sys
from datetime import datetime
from itertools import product
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from annz_rebuilt import architecture_from_selections  # noqa: E402
from annz_rebuilt.architecture import (  # noqa: E402
    DEFAULT_SIGMA_FLOOR,
    SUPPORTED_ACTIVATIONS,
    NetworkStructure,
)
from annz_rebuilt.committee import (  # noqa: E402
    _pack_committee,
    evaluate_committee,
    evaluate_modern_committee,
    train_committee,
    write_committee_predictions_csv,
    write_modern_predictions_csv,
)
from annz_rebuilt.data_analysis import analyze_catalogue_csv  # noqa: E402
from annz_rebuilt.data_preparation import DataPreparation, fit_data_preparation  # noqa: E402
from annz_rebuilt.model_bundle import create_model_bundle, open_model_bundle  # noqa: E402
from annz_rebuilt.neural_network import (  # noqa: E402
    evaluate_model,
    train_model,
    write_predictions_csv,
)
from annz_rebuilt.optimisation import (  # noqa: E402
    MAX_SEARCH_CANDIDATES,
    run_activation_search,
)
from annz_rebuilt.project import create_project_zip, open_project_zip  # noqa: E402

# Streamlit configures the browser page before the app creates its widgets.
st.set_page_config(
    page_title="Galaxy Neural Network Analysis", page_icon="\U0001f30c", layout="wide"
)
st.title("Galaxy Neural Network Analysis")
st.write(
    "Prepare galaxy catalogue data, train a configurable neural network, evaluate it, "
    "make predictions, and save the project so training can continue later."
)


SINGLE_MODE = "Single network"
LEGACY_COMMITTEE_MODE = "Committee of networks"
MODERN_COMMITTEE_MODE = "Modern committee (deep ensemble)"
OUTPUT_LABELS = {
    "gaussian": "Gaussian (mean + learned width) - default",
    "point": "Point (baseline)",
}
# Gaussian-training safeguards kept in session state, with their defaults.
SAFEGUARD_KEYS = (
    ("mse_warmup_epochs", 0),
    ("beta_nll", 0.0),
    ("gradient_clip_norm", 5.0),
)
# Optional learning-rate scheduler (off by default), kept in session state.
LR_SCHEDULER_KEYS = (
    ("lr_enabled", False),
    ("lr_factor", 0.5),
    ("lr_patience", 10),
    ("lr_min_lr", 1e-6),
)
UNCERTAINTY_KEYS = (
    ("sigma_input_method", "jacobian"),
    ("mc_draws", 100),
    ("include_sigma_input_in_total", True),
)


def _training_mode_from_config(training_config: dict) -> str:
    """Map saved training settings (old or new) to a training-mode choice."""
    if training_config.get("committee_type") == "modern":
        return MODERN_COMMITTEE_MODE
    if training_config.get("committee_enabled", False):
        return LEGACY_COMMITTEE_MODE
    return SINGLE_MODE


def _restore_uncertainty_settings(training_config: dict) -> None:
    for key, default in UNCERTAINTY_KEYS:
        st.session_state[key] = training_config.get(key, default)
    saved_safeguards = training_config.get("safeguards") or {}
    for key, default in SAFEGUARD_KEYS:
        st.session_state[key] = saved_safeguards.get(key, default)
    st.session_state["members"] = int(training_config.get("committee_size") or 1)
    saved_scheduler = training_config.get("lr_scheduler_settings") or {}
    for key, default in LR_SCHEDULER_KEYS:
        st.session_state[key] = saved_scheduler.get(key.removeprefix("lr_"), default)


def _restore_output_settings(architecture_config: dict) -> None:
    st.session_state["output_mode"] = architecture_config.get("output_mode", "gaussian")
    st.session_state["sigma_floor"] = float(
        architecture_config.get("sigma_floor", DEFAULT_SIGMA_FLOOR)
    )


def _gaussian_training_options(output_mode: str) -> dict:
    """Safeguard settings for train_model; point networks use none."""
    if output_mode != "gaussian":
        return {}
    return {
        "mse_warmup_epochs": int(st.session_state.get("mse_warmup_epochs", 0)),
        "beta_nll": float(st.session_state.get("beta_nll", 0.0)),
        "gradient_clip_norm": float(st.session_state.get("gradient_clip_norm", 5.0)),
    }


def _lr_scheduler_option() -> dict | None:
    """Scheduler settings for train_model, or None for a constant learning rate."""
    if not st.session_state.get("lr_enabled", False):
        return None
    return {
        "factor": float(st.session_state["lr_factor"]),
        "patience": int(st.session_state["lr_patience"]),
        "min_lr": float(st.session_state["lr_min_lr"]),
    }


def _lr_scheduler_settings() -> dict:
    """The scheduler form, saved with projects so it can be restored."""
    return {
        key.removeprefix("lr_"): st.session_state.get(key, default)
        for key, default in LR_SCHEDULER_KEYS
    }


def _model_signature(architecture: dict, preparation: DataPreparation) -> str:
    return json.dumps(
        {"architecture": architecture, "preparation": preparation.to_config_dict()},
        sort_keys=True,
        separators=(",", ":"),
    )


def _refuse_mixture(architecture_config: dict) -> None:
    """This optional page has no mixture output; the main web app does."""
    if architecture_config.get("output_mode") == "mixture":
        raise ValueError(
            "This file holds a mixture (several peaks) network. Open it in the "
            "main app (Run_ANNzPlus.bat); this Streamlit page does not support it."
        )


def restore_project(zip_bytes: bytes) -> None:
    """Restore app settings, source data, reports, split settings, and checkpoint."""
    project = open_project_zip(zip_bytes)
    _refuse_mixture(project.architecture)
    st.session_state.pop("auto_tuned_architecture", None)
    st.session_state.pop("auto_tuning_results", None)
    config = project.architecture
    saved_training = project.training_config or {}
    st.session_state["training_config"] = saved_training
    st.session_state["auto_tuning_results"] = project.optimisation_results
    optimisation = saved_training.get("optimisation", {})
    if optimisation.get("completed"):
        st.session_state["auto_tuned_architecture"] = config
    for key, value in (
        ("search_mode", optimisation.get("mode", "Automatic")),
        ("search_activations", optimisation.get("activations", ["leaky_relu", "relu"])),
        ("search_learning_rates", optimisation.get("learning_rates", [0.0003, 0.001])),
        (
            "search_architectures_text",
            optimisation.get("manual_layouts_text", "64\n128,64\n128,128"),
        ),
        ("search_epochs", optimisation.get("max_epochs", 80)),
        ("search_patience", optimisation.get("patience", 10)),
        ("epochs", saved_training.get("additional_epochs", 10)),
        ("learning_rate", saved_training.get("learning_rate", 0.001)),
    ):
        st.session_state[key] = value
    _restore_uncertainty_settings(saved_training)
    _restore_output_settings(config)
    st.session_state["loaded_project_fingerprint"] = hashlib.sha256(
        zip_bytes
    ).hexdigest()
    st.session_state["loaded_data_source_name"] = project.data_source_name
    st.session_state["loaded_data_source_bytes"] = project.data_source_bytes
    st.session_state["loaded_data_source_sha256"] = project.data_source_sha256
    st.session_state["saved_quality_summary"] = project.quality_summary
    st.session_state["saved_sample_correlations"] = project.sample_correlations
    st.session_state["inputs"] = config.get("input_columns", [])
    st.session_state["targets"] = config.get("target_columns", [])
    layers = config.get("hidden_layers", [10])
    st.session_state["layer_count"] = len(layers)
    st.session_state["configured_hidden_activations"] = config.get("hidden_activations")
    for index, size in enumerate(layers):
        st.session_state[f"layer_{index}"] = int(size)

    preparation_config = project.data_preparation
    preparation = (
        DataPreparation.from_config_dict(preparation_config)
        if preparation_config is not None
        else None
    )
    st.session_state["data_preparation"] = preparation
    if preparation is not None:
        st.session_state["train_share_percent"] = round(
            preparation.train_fraction * 100
        )
        st.session_state["validation_share_percent"] = round(
            preparation.validation_fraction * 100
        )
        st.session_state["rows_per_batch"] = preparation.rows_per_batch
        st.session_state["training_batch_size"] = preparation.batch_size
        st.session_state["random_seed"] = preparation.random_seed
        st.session_state["data_preparation_signature"] = (
            project.data_source_sha256,
            preparation.input_columns,
            preparation.target_columns,
            preparation.train_fraction,
            preparation.validation_fraction,
            preparation.random_seed,
            preparation.rows_per_batch,
            preparation.batch_size,
        )
    else:
        st.session_state["data_preparation_signature"] = None
    st.session_state["trained_checkpoint"] = project.checkpoint_bytes
    st.session_state["training_history"] = project.training_history
    history = project.training_history
    st.session_state["last_epoch"] = (
        int(history["epoch"].max())
        if history is not None and not history.empty and "epoch" in history
        else 0
    )
    st.session_state["evaluation_report"] = None
    st.session_state["checkpoint_signature"] = (
        _model_signature(config, preparation)
        if project.checkpoint_bytes is not None and preparation is not None
        else None
    )


model_upload = st.file_uploader(
    "Load a trained ANNzPlus model (.annzmodel)  -  no retraining required",
    type=["annzmodel"],
    key="trained_model_upload",
    help="Restores network weights, architecture, fitted scaling, training settings and loss history. Upload a prediction catalogue below.",
)
if model_upload is not None:
    model_blob = model_upload.getvalue()
    model_fingerprint = hashlib.sha256(model_blob).hexdigest()
    if st.session_state.get("loaded_model_bundle_fingerprint") != model_fingerprint:
        try:
            bundle = open_model_bundle(model_blob)
            config = bundle.architecture
            _refuse_mixture(config)
            preparation = DataPreparation.from_config_dict(bundle.data_preparation)
            st.session_state["inputs"] = config["input_columns"]
            st.session_state["targets"] = config["target_columns"]
            st.session_state["layer_count"] = len(config["hidden_layers"])
            st.session_state["configured_hidden_activations"] = config.get(
                "hidden_activations"
            )
            for index, width in enumerate(config["hidden_layers"]):
                st.session_state[f"layer_{index}"] = int(width)
            st.session_state["data_preparation"] = preparation
            st.session_state["trained_checkpoint"] = bundle.checkpoint_bytes
            st.session_state["training_history"] = bundle.training_history
            st.session_state["evaluation_report"] = bundle.evaluation_report
            st.session_state["training_config"] = bundle.training_config
            saved_error_mapping = bundle.training_config.get(
                "prediction_error_columns", {}
            )
            for input_name in config["input_columns"]:
                st.session_state[f"committee_error_column_{input_name}"] = (
                    saved_error_mapping.get(input_name, "Not provided")
                )
            st.session_state["prediction_error_columns"] = saved_error_mapping
            _restore_uncertainty_settings(bundle.training_config)
            _restore_output_settings(config)
            st.session_state["auto_tuning_results"] = bundle.optimisation_results
            st.session_state["learning_rate"] = (
                bundle.training_config.get("learning_rate") or 0.001
            )
            st.session_state["model_bundle_loaded"] = True
            st.session_state["loaded_model_bundle_fingerprint"] = model_fingerprint
            st.session_state["checkpoint_signature"] = _model_signature(
                config, preparation
            )
            st.session_state["data_preparation_signature"] = None
            st.success(
                "Trained model restored. Upload a catalogue containing the saved input columns to generate predictions without retraining."
            )
        except (ValueError, KeyError, TypeError) as exc:
            st.error(f"Could not load trained model: {exc}")
            st.stop()

project_upload = st.file_uploader("Open a saved project ZIP (optional)", type=["zip"])
if project_upload is not None:
    project_bytes = project_upload.getvalue()
    fingerprint = hashlib.sha256(project_bytes).hexdigest()
    if st.session_state.get("loaded_project_fingerprint") != fingerprint:
        try:
            restore_project(project_bytes)
            st.success("Project settings and any saved training progress were loaded.")
        except (ValueError, KeyError, TypeError) as exc:
            st.error(f"Could not open project: {exc}")
            st.stop()

if st.session_state.get("model_bundle_loaded") and st.button(
    "Exit prediction-only mode and configure a new training run"
):
    for key in (
        "model_bundle_loaded",
        "loaded_model_bundle_fingerprint",
        "trained_checkpoint",
        "training_history",
        "checkpoint_signature",
        "data_preparation",
        "data_preparation_signature",
    ):
        st.session_state.pop(key, None)
    st.rerun()

uploaded = st.file_uploader(
    "Upload a prediction catalogue (CSV or TSV with a header row)"
    if st.session_state.get("model_bundle_loaded")
    else "Upload a galaxy catalogue (CSV or TSV with a header row)",
    type=["csv", "tsv"],
    key="data_source_upload",
)
saved_data = st.session_state.get("loaded_data_source_bytes")
if saved_data is not None:
    data_source_bytes = saved_data
    data_source_name = st.session_state.get("loaded_data_source_name") or "galaxies.csv"
    st.caption(f"Using the data source saved in the project: {data_source_name}")
elif uploaded is not None:
    data_source_bytes = uploaded.getvalue()
    data_source_name = uploaded.name
else:
    st.info(
        "Upload a galaxy catalogue or open a project ZIP that contains its data source."
    )
    st.stop()

data_fingerprint = hashlib.sha256(data_source_bytes).hexdigest()
if st.session_state.get("data_source_fingerprint") != data_fingerprint:
    st.session_state["data_source_fingerprint"] = data_fingerprint
    st.session_state["catalogue_analysis"] = None
    if st.session_state.get(
        "loaded_data_source_sha256"
    ) != data_fingerprint and not st.session_state.get("model_bundle_loaded"):
        st.session_state["data_preparation"] = None
        st.session_state["data_preparation_signature"] = None
        st.session_state["trained_checkpoint"] = None
        st.session_state["checkpoint_signature"] = None
        st.session_state["training_history"] = None
        st.session_state["evaluation_report"] = None
        st.session_state.pop("auto_tuned_architecture", None)
        st.session_state.pop("auto_tuning_results", None)
        st.session_state["saved_quality_summary"] = None
        st.session_state["saved_sample_correlations"] = None

separator = "\t" if data_source_name.lower().endswith(".tsv") else ","
try:
    preview = pd.read_csv(io.BytesIO(data_source_bytes), sep=separator, nrows=100)
    preview.columns = [str(column).lstrip("#").strip() for column in preview.columns]
except (
    pd.errors.ParserError,
    pd.errors.EmptyDataError,
    UnicodeDecodeError,
    ValueError,
    OSError,
) as exc:
    st.error(f"Could not read the file as a headered CSV/TSV table: {exc}")
    st.stop()
if len(set(preview.columns)) != len(preview.columns):
    st.error("Column names must be unique after removing a leading #.")
    st.stop()
columns = list(preview.columns)
for key in ("inputs", "targets"):
    if key in st.session_state and not st.session_state.get("model_bundle_loaded"):
        st.session_state[key] = [
            name for name in st.session_state[key] if name in columns
        ]

st.caption(
    f"Previewing up to {len(preview):,} rows \u00b7 {len(columns)} variables \u00b7 "
    f"source: {data_source_name}"
)
# A pandas DataFrame is a table; st.dataframe displays it interactively in the browser.
st.dataframe(preview.head(10), use_container_width=True)

st.subheader("1. Choose the variables")
if st.session_state.get("model_bundle_loaded"):
    inputs = st.session_state.get("inputs", [])
    targets = st.session_state.get("targets", [])
    missing_model_inputs = [name for name in inputs if name not in columns]
    if missing_model_inputs:
        st.error(
            "Prediction catalogue is missing model inputs: "
            + ", ".join(missing_model_inputs)
        )
        st.stop()
    st.info(
        "Loaded model inputs: "
        + ", ".join(inputs)
        + " | Predicted target(s): "
        + ", ".join(targets)
    )
else:
    inputs = st.multiselect(
        "Input variables  -  what information should the model use?",
        columns,
        key="inputs",
        help="For example: veldisp, deVAB_u, and deVRad_u.",
    )
    targets = st.multiselect(
        "Target variable(s)  -  what should the model learn to predict?",
        columns,
        key="targets",
        help="For example: z. Inputs and targets must be separate.",
    )

st.subheader("2. Analyze the galaxy data")
st.write(
    "Scan the full file in chunks for missing, non-numeric, infinite, and finite values, "
    "then review summary statistics and exploratory correlations."
)
rows_per_batch = st.number_input(
    "Rows analyzed per batch",
    min_value=1_000,
    max_value=1_000_000,
    value=50_000,
    step=1_000,
    key="rows_per_batch",
)
if st.button(
    "Analyze data", disabled=st.session_state.get("model_bundle_loaded", False)
):
    try:
        with st.spinner("Scanning the catalogue in batches..."):
            # Scan the catalogue in chunks; session_state preserves the result across Streamlit reruns.
            st.session_state["catalogue_analysis"] = analyze_catalogue_csv(
                io.BytesIO(data_source_bytes),
                separator=separator,
                rows_per_batch=int(rows_per_batch),
                sample_columns=[*inputs, *targets],
            )
    except (ValueError, KeyError, OSError) as exc:
        st.error(f"Could not analyze this data source: {exc}")

analysis = st.session_state.get("catalogue_analysis")
quality_summary = None
sample_correlations = None
if analysis is not None:
    quality_summary, sample, analyzed_rows = analysis
    st.success(f"Analyzed {analyzed_rows:,} rows.")
    st.dataframe(quality_summary, use_container_width=True)
    selected = list(dict.fromkeys([*inputs, *targets]))
    selected = [name for name in selected if name in sample.columns]
    # .loc selects named columns; pd.to_numeric converts values to numbers (invalid entries become NaN).
    sample_numbers = sample.loc[:, selected].apply(pd.to_numeric, errors="coerce")
    sample_numbers = sample_numbers.replace(
        [float("inf"), float("-inf")], float("nan")
    ).dropna()
    if len(selected) >= 2 and not sample_numbers.empty:
        sample_correlations = sample_numbers.corr()
        st.markdown("**Exploratory correlation matrix**")
        st.dataframe(sample_correlations, use_container_width=True)
        st.caption("Correlation values use a sample of up to 20,000 rows.")
elif st.session_state.get("saved_quality_summary") is not None:
    quality_summary = st.session_state["saved_quality_summary"]
    sample_correlations = st.session_state.get("saved_sample_correlations")
    st.caption("Showing analysis reports saved in the opened project.")
    st.dataframe(quality_summary, use_container_width=True)
    if sample_correlations is not None:
        st.dataframe(sample_correlations, use_container_width=True)

st.subheader("3. Prepare training data")
st.write(
    "Invalid selected rows are skipped. Scaling values are learned from the training split "
    "only, then applied to validation and test data."
)
a, b = st.columns(2)
with a:
    train_percent = st.slider(
        "Training share (%)", 50, 90, 70, step=5, key="train_share_percent"
    )
max_validation = min(40, 100 - train_percent)
if st.session_state.get("validation_share_percent", 15) > max_validation:
    st.session_state["validation_share_percent"] = max_validation
with b:
    validation_percent = st.slider(
        "Validation share (%)",
        0,
        max_validation,
        min(15, max_validation),
        step=5,
        key="validation_share_percent",
    )
test_percent = 100 - train_percent - validation_percent
st.caption(f"Test share: {test_percent}%")
seed_col, batch_col = st.columns(2)
with seed_col:
    random_seed = st.number_input(
        "Random split seed", 0, 2_147_483_647, 42, step=1, key="random_seed"
    )
with batch_col:
    training_batch_size = st.number_input(
        "Training mini-batch size",
        128,
        65_536,
        512,
        step=128,
        key="training_batch_size",
        help="Rows fed to the neural network at a time. Smaller batches use less GPU memory.",
    )

current_preparation_signature = (
    data_fingerprint,
    tuple(inputs),
    tuple(targets),
    train_percent / 100,
    validation_percent / 100,
    int(random_seed),
    int(rows_per_batch),
    int(training_batch_size),
)
if st.session_state.get("data_preparation_signature") not in {
    None,
    current_preparation_signature,
} and not st.session_state.get("model_bundle_loaded"):
    st.session_state["data_preparation"] = None
    st.session_state["trained_checkpoint"] = None
    st.session_state["checkpoint_signature"] = None
    st.session_state["training_history"] = None
    st.session_state.pop("auto_tuning_results", None)
if st.session_state.get(
    "data_preparation_signature"
) != current_preparation_signature and not st.session_state.get("model_bundle_loaded"):
    st.session_state["data_preparation"] = None
    st.session_state["data_preparation_signature"] = current_preparation_signature

if st.button(
    "Prepare data splits", disabled=st.session_state.get("model_bundle_loaded", False)
):
    try:
        with st.spinner("Scanning rows and fitting training-only scaling..."):
            preparation = fit_data_preparation(
                io.BytesIO(data_source_bytes),
                inputs,
                targets,
                separator=separator,
                rows_per_batch=int(rows_per_batch),
                batch_size=int(training_batch_size),
                train_fraction=train_percent / 100,
                validation_fraction=validation_percent / 100,
                random_seed=int(random_seed),
            )
        st.session_state["data_preparation"] = preparation
        st.session_state["data_preparation_signature"] = current_preparation_signature
    except (ValueError, KeyError, OSError) as exc:
        st.error(f"Could not prepare this data source: {exc}")

preparation = st.session_state.get("data_preparation")
if preparation is not None:
    st.success(
        f"{preparation.usable_rows:,} usable rows, {preparation.dropped_rows:,} skipped."
    )
    st.dataframe(
        pd.DataFrame(
            {
                "split": preparation.rows_by_split.keys(),
                "rows": preparation.rows_by_split.values(),
            }
        ),
        hide_index=True,
        use_container_width=True,
    )
    scaling = []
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
    ):
        scaling.extend(
            {"variable": n, "role": role, "training_mean": m, "training_scale": s}
            for n, m, s in zip(names, means, scales)
        )
    st.markdown("**Scaling learned from training rows**")
    st.dataframe(pd.DataFrame(scaling), hide_index=True, use_container_width=True)
else:
    st.info("Prepare the data splits before training.")

st.subheader("4. Describe the network")
layer_count = st.number_input("Hidden layers", 1, 10, 1, step=1, key="layer_count")
neurons = [
    int(
        st.number_input(
            f"Neurons in hidden layer {layer + 1}",
            1,
            4096,
            10,
            step=1,
            key=f"layer_{layer}",
        )
    )
    for layer in range(int(layer_count))
]
st.session_state.setdefault("output_mode", "gaussian")
st.session_state.setdefault("sigma_floor", DEFAULT_SIGMA_FLOOR)
output_mode = st.radio(
    "Output",
    ["gaussian", "point"],
    format_func=OUTPUT_LABELS.get,
    horizontal=True,
    key="output_mode",
    help="Gaussian networks predict a mean and a learned width (sigma_learned). "
    "Point networks predict one value with MSE and are kept as a baseline for "
    "comparison and health checks.",
)
sigma_floor = DEFAULT_SIGMA_FLOOR
if output_mode == "gaussian":
    sigma_floor = float(
        st.number_input(
            "Minimum sigma (scaled target units)",
            min_value=0.000001,
            max_value=0.5,
            step=0.0005,
            format="%.6f",
            key="sigma_floor",
            help="The learned width can never be smaller than this. 0.001 is 0.1% "
            "of the target's training standard deviation.",
        )
    )
architecture = None
network_structure = None
try:
    network_structure = NetworkStructure(tuple(inputs), tuple(targets), tuple(neurons))
    configured_activations = st.session_state.get("configured_hidden_activations")
    if configured_activations is not None and len(configured_activations) != len(
        network_structure.hidden_layers
    ):
        configured_activations = None
    # Keep manual training and legacy loading compatible; optimisation selects
    # explicit per-layer functions and replaces this neutral placeholder.
    architecture = network_structure.with_activations(
        configured_activations or ("tanh",) * len(network_structure.hidden_layers),
        output_mode,
        sigma_floor=sigma_floor,
    )
    st.caption(
        f"Network structure: {len(network_structure.input_columns)} input(s)  ->  "
        f"{'  ->  '.join(map(str, network_structure.hidden_layers))}  ->  "
        f"{len(network_structure.target_columns)} output(s)"
    )
    st.caption(
        "Choose activation candidates for each hidden layer in the optimisation section. "
        "If you skip optimisation and train directly, tanh is used in every hidden layer."
    )
except ValueError as exc:
    st.info(f"Choose valid inputs and targets to configure the network: {exc}")

# A completed search remains selected across Streamlit reruns until cleared.
tuned_config = st.session_state.get("auto_tuned_architecture")
if (
    tuned_config
    and architecture is not None
    and tuned_config.get("input_columns") == list(inputs)
    and tuned_config.get("target_columns") == list(targets)
    and tuned_config.get("hidden_layers") == list(network_structure.hidden_layers)
):
    architecture = architecture_from_selections(
        tuned_config["input_columns"],
        tuned_config["target_columns"],
        tuned_config["hidden_layers"],
        hidden_activations=tuned_config["hidden_activations"],
        output_mode=output_mode,
        sigma_floor=sigma_floor,
    )

if architecture is not None and preparation is not None:
    device_choice = "auto"  # CUDA when available; otherwise CPU.
    st.subheader("5. Optimise the network")
    st.write(
        "The architecture you described above is kept fixed. Optimisation tests "
        "activation-function combinations independently for each hidden layer."
    )
    st.caption(
        "The number of hidden layers and the neuron count in every layer will not "
        "change. Candidates use the same data splits; the test split is reserved "
        "for the final evaluation."
    )
    if preparation.validation_fraction <= 0:
        st.warning(
            "Set a validation share above 0% in section 3 before running optimisation."
        )
    else:
        st.caption(
            f"Candidates are trained with Adam as {OUTPUT_LABELS[output_mode]} "
            "networks and ranked by validation "
            + ("NLL." if output_mode == "gaussian" else "MSE.")
        )
        st.markdown("**Activation functions to test in each hidden layer**")
        activation_choices = []
        for layer_index, _ in enumerate(network_structure.hidden_layers):
            selected_activations = st.multiselect(
                f"Hidden layer {layer_index + 1}  -  permitted activations",
                sorted(SUPPORTED_ACTIVATIONS),
                default=[],
                key=f"search_layer_{layer_index}_activations",
                help="Select one or more functions. Every combination across layers will be tested.",
            )
            activation_choices.append(selected_activations)

        search_col1, search_col2 = st.columns(2)
        with search_col1:
            search_learning_rates = st.multiselect(
                "Learning rates to compare",
                [0.0001, 0.0003, 0.001, 0.003, 0.01],
                default=[0.0003, 0.001],
                key="search_learning_rates",
                format_func=lambda value: f"{value:g}",
            )
            search_epochs = st.number_input(
                "Maximum epochs per candidate",
                5,
                300,
                80,
                step=5,
                key="search_epochs",
            )
        with search_col2:
            search_patience = st.number_input(
                "Early-stopping patience",
                2,
                40,
                10,
                step=1,
                key="search_patience",
                help="Stop a candidate after this many epochs without validation-loss improvement.",
            )
            st.write("**Fixed network architecture**")
            st.code(
                "  ->  ".join(
                    map(
                        str,
                        [
                            architecture.n_inputs,
                            *architecture.hidden_layers,
                            architecture.n_outputs,
                        ],
                    )
                )
            )
        valid_activation_choices = all(activation_choices)
        activation_combinations = (
            list(product(*activation_choices)) if valid_activation_choices else []
        )
        candidate_count = len(activation_combinations) * len(search_learning_rates)
        search_summary = (
            f"{len(activation_combinations)} activation combinations × "
            f"{len(search_learning_rates)} learning-rate settings"
        )
        st.caption(
            f"Planned search: {search_summary} = {candidate_count} candidates. "
            f"Architecture fixed at {list(architecture.hidden_layers)}."
        )
        if candidate_count > MAX_SEARCH_CANDIDATES:
            st.warning(
                f"Please reduce the activation selections or learning rates to {MAX_SEARCH_CANDIDATES} candidates or fewer."
            )
        if st.button(
            "Run optimisation",
            type="primary",
            disabled=(
                not valid_activation_choices
                or not search_learning_rates
                or candidate_count > MAX_SEARCH_CANDIDATES
                or preparation.validation_fraction <= 0
                or st.session_state.get("model_bundle_loaded", False)
            ),
        ):
            search_progress = st.progress(0.0)
            search_status = st.empty()
            try:

                def show_candidate(index, total, activations, rate):
                    search_status.write(
                        f"Candidate {index + 1}/{total}: layer activations "
                        f"[{' / '.join(activations)}], learning rate {rate:g}"
                    )
                    search_progress.progress(index / total)

                def show_epoch(event):
                    message = (
                        f"Candidate {event['candidate']}/{event['candidates']}  -  "
                        f"epoch {event['epoch']}"
                    )
                    if event["validation_loss"] is not None:
                        message += (
                            f"  -  validation loss {event['validation_loss']:.6g}"
                        )
                    search_status.write(message)

                search = run_activation_search(
                    io.BytesIO(data_source_bytes),
                    network_structure,
                    preparation,
                    activation_choices=activation_choices,
                    learning_rates=search_learning_rates,
                    output_mode=output_mode,
                    sigma_floor=sigma_floor,
                    max_epochs=int(search_epochs),
                    patience=search_patience,
                    separator=separator,
                    device=device_choice,
                    on_candidate=show_candidate,
                    on_epoch=show_epoch,
                    **_gaussian_training_options(output_mode),
                )
                search_progress.progress(1.0)
                best_architecture = search["architecture"]
                best_training = search["training"]
                best_result = {"learning_rate": search["learning_rate"]}
                best_score = search["best_validation_loss"]
                results_frame = search["results"]
                optimisation_config = search["config"]
                st.session_state["auto_tuned_architecture"] = (
                    best_architecture.to_config_dict()
                )
                st.session_state["configured_hidden_activations"] = list(
                    best_architecture.hidden_activations
                )
                winner_checkpoint = best_training["checkpoint_bytes"]
                if best_architecture.is_probabilistic:
                    # Gaussian models are modern committees; this one has one member.
                    winner_checkpoint = _pack_committee(
                        [winner_checkpoint],
                        {
                            "committee_size": 1,
                            "committee_type": "modern",
                            "output_mode": "gaussian",
                            "input_noise_columns": {},
                        },
                    )
                st.session_state["trained_checkpoint"] = winner_checkpoint
                st.session_state["checkpoint_signature"] = _model_signature(
                    best_architecture.to_config_dict(), preparation
                )
                st.session_state["training_history"] = best_training["history"]
                st.session_state["last_epoch"] = best_training["completed_epoch"]
                st.session_state["learning_rate"] = best_result["learning_rate"]
                st.session_state["training_config"] = {
                    "learning_rate": float(best_result["learning_rate"]),
                    "device": device_choice,
                    "additional_epochs": 10,
                    "optimisation": optimisation_config,
                    "output_mode": best_architecture.output_mode,
                    "committee_size": 1,
                    "committee_enabled": best_architecture.is_probabilistic,
                    "committee_type": "modern"
                    if best_architecture.is_probabilistic
                    else None,
                }
                st.session_state["evaluation_report"] = None
                st.session_state["auto_tuning_results"] = results_frame
                architecture = best_architecture
                st.success(
                    f"Optimisation complete. Best validation loss: {best_score:.6g}; "
                    f"best layer activations: {list(best_architecture.hidden_activations)}."
                )
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(f"Automatic optimisation did not finish: {exc}")

    if st.session_state.get("auto_tuning_results") is not None:
        st.markdown("**Hyperparameter search results (ranked by validation loss)**")
        st.dataframe(
            st.session_state["auto_tuning_results"],
            hide_index=True,
            use_container_width=True,
        )
        if st.session_state.get("auto_tuned_architecture"):
            st.info(
                "The winning architecture, checkpoint, and optimisation settings are selected. "
                "They will be included in the project ZIP."
            )
        if st.button("Clear optimisation result and use manual settings"):
            for key in (
                "auto_tuned_architecture",
                "auto_tuning_results",
                "configured_hidden_activations",
                "trained_checkpoint",
                "checkpoint_signature",
                "training_history",
                "evaluation_report",
                "training_config",
            ):
                st.session_state.pop(key, None)
            st.rerun()

if architecture is not None and preparation is not None:
    model_signature = _model_signature(architecture.to_config_dict(), preparation)
    if st.session_state.get("checkpoint_signature") not in {None, model_signature}:
        st.session_state["trained_checkpoint"] = None
        st.session_state["training_history"] = None
        st.session_state["evaluation_report"] = None
    st.session_state["checkpoint_signature"] = model_signature

    st.markdown("**Input measurement-error columns**")
    st.caption(
        "For each model input, select the catalogue column containing its 1-sigma "
        "measurement uncertainty, or 'Not provided'. Errors must use the same units "
        "as their inputs. They are never extra network inputs. They are used for "
        "prediction and evaluation uncertainty, and optionally as training-input "
        "noise in a modern committee."
    )
    error_mapping = {}
    error_column_options = [
        name for name in columns if name not in architecture.input_columns
    ]
    with st.expander("Map uncertainty columns to model inputs", expanded=False):
        for input_name in architecture.input_columns:
            options = ["Not provided", *error_column_options]
            saved_selection = st.session_state.get(
                f"committee_error_column_{input_name}", "Not provided"
            )
            selected_error = st.selectbox(
                f"Measurement error for {input_name}",
                options,
                index=options.index(saved_selection)
                if saved_selection in options
                else 0,
                key=f"committee_error_column_{input_name}",
                help=f"Choose the 1-sigma uncertainty column corresponding to {input_name}.",
            )
            if selected_error != "Not provided":
                error_mapping[input_name] = selected_error
    st.session_state["prediction_error_columns"] = error_mapping

    st.subheader("6. Train the network")
    # Streamlit widgets return the selected value; keys retain widget values between reruns.
    st.session_state.setdefault("members", 1)
    for key, default in SAFEGUARD_KEYS:
        st.session_state.setdefault(key, default)
    committee_size = int(
        st.number_input(
            "Members (1 = a single network)",
            min_value=1,
            max_value=20,
            step=1,
            key="members",
            help="More members give a committee. Gaussian members form a modern "
            "committee (deep ensemble); point members use the legacy ANNzPlus "
            "committee rules.",
        )
    )
    if output_mode == "gaussian":
        training_mode = MODERN_COMMITTEE_MODE
    else:
        training_mode = SINGLE_MODE if committee_size == 1 else LEGACY_COMMITTEE_MODE
    is_committee_mode = training_mode != SINGLE_MODE
    input_noise_columns = {}
    if (
        st.session_state.get("trained_checkpoint")
        and not st.session_state.get("model_bundle_loaded", False)
        and _training_mode_from_config(st.session_state.get("training_config", {}))
        != training_mode
    ):
        st.session_state["trained_checkpoint"] = None
        st.session_state["training_history"] = None
        st.session_state["evaluation_report"] = None
        st.session_state["training_config"] = {}
    if output_mode == "gaussian":
        st.caption(
            "Each member outputs a mean and a learned width (sigma_learned) and is "
            "trained with the Gaussian negative log-likelihood using Adam. "
            "prediction = mean of member means; sigma_model = spread of member "
            "means (0 with one member); sigma_learned = sqrt(mean of member widths "
            "squared)."
        )
        use_input_noise = st.checkbox(
            "Add Gaussian noise to training inputs from the mapped error columns "
            "(redrawn every epoch)",
            key="use_training_input_noise",
            disabled=not error_mapping,
            help="Map at least one error column above to enable this option.",
        )
        if use_input_noise and error_mapping:
            input_noise_columns = dict(error_mapping)
        with st.expander("Gaussian training safeguards", expanded=False):
            safe_a, safe_b, safe_c = st.columns(3)
            with safe_a:
                st.number_input(
                    "MSE warm-start epochs",
                    min_value=0,
                    max_value=1000,
                    step=1,
                    key="mse_warmup_epochs",
                    help="Fit the mean with MSE first; these epochs are never chosen as the best.",
                )
            with safe_b:
                st.number_input(
                    "beta-NLL (0 = off, 0.5 typical)",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.1,
                    key="beta_nll",
                )
            with safe_c:
                st.number_input(
                    "Gradient clipping norm (0 = off)",
                    min_value=0.0,
                    max_value=1000.0,
                    step=0.5,
                    key="gradient_clip_norm",
                )
    elif is_committee_mode:
        st.caption(
            "Point members share the architecture and data splits but start from "
            "independent weights; they are combined with the legacy ANNzPlus rules. "
            "Fewer than three members do not produce the committee variance estimate."
        )
    for key, default in LR_SCHEDULER_KEYS:
        st.session_state.setdefault(key, default)
    with st.expander("Learning-rate scheduler (optional)", expanded=False):
        st.checkbox(
            "Reduce the learning rate when the validation loss stops improving",
            key="lr_enabled",
            help="Off = constant learning rate (the default). Needs a validation split.",
        )
        lr_a, lr_b, lr_c = st.columns(3)
        scheduler_off = not st.session_state["lr_enabled"]
        with lr_a:
            st.number_input(
                "Factor",
                min_value=0.01,
                max_value=0.99,
                step=0.05,
                key="lr_factor",
                disabled=scheduler_off,
            )
        with lr_b:
            st.number_input(
                "Patience (epochs)",
                min_value=1,
                max_value=1000,
                step=1,
                key="lr_patience",
                disabled=scheduler_off,
            )
        with lr_c:
            st.number_input(
                "Minimum learning rate",
                min_value=0.0,
                max_value=1.0,
                format="%.7f",
                key="lr_min_lr",
                disabled=scheduler_off,
            )
        st.caption(
            "After the validation loss has not improved for the patience number of "
            "epochs, the learning rate is multiplied by the factor (never below the "
            "minimum). Warm-start epochs are not counted."
        )
    train_left, train_mid = st.columns(2)
    with train_left:
        epochs = st.number_input(
            "Additional epochs",
            1,
            500,
            10,
            step=1,
            key="epochs",
        )
    with train_mid:
        learning_rate = st.number_input(
            "Learning rate",
            min_value=0.000001,
            max_value=1.0,
            value=0.001,
            format="%.6f",
            key="learning_rate",
        )
    st.caption(
        "Adam updates the weights after each mini-batch. Continuing a single point "
        "network restores Adam's saved state; committees are retrained from scratch."
    )
    if st.button(
        "Start / continue training" if training_mode == SINGLE_MODE else "Train",
        type="primary",
        disabled=(st.session_state.get("model_bundle_loaded", False)),
    ):
        progress = st.progress(0)
        status = st.empty()
        progress_state = {"steps_this_run": 0}

        def update_progress(event):
            progress_state["steps_this_run"] += 1
            if "member" not in event:
                st.session_state["trained_checkpoint"] = event["checkpoint_bytes"]
            st.session_state["last_epoch"] = event["epoch"]
            member_label = (
                f"Member {event['member']}/{event['committee_size']} - "
                if "member" in event
                else ""
            )
            status.write(
                f"{member_label}Epoch {event['epoch']}: training loss {event['training_loss']:.6g}; "
                f"validation loss {event['validation_loss'] if event['validation_loss'] is not None else 'not available'} "
                f"({event['device']})"
            )
            progress.progress(
                min(
                    progress_state["steps_this_run"]
                    / (int(epochs) * (committee_size if is_committee_mode else 1)),
                    1.0,
                )
            )

        try:
            if is_committee_mode:
                result = train_committee(
                    io.BytesIO(data_source_bytes),
                    architecture,
                    preparation,
                    committee_size=committee_size,
                    epochs=int(epochs),
                    learning_rate=float(learning_rate),
                    separator=separator,
                    device=device_choice,
                    on_epoch=update_progress,
                    committee_type="modern"
                    if training_mode == MODERN_COMMITTEE_MODE
                    else "legacy",
                    input_noise_columns=input_noise_columns or None,
                    lr_scheduler=_lr_scheduler_option(),
                    **_gaussian_training_options(output_mode),
                )
            else:
                result = train_model(
                    io.BytesIO(data_source_bytes),
                    architecture,
                    preparation,
                    epochs=int(epochs),
                    learning_rate=float(learning_rate),
                    checkpoint_bytes=st.session_state.get("trained_checkpoint"),
                    separator=separator,
                    device=device_choice,
                    on_epoch=update_progress,
                    lr_scheduler=_lr_scheduler_option(),
                )
            st.session_state["trained_checkpoint"] = result["checkpoint_bytes"]
            st.session_state["checkpoint_signature"] = model_signature
            st.session_state["training_history"] = result["history"]
            st.session_state["training_config"] = {
                **st.session_state.get("training_config", {}),
                "learning_rate": float(learning_rate),
                "device": device_choice,
                "additional_epochs": int(epochs),
                "committee_size": committee_size if is_committee_mode else 1,
                "committee_enabled": is_committee_mode,
                "committee_type": "modern"
                if training_mode == MODERN_COMMITTEE_MODE
                else ("legacy" if is_committee_mode else None),
                "output_mode": architecture.output_mode,
                "input_noise_columns": input_noise_columns,
                "lr_scheduler": _lr_scheduler_option()
                if preparation.validation_fraction > 0
                else None,
                "lr_scheduler_settings": _lr_scheduler_settings(),
                "safeguards": {
                    "sigma_floor": architecture.sigma_floor,
                    **_gaussian_training_options(output_mode),
                }
                if architecture.is_probabilistic
                else None,
                "committee_members": result.get("members", pd.DataFrame()).to_dict(
                    "records"
                )
                if is_committee_mode
                else None,
            }
            st.session_state["last_epoch"] = result["completed_epoch"]
            st.session_state["evaluation_report"] = None
            progress.progress(1.0)
            st.success(
                f"Training completed through epoch "
                f"{result['completed_epoch']} on {result['device']}."
            )
            for note in result.get("training_notes", []):
                st.warning(note)
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"Training did not finish: {exc}")

    history = st.session_state.get("training_history")
    if history is not None and not history.empty:
        st.markdown("**Training history**")
        st.dataframe(history, hide_index=True, use_container_width=True)
        st.caption(
            "Each row is one epoch. Committee histories contain a separate series of records for each independently trained member; loss_type shows MSE warm-start epochs for Gaussian networks."
        )
        st.line_chart(history.set_index("epoch")[["training_loss", "validation_loss"]])

    checkpoint = st.session_state.get("trained_checkpoint")
    trained_mode = _training_mode_from_config(
        st.session_state.get("training_config", {})
    )
    is_modern_model = trained_mode == MODERN_COMMITTEE_MODE
    if checkpoint and is_modern_model:
        for key, default in UNCERTAINTY_KEYS:
            st.session_state.setdefault(key, default)
        st.markdown("**Uncertainty settings (modern committee)**")
        sigma_method = st.radio(
            "How to estimate sigma_input from the mapped error columns",
            ["jacobian", "monte_carlo"],
            format_func={
                "jacobian": "Jacobian (fast, first-order)",
                "monte_carlo": "Monte Carlo (K perturbed draws per object)",
            }.get,
            horizontal=True,
            key="sigma_input_method",
        )
        mc_draws = int(
            st.number_input(
                "Monte Carlo draws per object (K)",
                min_value=2,
                max_value=10_000,
                step=10,
                key="mc_draws",
                disabled=sigma_method != "monte_carlo",
            )
        )
        include_sigma_input = st.checkbox(
            "Include sigma_input in sigma_total",
            key="include_sigma_input_in_total",
            help="sigma_total = sqrt(sigma_input^2 + sigma_model^2 + sigma_learned^2). "
            "If the members were trained with input noise, sigma_learned already "
            "absorbs part of the input scatter, so including sigma_input can "
            "double-count it. Compare coverage with and without it.",
        )
        uncertainty_options = {
            "sigma_input_method": sigma_method,
            "mc_draws": mc_draws,
            "include_sigma_input": include_sigma_input,
        }
    if checkpoint:
        st.subheader("7. Evaluate the model")
        split = st.selectbox(
            "Evaluation data split",
            ["test", "validation", "train"],
            key="evaluation_split",
        )
        if st.session_state.get("model_bundle_loaded"):
            st.info(
                "This is a prediction-only model load. The original training catalogue is not required; upload a catalogue with the saved input columns in the prediction section. Training-split evaluation is disabled because this catalogue may differ from the training data."
            )
        if st.button(
            "Evaluate model",
            disabled=st.session_state.get("model_bundle_loaded", False),
        ):
            try:
                if is_modern_model:
                    report = evaluate_modern_committee(
                        io.BytesIO(data_source_bytes),
                        architecture,
                        preparation,
                        checkpoint,
                        split=split,
                        error_columns=error_mapping,
                        separator=separator,
                        device=device_choice,
                        **uncertainty_options,
                    )
                elif bool(
                    st.session_state.get("training_config", {}).get(
                        "committee_enabled", False
                    )
                ):
                    report = evaluate_committee(
                        io.BytesIO(data_source_bytes),
                        architecture,
                        preparation,
                        checkpoint,
                        split=split,
                        separator=separator,
                        device=device_choice,
                    )
                else:
                    report = evaluate_model(
                        io.BytesIO(data_source_bytes),
                        architecture,
                        preparation,
                        checkpoint,
                        split=split,
                        separator=separator,
                        device=device_choice,
                    )
                st.session_state["evaluation_report"] = report
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(f"Could not evaluate this model: {exc}")
        report = st.session_state.get("evaluation_report")
        if report is not None:
            st.dataframe(report, hide_index=True, use_container_width=True)
            st.caption(
                "R2 = 1 - sum of squared errors / total variance of the "
                "evaluated split. For targets named z, "
                "redshift, z_spec, zspec, specz, or spec_z, the report also includes "
                "the ANNz+ photo-z metrics: normalized sigma_RMS, sigma_68, and "
                "outlier fraction (|delta z| >= 0.15). MAE/RMSE use original target units."
            )
            if "coverage_68" in report:
                st.caption(
                    "coverage_68 is the fraction of evaluated objects whose true value "
                    "lies within prediction +/- sigma_total. Well-sized uncertainties "
                    "give about 0.68; lower means sigma_total is too small, higher "
                    "means it is too large."
                )

        st.subheader("8. Generate predictions")
        if st.session_state.get("model_bundle_loaded"):
            prediction_bytes = data_source_bytes
            prediction_name = data_source_name
            st.caption(
                "Using the uploaded catalogue as prediction input. No training data or retraining is needed."
            )
        else:
            prediction_upload = st.file_uploader(
                "Upload a catalogue containing the selected input columns",
                type=["csv", "tsv"],
                key="prediction_upload",
            )
            prediction_bytes = (
                prediction_upload.getvalue() if prediction_upload is not None else None
            )
            prediction_name = (
                prediction_upload.name if prediction_upload is not None else ""
            )
        is_committee = bool(
            st.session_state.get("training_config", {}).get("committee_enabled", False)
        )
        if prediction_bytes is not None:
            if is_modern_model:
                st.caption(
                    "Modern-committee predictions report <target>_prediction, "
                    "_sigma_input, _sigma_model, _sigma_learned, _sigma_total and "
                    "lower/upper 68% bounds (prediction -/+ sigma_total)."
                )
            elif is_committee:
                st.caption(
                    "Committee predictions report committee disagreement, propagated "
                    "input uncertainty, and their quadrature total separately."
                )
            else:
                st.caption(
                    "Single-network predictions report Jacobian-propagated input "
                    "measurement uncertainty for each target."
                )
            if not error_mapping:
                st.info(
                    "No measurement-error columns are mapped (see 'Input "
                    "measurement-error columns' above), so no input-error "
                    "uncertainty will be propagated."
                )
        if prediction_bytes is not None and st.button("Write prediction file"):
            prediction_separator = (
                "\t" if prediction_name.lower().endswith(".tsv") else ","
            )
            output_dir = Path.home() / "Documents" / "Galaxy Neural Network Analysis"
            output_file = output_dir / (
                f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.csv"
            )
            try:
                if is_modern_model:
                    result = write_modern_predictions_csv(
                        io.BytesIO(prediction_bytes),
                        output_file,
                        architecture,
                        preparation,
                        checkpoint,
                        error_columns=error_mapping,
                        separator=prediction_separator,
                        device=device_choice,
                        **uncertainty_options,
                    )
                elif is_committee:
                    result = write_committee_predictions_csv(
                        io.BytesIO(prediction_bytes),
                        output_file,
                        architecture,
                        preparation,
                        checkpoint,
                        error_columns=error_mapping,
                        separator=prediction_separator,
                        device=device_choice,
                    )
                else:
                    result = write_predictions_csv(
                        io.BytesIO(prediction_bytes),
                        output_file,
                        architecture,
                        preparation,
                        checkpoint,
                        error_columns=error_mapping,
                        separator=prediction_separator,
                        device=device_choice,
                    )
                st.success(
                    f"Saved {result['predicted_rows']:,} predictions to {result['path']}. "
                    f"Skipped {result['skipped_rows']:,} rows with invalid inputs/errors."
                )
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(f"Could not generate predictions: {exc}")

st.subheader("9. Save the trained model and project")
if (
    st.session_state.get("trained_checkpoint")
    and preparation is not None
    and architecture is not None
):
    model_training_config = {
        **st.session_state.get("training_config", {}),
        "prediction_error_columns": st.session_state.get(
            "prediction_error_columns",
            st.session_state.get("training_config", {}).get(
                "prediction_error_columns", {}
            ),
        ),
        "sigma_input_method": st.session_state.get("sigma_input_method", "jacobian"),
        "mc_draws": int(st.session_state.get("mc_draws", 100)),
        "include_sigma_input_in_total": bool(
            st.session_state.get("include_sigma_input_in_total", True)
        ),
        "chunk_rows": preparation.rows_per_batch,
        "training_batch_size": preparation.batch_size,
        "random_seed": preparation.random_seed,
        "train_fraction": preparation.train_fraction,
        "validation_fraction": preparation.validation_fraction,
        "test_fraction": preparation.test_fraction,
    }
    model_artifact = create_model_bundle(
        architecture.to_export_config_dict(),
        preparation.to_config_dict(),
        st.session_state["trained_checkpoint"],
        training_config=model_training_config,
        training_history=st.session_state.get("training_history"),
        optimisation_results=st.session_state.get("auto_tuning_results"),
        evaluation_report=st.session_state.get("evaluation_report"),
        source_data_sha256=st.session_state.get("data_source_fingerprint"),
        bundle_metadata={
            "uncertainty_method": (
                "Modern committee: sigma_model (member spread), sigma_learned "
                "(Gaussian NLL width) and sigma_input (Jacobian or Monte Carlo)"
                if model_training_config.get("committee_type") == "modern"
                else "ANNzPlus legacy committee Jacobian and scatter propagation"
                if model_training_config.get("committee_enabled")
                else "Single-network Jacobian input-error propagation"
            ),
            "input_error_assumption": (
                "Independent input errors; network Jacobian propagated in "
                "original physical units"
            ),
            "committee_variance_rule": (
                "M/(M-1) corrected member variance for M > 2; zero for M <= 2"
            ),
        },
    )
    st.download_button(
        "Download trained model (.annzmodel)",
        model_artifact,
        file_name="annzplus_trained_model.annzmodel",
        mime="application/zip",
        help="Standalone model: architecture and per-layer activations, weights/committee members, fitted scaling, split/chunk/batch settings, training and optimisation results, error-column mappings, uncertainty metadata and loss history. Does not include the training catalogue.",
    )
    st.caption(
        "Load this .annzmodel file in a future session and upload a new catalogue with the saved input columns. Architecture, weights, preprocessing, optimisation settings, committee members and measurement-error mappings are restored; no retraining or original training catalogue is required."
    )
include_data = st.checkbox(
    "Include the original data source in the project ZIP", value=True
)
if st.button("Prepare project ZIP"):
    if architecture is None:
        st.error(
            "Choose at least one input and target and valid network settings first."
        )
    else:
        project_zip = create_project_zip(
            architecture.to_export_config_dict(),
            data_preparation_config=preparation.to_config_dict()
            if preparation
            else None,
            data_source_name=data_source_name,
            data_source_bytes=data_source_bytes if include_data else None,
            data_source_sha256=data_fingerprint,
            quality_summary=quality_summary,
            sample_correlations=sample_correlations,
            checkpoint_bytes=st.session_state.get("trained_checkpoint"),
            training_history=st.session_state.get("training_history"),
            training_config={
                **st.session_state.get("training_config", {}),
                "learning_rate": float(st.session_state.get("learning_rate", 0.001)),
                "device": "auto",
                "additional_epochs": int(st.session_state.get("epochs", 10)),
                "prediction_error_columns": st.session_state.get(
                    "prediction_error_columns", {}
                ),
                **{
                    key: st.session_state.get(key, default)
                    for key, default in UNCERTAINTY_KEYS
                },
            },
            optimisation_results=st.session_state.get("auto_tuning_results"),
        )
        reusable_config_zip = create_project_zip(
            architecture.to_export_config_dict(),
            data_preparation_config=preparation.to_config_dict()
            if preparation
            else None,
            data_source_name=data_source_name,
            data_source_sha256=data_fingerprint,
            checkpoint_bytes=st.session_state.get("trained_checkpoint"),
            training_history=st.session_state.get("training_history"),
            training_config={
                **st.session_state.get("training_config", {}),
                "learning_rate": float(st.session_state.get("learning_rate", 0.001)),
                "device": "auto",
                "additional_epochs": int(st.session_state.get("epochs", 10)),
                "prediction_error_columns": st.session_state.get(
                    "prediction_error_columns", {}
                ),
                **{
                    key: st.session_state.get(key, default)
                    for key, default in UNCERTAINTY_KEYS
                },
            },
            optimisation_results=st.session_state.get("auto_tuning_results"),
        )
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.download_button(
                "Download architecture JSON",
                json.dumps(architecture.to_export_config_dict(), indent=2),
                file_name="architecture_config.json",
                mime="application/json",
            )
        with col_b:
            st.download_button(
                "Download reusable settings ZIP",
                reusable_config_zip,
                file_name="annzplus_optimised_architecture.zip",
                mime="application/zip",
                help="Contains architecture, data-scaling/split settings, optimised hyperparameters, search results, and checkpoint, but not the original catalogue.",
            )
        with col_c:
            st.download_button(
                "Download full project ZIP",
                project_zip,
                file_name="galaxy_analysis_project.zip",
                mime="application/zip",
            )
        st.info(
            "The ZIP includes the winning architecture, optimisation search settings and ranked "
            "candidate results, data-preparation settings, optional source data, analysis reports, "
            "training history, and a resumable model checkpoint when training has begun. "
            "Reopen this ZIP after restarting the app to restore these settings."
        )
