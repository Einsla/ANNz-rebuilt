"""Local Streamlit app for galaxy data preparation and neural-network analysis."""

from __future__ import annotations

import dataclasses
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
from annz_rebuilt.architecture import SUPPORTED_ACTIVATIONS, NetworkStructure  # noqa: E402
from annz_rebuilt.committee import (  # noqa: E402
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
TRAINING_MODE_LABELS = {
    SINGLE_MODE: "Single network",
    LEGACY_COMMITTEE_MODE: "Legacy ANNzPlus committee",
    MODERN_COMMITTEE_MODE: "Modern committee (deep ensemble)",
}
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


def _model_signature(architecture: dict, preparation: DataPreparation) -> str:
    return json.dumps(
        {"architecture": architecture, "preparation": preparation.to_config_dict()},
        sort_keys=True,
        separators=(",", ":"),
    )


def restore_project(zip_bytes: bytes) -> None:
    """Restore app settings, source data, reports, split settings, and checkpoint."""
    project = open_project_zip(zip_bytes)
    st.session_state.pop("auto_tuned_architecture", None)
    st.session_state.pop("auto_tuning_results", None)
    config = project.architecture
    saved_training = project.training_config or {}
    st.session_state["training_config"] = saved_training
    st.session_state["auto_tuning_results"] = project.optimisation_results
    optimisation = saved_training.get("optimisation", {})
    saved_optimizer = saved_training.get("optimizer", "adam")
    if saved_optimizer in {"lbfgs", "quasinewton", "legacy_vmmin"}:
        saved_optimizer = "vmmin"
    saved_search_optimizer = optimisation.get("optimizer", saved_optimizer)
    if saved_search_optimizer in {"lbfgs", "quasinewton", "legacy_vmmin"}:
        saved_search_optimizer = "vmmin"
    if optimisation.get("completed"):
        st.session_state["auto_tuned_architecture"] = config
    for key, value in (
        ("search_mode", optimisation.get("mode", "Automatic")),
        ("search_optimizer", saved_search_optimizer),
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
        ("optimizer_name", saved_optimizer),
        ("training_mode", _training_mode_from_config(saved_training)),
    ):
        st.session_state[key] = value
    _restore_uncertainty_settings(saved_training)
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
    help="Restores network weights, architecture, fitted scaling, optimiser settings and loss history. Upload a prediction catalogue below.",
)
if model_upload is not None:
    model_blob = model_upload.getvalue()
    model_fingerprint = hashlib.sha256(model_blob).hexdigest()
    if st.session_state.get("loaded_model_bundle_fingerprint") != model_fingerprint:
        try:
            bundle = open_model_bundle(model_blob)
            config = bundle.architecture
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
            st.session_state["training_mode"] = _training_mode_from_config(
                bundle.training_config
            )
            _restore_uncertainty_settings(bundle.training_config)
            st.session_state["auto_tuning_results"] = bundle.optimisation_results
            st.session_state["optimizer_name"] = bundle.training_config.get(
                "optimizer", "adam"
            )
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
        configured_activations or ("tanh",) * len(network_structure.hidden_layers)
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
        tuned_config["activation"],
        hidden_activations=tuned_config.get("hidden_activations"),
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
        search_optimizer = st.selectbox(
            "Optimisation method",
            ["adam", "vmmin"],
            format_func=lambda value: (
                "Adam (mini-batch gradient optimisation)"
                if value == "adam"
                else "Legacy ANNzPlus vmmin"
            ),
            key="search_optimizer",
            help="Both Adam and legacy vmmin support the listed activation functions. vmmin uses a dense inverse-Hessian approximation in CPU memory.",
        )
        st.markdown("**Activation functions to test in each hidden layer**")
        activation_choices = []
        for layer_index, _ in enumerate(network_structure.hidden_layers):
            selected_activations = st.multiselect(
                f"Hidden layer {layer_index + 1}  -  permitted activations",
                sorted(SUPPORTED_ACTIVATIONS),
                default=[],
                key=f"search_layer_{layer_index}_activations",
                help="Select one or more functions. Every combination across layers will be tested with the selected optimiser.",
            )
            activation_choices.append(selected_activations)

        search_col1, search_col2 = st.columns(2)
        with search_col1:
            if search_optimizer == "adam":
                search_learning_rates = st.multiselect(
                    "Learning rates to compare",
                    [0.0001, 0.0003, 0.001, 0.003, 0.01],
                    default=[0.0003, 0.001],
                    key="search_learning_rates",
                    format_func=lambda value: f"{value:g}",
                )
            else:
                search_learning_rates = [1.0]
                st.caption(
                    "Legacy vmmin determines its step length internally; no Adam-style learning rate is required."
                )
            search_epochs = st.number_input(
                "Maximum epochs per candidate"
                if search_optimizer == "adam"
                else "Maximum legacy vmmin iterations per candidate",
                5,
                300,
                80,
                step=5,
                key="search_epochs",
            )
        with search_col2:
            if search_optimizer == "adam":
                search_patience = st.number_input(
                    "Early-stopping patience",
                    2,
                    40,
                    10,
                    step=1,
                    key="search_patience",
                    help="Stop an Adam candidate after this many epochs without validation-loss improvement.",
                )
            else:
                search_patience = None
                st.caption(
                    "Legacy vmmin uses its original objective and convergence rules; validation patience is not applied."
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
        if search_optimizer == "vmmin":
            st.warning(
                "Legacy vmmin supports the listed activation functions, but stores a dense inverse-Hessian matrix in CPU memory. Large networks may exceed its safety limit."
            )

        valid_activation_choices = all(activation_choices)
        activation_combinations = (
            list(product(*activation_choices)) if valid_activation_choices else []
        )
        candidate_count = len(activation_combinations) * len(search_learning_rates)
        if search_optimizer == "adam":
            search_summary = (
                f"{len(activation_combinations)} activation combinations × "
                f"{len(search_learning_rates)} learning-rate settings"
            )
        else:
            search_summary = (
                f"{len(activation_combinations)} activation combinations "
                "(vmmin does not use a learning rate)"
            )
        st.caption(
            f"Planned search: {search_summary} = {candidate_count} candidates. "
            f"Architecture fixed at {list(architecture.hidden_layers)}."
        )
        if candidate_count > 24:
            st.warning(
                "Please reduce the activation selections or learning rates to 24 candidates or fewer."
            )
        if st.button(
            "Run optimisation",
            type="primary",
            disabled=(
                not valid_activation_choices
                or not search_learning_rates
                or candidate_count > 24
                or preparation.validation_fraction <= 0
                or st.session_state.get("model_bundle_loaded", False)
            ),
        ):
            candidates = [
                (activation_combo, float(rate))
                for activation_combo in activation_combinations
                for rate in search_learning_rates
            ]
            search_progress = st.progress(0.0)
            search_status = st.empty()
            candidate_rows = []
            best_result = None
            best_score = float("inf")
            try:
                for candidate_index, (activation_combo, rate) in enumerate(candidates):
                    candidate_architecture = network_structure.with_activations(
                        activation_combo
                    )
                    activation_label = " / ".join(activation_combo)
                    search_status.write(
                        f"Candidate {candidate_index + 1}/{len(candidates)}: "
                        f"layer activations [{activation_label}], "
                        + (
                            f"learning rate {rate:g}"
                            if search_optimizer == "adam"
                            else "legacy vmmin optimisation"
                        )
                    )

                    def candidate_progress(
                        event,
                        candidate_index=candidate_index,
                        step_label=(
                            "epoch" if search_optimizer == "adam" else "iteration"
                        ),
                    ):
                        if event["validation_loss"] is None:
                            message = (
                                f"Candidate {candidate_index + 1}/{len(candidates)}  -  "
                                f"{step_label} {event['epoch']}"
                            )
                        else:
                            message = (
                                f"Candidate {candidate_index + 1}/{len(candidates)}  -  "
                                f"{step_label} {event['epoch']}  -  validation loss "
                                f"{event['validation_loss']:.6g}"
                            )
                        search_status.write(message)

                    candidate_result = train_model(
                        io.BytesIO(data_source_bytes),
                        candidate_architecture,
                        preparation,
                        epochs=int(search_epochs),
                        learning_rate=rate,
                        optimizer_name=search_optimizer,
                        separator=separator,
                        device=device_choice,
                        early_stopping_patience=(
                            int(search_patience) if search_optimizer == "adam" else None
                        ),
                        on_epoch=candidate_progress,
                    )
                    score = candidate_result["best_validation_loss"]
                    candidate_row = {
                        "hidden_layers": str(list(architecture.hidden_layers)),
                        "learning_rate": rate if search_optimizer == "adam" else None,
                        "optimizer": search_optimizer,
                        "best_step": candidate_result["best_epoch"],
                        "steps_run": candidate_result["completed_epoch"],
                        "validation_loss": score,
                        "stopped_early": candidate_result["stopped_early"],
                    }
                    candidate_row.update(
                        {
                            f"layer_{index + 1}_activation": name
                            for index, name in enumerate(activation_combo)
                        }
                    )
                    candidate_rows.append(candidate_row)
                    if score is not None and score < best_score:
                        best_score = score
                        best_result = {
                            "architecture": candidate_architecture,
                            "result": candidate_result,
                            "learning_rate": rate,
                            "optimizer": search_optimizer,
                        }
                    search_progress.progress((candidate_index + 1) / len(candidates))

                if best_result is None:
                    raise ValueError(
                        "No candidate produced a validation score. Check the validation split."
                    )
                best_architecture = best_result["architecture"]
                best_training = best_result["result"]
                results_frame = pd.DataFrame(candidate_rows).sort_values(
                    "validation_loss", na_position="last"
                )
                optimisation_config = {
                    "completed": True,
                    "mode": "per_layer_activation_grid",
                    "activation_candidates_by_layer": [
                        list(choices) for choices in activation_choices
                    ],
                    "learning_rates": [float(value) for value in search_learning_rates]
                    if search_optimizer == "adam"
                    else [],
                    "network_structure": network_structure.to_config_dict(),
                    "fixed_hidden_layers": list(network_structure.hidden_layers),
                    "max_epochs": int(search_epochs),
                    "patience": int(search_patience)
                    if search_patience is not None
                    else None,
                    "optimizer": search_optimizer,
                    "selection_metric": "validation_mean_squared_error",
                    "best_validation_loss": float(best_score),
                    "best_epoch": int(best_training["best_epoch"]),
                    "best_learning_rate": float(best_result["learning_rate"])
                    if search_optimizer == "adam"
                    else None,
                    "best_hidden_layers": list(best_architecture.hidden_layers),
                    "best_hidden_activations": list(
                        best_architecture.effective_activations
                    ),
                }
                st.session_state["auto_tuned_architecture"] = (
                    best_architecture.to_config_dict()
                )
                st.session_state["configured_hidden_activations"] = list(
                    best_architecture.effective_activations
                )
                st.session_state["trained_checkpoint"] = best_training[
                    "checkpoint_bytes"
                ]
                st.session_state["checkpoint_signature"] = _model_signature(
                    best_architecture.to_config_dict(), preparation
                )
                st.session_state["training_history"] = best_training["history"]
                st.session_state["last_epoch"] = best_training["completed_epoch"]
                if search_optimizer == "adam":
                    st.session_state["learning_rate"] = best_result["learning_rate"]
                st.session_state["optimizer_name"] = search_optimizer
                st.session_state["training_config"] = {
                    "optimizer": search_optimizer,
                    "learning_rate": float(best_result["learning_rate"])
                    if search_optimizer == "adam"
                    else None,
                    "device": device_choice,
                    "additional_epochs": 10,
                    "optimisation": optimisation_config,
                }
                st.session_state["evaluation_report"] = None
                st.session_state["auto_tuning_results"] = results_frame
                architecture = best_architecture
                st.success(
                    f"Optimisation complete. Best validation loss: {best_score:.6g}; "
                    f"best layer activations: {list(best_architecture.effective_activations)}."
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

modern_committee_selected = (
    st.session_state.get("training_mode") == MODERN_COMMITTEE_MODE
)
if architecture is not None:
    # Modern-committee members predict a mean and a learned width per target.
    architecture = dataclasses.replace(
        architecture,
        output_mode="gaussian" if modern_committee_selected else "point",
    )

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
    training_mode = st.radio(
        "Training mode",
        [SINGLE_MODE, LEGACY_COMMITTEE_MODE, MODERN_COMMITTEE_MODE],
        format_func=TRAINING_MODE_LABELS.get,
        horizontal=True,
        key="training_mode",
    )
    is_committee_mode = training_mode in {LEGACY_COMMITTEE_MODE, MODERN_COMMITTEE_MODE}
    committee_size = 1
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
    if is_committee_mode:
        committee_size = int(
            st.number_input(
                "Number of independent networks",
                min_value=1,
                max_value=20,
                value=5,
                step=1,
                help="Five is a practical starting point. Fewer than three members do not produce the original ANNzPlus committee variance estimate.",
            )
        )
        st.caption(
            "All members share the selected architecture and data splits, but use independent initial weights. Their predictions are averaged."
        )
    if training_mode == MODERN_COMMITTEE_MODE:
        st.caption(
            "Each member outputs a mean and a learned width (sigma_learned) and is "
            "trained with the Gaussian negative log-likelihood using Adam. "
            "prediction = mean of member means; sigma_model = spread of member "
            "means; sigma_learned = sqrt(mean of member widths squared)."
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
        st.session_state["optimizer_name"] = "adam"
        optimizer_choice = "adam"
    else:
        optimizer_choice = None
    optimizer_choice = optimizer_choice or st.selectbox(
        "Optimisation method",
        ["adam", "vmmin"],
        index=0 if st.session_state.get("optimizer_name", "adam") == "adam" else 1,
        format_func=lambda value: (
            "Adam" if value == "adam" else "Legacy ANNzPlus vmmin"
        ),
        key="optimizer_name",
        help="Legacy ANNzPlus training method. It supports the listed activation functions but uses additional CPU memory for its dense inverse-Hessian approximation.",
    )
    train_left, train_mid = st.columns(2)
    with train_left:
        epochs = st.number_input(
            "Additional epochs"
            if optimizer_choice == "adam"
            else "Additional legacy vmmin iterations",
            1,
            500,
            10,
            step=1,
            key="epochs",
        )
    with train_mid:
        if optimizer_choice == "adam":
            learning_rate = st.number_input(
                "Learning rate",
                min_value=0.000001,
                max_value=1.0,
                value=0.001,
                format="%.6f",
                key="learning_rate",
            )
        else:
            learning_rate = 1.0
            st.caption(
                "legacy vmmin selects step lengths internally; the Adam learning-rate setting is not used."
            )
    if optimizer_choice == "vmmin":
        st.warning(
            "Legacy vmmin stores a dense inverse-Hessian approximation in CPU memory. Large networks may exceed its safety limit; use a smaller network or Adam."
        )
    st.caption(
        "Adam updates weights after each mini-batch. Legacy vmmin evaluates the full training objective and gradient by streaming chunks; its dense inverse-Hessian approximation uses O(P²) CPU memory, where P is the number of trainable parameters. "
        "When continuing with the same optimiser, its saved state is restored; switching optimisers "
        "keeps the network weights but starts fresh optimiser state."
    )
    if st.button(
        "Train committee"
        if training_mode == "Committee of networks"
        else "Start / continue training",
        type="primary",
        disabled=(st.session_state.get("model_bundle_loaded", False)),
    ):
        progress = st.progress(0)
        status = st.empty()
        progress_state = {"steps_this_run": 0}
        training_step_label = (
            "epoch" if optimizer_choice == "adam" else "legacy vmmin iteration"
        )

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
                f"{member_label}{'Epoch' if optimizer_choice == 'adam' else 'legacy vmmin iteration'} {event['epoch']}: {'training loss' if optimizer_choice == 'adam' else 'training objective'} {event['training_loss']:.6g}; "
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
                    optimizer_name=optimizer_choice,
                    separator=separator,
                    device=device_choice,
                    on_epoch=update_progress,
                    committee_type="modern"
                    if training_mode == MODERN_COMMITTEE_MODE
                    else "legacy",
                    input_noise_columns=input_noise_columns or None,
                )
            else:
                result = train_model(
                    io.BytesIO(data_source_bytes),
                    architecture,
                    preparation,
                    epochs=int(epochs),
                    learning_rate=float(learning_rate),
                    optimizer_name=optimizer_choice,
                    checkpoint_bytes=st.session_state.get("trained_checkpoint"),
                    separator=separator,
                    device=device_choice,
                    on_epoch=update_progress,
                )
            st.session_state["trained_checkpoint"] = result["checkpoint_bytes"]
            st.session_state["checkpoint_signature"] = model_signature
            st.session_state["training_history"] = result["history"]
            st.session_state["training_config"] = {
                **st.session_state.get("training_config", {}),
                "optimizer": optimizer_choice,
                "learning_rate": float(learning_rate)
                if optimizer_choice == "adam"
                else None,
                "device": device_choice,
                "additional_epochs": int(epochs),
                "committee_size": committee_size if is_committee_mode else 1,
                "committee_enabled": is_committee_mode,
                "committee_type": "modern"
                if training_mode == MODERN_COMMITTEE_MODE
                else ("legacy" if is_committee_mode else None),
                "output_mode": architecture.output_mode,
                "input_noise_columns": input_noise_columns,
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
                f"Training completed through {training_step_label} "
                f"{result['completed_epoch']} on {result['device']}."
            )
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"Training did not finish: {exc}")

    history = st.session_state.get("training_history")
    if history is not None and not history.empty:
        st.markdown("**Training history**")
        st.dataframe(history, hide_index=True, use_container_width=True)
        st.caption(
            "The horizontal axis is an epoch for Adam or an optimisation iteration for legacy vmmin. Committee histories contain a separate series of records for each independently trained member."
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
                "Q2 is the external predictive coefficient of determination: "
                "1 - PRESS / sum((observed target - training-set mean)^2). "
                "R2 uses the evaluated split's own mean. For targets named z, "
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
        "optimizer": st.session_state.get("optimizer_name")
        or st.session_state.get("training_config", {}).get("optimizer", "adam"),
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
            "q2_definition": (
                "Predictive Q2 = 1 - PRESS / sum((observed - training-set mean)^2)"
            ),
        },
    )
    st.download_button(
        "Download trained model (.annzmodel)",
        model_artifact,
        file_name="annzplus_trained_model.annzmodel",
        mime="application/zip",
        help="Standalone model: architecture and per-layer activations, weights/committee members, fitted scaling, split/chunk/batch settings, optimiser and optimisation results, error-column mappings, uncertainty metadata and loss history. Does not include the training catalogue.",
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
                "optimizer": st.session_state.get("optimizer_name", "adam"),
                "learning_rate": float(st.session_state.get("learning_rate", 0.001))
                if st.session_state.get("optimizer_name", "adam") == "adam"
                else None,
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
                "optimizer": st.session_state.get("optimizer_name", "adam"),
                "learning_rate": float(st.session_state.get("learning_rate", 0.001))
                if st.session_state.get("optimizer_name", "adam") == "adam"
                else None,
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
