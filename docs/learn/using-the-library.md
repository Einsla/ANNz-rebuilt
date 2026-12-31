# Using the library from Python

Everything the web app does is available as ordinary Python functions in the
`annz_rebuilt` package, so you can work in a script or a Jupyter notebook.
This page trains a modern committee on the sample catalogue, evaluates it and
writes predictions.

## Setup

Use the Python in the app's environment and make the package importable:

```powershell
.venv\Scripts\python.exe -m pip install -e .
```

(or set `PYTHONPATH=src`). Run the script below from the repository folder.

## A complete example

```python
from annz_rebuilt import architecture_from_selections, fit_data_preparation
from annz_rebuilt.committee import (
    evaluate_modern_committee,
    train_committee,
    write_modern_predictions_csv,
)

catalogue = "examples/sample_catalogue.csv"
inputs = ["g", "r", "i"]
targets = ["logsigma"]
errors = {"g": "g_err", "r": "r_err", "i": "i_err"}  # input -> 1-sigma error column

# 1. Split the rows (70/15/15) and fit scaling on the training rows.
preparation = fit_data_preparation(catalogue, inputs, targets, random_seed=42)
print(preparation.rows_by_split)

# 2. Describe the network: one hidden layer of 10 tanh neurons, Gaussian output.
architecture = architecture_from_selections(
    inputs, targets, hidden_layers=[10], hidden_activations=["tanh"]
)

# 3. Train 5 members with early stopping, like the web app's defaults.
result = train_committee(
    catalogue,
    architecture,
    preparation,
    committee_size=5,
    epochs=9999,
    learning_rate=0.001,
    early_stopping_patience=30,
    early_stopping_min_improvement=1e-8,
    early_stopping_after_min_lr=True,
    lr_scheduler={"min_improvement": 1e-8},
)
checkpoint = result["checkpoint_bytes"]
print(result["members"])  # best epoch and loss of each member

# 4. Evaluate on the test split.
report = evaluate_modern_committee(
    catalogue, architecture, preparation, checkpoint,
    split="test", error_columns=errors,
)
print(report.T)  # MAE, RMSE, R2, coverage_68, ...

# 5. Predict for new galaxies.
summary = write_modern_predictions_csv(
    "examples/sample_new_galaxies.csv",
    "predictions.csv",
    architecture,
    preparation,
    checkpoint,
    error_columns=errors,
)
print(summary)  # path, predicted_rows, skipped_rows
```

## Other entry points

| Task | Function | Module |
|---|---|---|
| check a catalogue | `analyze_catalogue_csv` | `data_analysis` |
| train one network | `train_model` | `neural_network` |
| evaluate one network | `evaluate_model` | `neural_network` |
| predict with one network | `write_predictions_csv` | `neural_network` |
| legacy committee (point members) | `train_committee` with a point architecture, then `evaluate_committee`, `write_committee_predictions_csv` | `committee` |
| predict in memory instead of to a file | `predict_modern_committee` | `committee` |
| write full PDFs too (mixture output) | `write_modern_predictions_csv(..., pdf_path=...)` | `committee` |
| curves and peaks of one object in a PDF file | `read_pdf_row` | `committee` |
| compare candidate networks (with saved results) | `run_candidate_search` | `optimisation` |
| activation search for one layout | `run_activation_search` | `optimisation` |
| Gaussian-vs-point health check | `compare_point_and_gaussian` | `baseline` |
| save / load a model file | `create_model_bundle`, `open_model_bundle` | `model_bundle` |
| save / load a project ZIP | `create_project_zip`, `open_project_zip` | `project` |

Each function has a docstring: `help(train_model)` prints it.

## Points to remember

- Library defaults are more cautious than the web app's: `train_model` runs
  10 epochs and early stopping is off unless you pass
  `early_stopping_patience`. See the
  [settings reference](../user-guide/settings-reference.md#library-defaults-that-differ-from-the-web-app).
- Pass a point architecture (`output_mode="point"`) to get the legacy
  committee; the committee type follows the output mode.
- Pass `output_mode="mixture"` (and `n_components`, default 3) to predict
  several peaks.
- To continue training, pass the previous `checkpoint_bytes` back into
  `train_model(..., checkpoint_bytes=...)` with the same architecture and
  preparation.
- Results are pandas DataFrames, so `report.to_csv("report.csv")` saves them.
