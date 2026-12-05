# ANNzPlus Python Rebuild

**Version 4.0.0** - each hidden layer has its own activation (`hidden_activations`); the old single `activation` setting is gone, and files saved before 4.0.0 can no longer be opened. Version 3.1.0 added the local web app and the machine-learning guide; 3.0.0 added modern committee uncertainties and Python 3.14 support. See [CHANGELOG.md](CHANGELOG.md) for the full change history.

## Project overview

This project investigates and rebuilds the legacy [ANNzPlus](https://github.com/imdadmpt/ANNzPlus) photometric-redshift workflow in Python. It provides a local web app (an HTML page served by a Python server on your own computer) for catalogue analysis, neural-network architecture design, training, evaluation, prediction, and reusable project archives.

This is a research rebuild, not a claim of bit-for-bit or scientific equivalence with the original C++ implementation. See the [legacy-versus-Python comparison](docs/development/LEGACY_VS_PYTHON.md) and [parity assessment](docs/development/ANNZPLUS_PARITY.md) for confirmed differences and remaining work. The committee/error-propagation milestone and the 22 November 2026 deep code review are now integrated into `main`. See the [19 November milestone checkpoint](docs/checkpoints/2026-11-19-committee-and-input-error-propagation.md), [22 November code-review checkpoint](docs/checkpoints/2026-11-22-deep-code-review.md), and [CHANGELOG.md](CHANGELOG.md).

## Install on Windows

Requirements: Windows 10/11 (64-bit), Python 3.9 to 3.14, and internet access for initial setup. An NVIDIA GPU is optional.

1. Download the repository using GitHub **Code → Download ZIP**, or clone it.
2. Extract the complete folder.
3. Double-click `Install_ANNzPlus.bat` in the repository root.
4. Wait for the isolated `.venv`, PyTorch, and application dependencies to install.
5. Launch **ANNzPlus Python** from the Desktop/Start Menu shortcut, or double-click `Run_ANNzPlus.bat`.

The installer detects an NVIDIA GPU using `nvidia-smi`. It installs a CUDA 12.8 PyTorch wheel when detected and a CPU-only wheel otherwise. Large, hardware-specific PyTorch wheels are downloaded during installation rather than committed to GitHub.

See [installation/README.md](installation/README.md) and the [detailed Windows guide](installation/windows/README.md) for manual setup and troubleshooting.

## Manual installation

From the repository root:

```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe installation\windows\install.py
.venv\Scripts\python.exe -m annz_rebuilt.webapp
```

The command above needs `src` on the Python path when the package is not installed (`set PYTHONPATH=src`); `Run_ANNzPlus.bat` does this for you. The older Streamlit interface is still available with `Run_ANNzPlus_Streamlit.bat` or `.venv\Scripts\python.exe -m streamlit run app.py`.

For development:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m ruff check .
```

## The local web app

`Run_ANNzPlus.bat` starts a small Python web server that listens only on this computer (`127.0.0.1:8765`) and opens the page in your browser. Nothing is sent over the internet. Keep the black window open while you work; close it to stop the app.

- Catalogues are copied to disk in pieces, so there is no 200 MB upload limit.
- Training, analysis, evaluation and prediction run in the background with a progress bar and a Stop button.
- Your work is kept in `Documents/Galaxy Neural Network Analysis/workspace`, so refreshing the page or restarting the app does not lose a trained model. **Start a new analysis** clears it.
- New to machine learning? Read [docs/ML_GUIDE.md](docs/ML_GUIDE.md).

## Application workflow

1. Upload a CSV or TSV galaxy catalogue with a header row.
2. Select input variables and target variable(s).
3. Scan the catalogue in chunks for missing, non-numeric, infinite, and finite values; review summary statistics and exploratory correlations.
4. Prepare deterministic training, validation, and test splits. Invalid selected rows are excluded, and scaling is fitted on training rows only.
5. Describe the network by choosing hidden-layer widths and an activation function for each hidden layer.
6. Optimise candidate architectures using validation loss. Automatic and manual candidate layouts are supported.
7. Train or continue with Adam mini-batches or legacy vmmin. Validation loss ranks candidate networks; patience-based early stopping applies to Adam, while vmmin follows its own legacy convergence rules.
8. Evaluate using MAE, RMSE, predictive Q-squared, R-squared, and ANNz+ photo-z metrics for recognised redshift targets.
9. Generate predictions for another catalogue and export them as CSV. Map each input variable to its 1-sigma error column to export Jacobian-propagated input uncertainty. The legacy committee additionally reports committee disagreement and the combined uncertainty. The modern committee reports `sigma_input` (Jacobian or Monte Carlo), `sigma_model`, `sigma_learned`, `sigma_total` and 68% bounds, and its evaluation reports `coverage_68`. See [docs/development/UNCERTAINTY.md](docs/development/UNCERTAINTY.md).
10. Save a reusable settings ZIP or a full project ZIP with optional source data.

The test split is held out from architecture and hyperparameter selection. It should be used for final assessment after model choices have been fixed.

## Optimisers

- **Adam:** mini-batch gradient optimisation with an explicit learning-rate setting. Each epoch passes through the full training split.
- **Legacy vmmin:** Python port of the original ANNzPlus variable-metric optimiser (verified against the activation-specific C++ implementations), including its dense inverse-Hessian update, line search, reset rules and periodic weight-decay update. It uses the full training-set objective and gradient but streams the catalogue in chunks between evaluations. It supports all seven implemented hidden activations (Tanh, Sigmoid, Leaky ReLU, ReLU, Mish, Softplus and SiLU) and has O(P**2) CPU-memory cost, where P is the number of trainable parameters. Use smaller networks; Adam is recommended for larger catalogues or architectures.

The vmmin port is not yet end-to-end scientific parity: data normalisation, random initialisation and floating-point execution still differ from C++. See the parity assessment in docs/development/ANNZPLUS_PARITY.md.

## Repository map

- `src/annz_rebuilt/webapp/`: the local web app: `server.py` (FastAPI URLs), `jobs.py` (background tasks), `workspace.py` (saved state), `static/` (HTML, CSS and JavaScript).
- `app.py`: the older Streamlit interface, kept as a fallback.
- `docs/ML_GUIDE.md`: machine learning explained for Python programmers new to ML.
- `src/annz_rebuilt/`: reusable application and scientific-computing modules.
- `tests/`: automated regression and workflow tests.
- `docs/user-guide/`: local usage and project workflow documentation.
- `docs/development/`: implementation notes, the [uncertainty guide](docs/development/UNCERTAINTY.md), [legacy-versus-Python comparison](docs/development/LEGACY_VS_PYTHON.md), C++ parity assessment, and the [Python code reading guide](docs/development/PYTHON_CODE_READING_GUIDE.md) explaining library calls used throughout the app.
- `docs/checkpoints/`: dated implementation checkpoints and resume notes.
- `docs/research/`: research notes and meeting outcomes.
- `installation/`: platform installation resources and guides.
- `pyproject.toml`: package metadata and dependency declarations.
- `Install_ANNzPlus.bat`, `Run_ANNzPlus.bat`, `Run_ANNzPlus_Streamlit.bat`: Windows setup and launch entry points.

## Project ZIP

A standalone `.annzmodel` artifact can be downloaded after training. It contains the best-validation network weights, matching optimiser state when available, architecture, fitted input/target scaling, training configuration, complete epoch/iteration loss history, and optimisation results. Its continuation counter remains monotonic even when the selected weights came from an earlier best-validation epoch. It intentionally excludes the original catalogue. In a later session, load the `.annzmodel` file and upload a new catalogue with the saved input columns; the app runs prediction using the saved weights without retraining. The input catalogue is required for prediction, but it does not need the training targets.

Model bundles use format 4 and project ZIPs use format 7. Files saved before version 4.0.0 (older formats, which could store a single `activation`) are rejected with a message asking you to retrain and save again.

A full project ZIP can contain:

- `project.json`: architecture, split settings, training configuration, and scaling values.
- `data/`: original uploaded data, if included.
- `analysis/`: data-quality and exploratory reports.
- `training/checkpoint.pt`: model weights and optimiser state.
- `training/history.csv`: training and validation loss history.
- `training/optimisation_results.csv`: ranked candidate results.

Open a project ZIP in the app to restore its settings and continue training. If source data was not included, upload the identical file; the app uses its SHA-256 fingerprint to protect saved scaling, split assignments, and checkpoints from accidental reuse with a different catalogue.

## Quality checks

Run automated tests with `python -m pytest` and static checks with `python -m ruff check .`.

## Research references

- Legacy software: [imdadmpt/ANNzPlus](https://github.com/imdadmpt/ANNzPlus)
- Collister & Lahav (2004), [The Astronomical Journal](https://iopscience.iop.org/article/10.1086/383254)
- Mahmud Pathi et al. (2025), [JCAP](https://iopscience.iop.org/article/10.1088/1475-7516/2025/01/097/meta)
