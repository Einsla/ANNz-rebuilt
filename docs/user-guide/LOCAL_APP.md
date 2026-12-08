# Local app quick start

**Version 5.2.0** is the current release. The web page is now a step-by-step wizard with a start screen, and training has early stopping with better committee defaults. Version 5.1.0 added an optional learning-rate scheduler. Adam is the only optimiser, the Gaussian output is the default and the point output is kept as a baseline; files saved before 5.0.0 cannot be opened. The local web app is the default and the Streamlit interface remains available. The release changes are summarised in the [changelog](../../CHANGELOG.md).

For the latest reviewed implementation state and known parity gaps, see the [22 November 2026 code-review checkpoint](../checkpoints/2026-11-22-deep-code-review.md).

## Windows installation

1. Download and extract the complete repository.
2. Double-click `Install_ANNzPlus.bat` in the repository root.
3. The installer creates an isolated `.venv`, installs the hardware-appropriate PyTorch wheel and project dependencies, and creates Desktop and Start Menu shortcuts.
4. Launch **ANNzPlus Python** from the Desktop, or double-click `Run_ANNzPlus.bat`. A black window opens (the local server) and your browser shows the app at `http://127.0.0.1:8765/`. Keep the window open while you work.
5. To use the older Streamlit interface instead, double-click `Run_ANNzPlus_Streamlit.bat`.

Python 3.9 to 3.14 and an internet connection are required for first installation. The app automatically uses a supported CUDA GPU when available and otherwise falls back to CPU; no device selection is required. NVIDIA systems use the CUDA 12.8 PyTorch package when `nvidia-smi` detects a GPU; otherwise the CPU-only package is installed. See [the Windows installation guide](../../installation/windows/README.md).

## Manual setup

Run from the repository root:

```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe installation\windows\install.py
set PYTHONPATH=src
.venv\Scripts\python.exe -m annz_rebuilt.webapp
```

Options: `--port 8765`, `--workspace <folder>`, `--no-browser`.

For development:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m ruff check .
```

## Where your work is kept

The web app saves the uploaded catalogue, settings, trained model, reports and prediction files in `Documents/Galaxy Neural Network Analysis/workspace`. Refreshing the browser or restarting the app keeps them. Choosing **Train a new model** on the start screen while work is in the workspace asks first, then clears it (earlier prediction files are kept). Prediction CSVs are listed in the Predict step for download.

## Workflow

The page opens on a **start screen** with three choices. Each one shows only the steps it needs:

| Start screen choice | Steps |
|---|---|
| **Train a new model** | Data and variables → Check the data *(optional)* → Split the data → Describe the network → Optimise the activations *(optional)* → Train → Evaluate (+ health check, *optional*) → Predict *(optional)* → Save |
| **Predict with a trained model** | Load the trained model (`.annzmodel`) → Predict |
| **Open a saved project** | opens a project ZIP, then continues the training path at the first step that is not finished |

If the workspace already holds work, a **Continue where you left off** card appears too. **Start screen** (top right) goes back to it without clearing anything.

**How the steps work**

- One step is open at a time, with **Back** and **Next** buttons. The banner at the top says what to do in the current step.
- Finished steps fold up to a one-line summary with a ✓ (for example "galaxies.csv: g, r → logsigma; 2 error columns"). Click one to open it again.
- Later steps are greyed out, with the step they wait for ("Available after "Split the data""). **Next** stays disabled until the current step is done and says why.
- Optional steps have an **Optional** badge and a **Skip this step** button.
- Settings most people never change are under **Advanced settings** in each step, with sensible defaults.
- Hover over (or tab to) a small **?** to read what a term means: scaled units, NLL, beta-NLL, sigma_model, sigma_learned, sigma_input, sigma_total, coverage_68, validation and test rows.

**The training steps**

1. **Data and variables:** upload a CSV or TSV file with a header row, tick the inputs and targets, click **Use these variables**, then map each input's measurement-error column (optional). The same mapping is used for modern-committee training noise, evaluation and prediction.
2. **Check the data** *(optional)*: reports invalid values, summary statistics and exploratory correlations. Rows with bad values are skipped automatically later anyway.
3. **Split the data:** deterministic training, validation and test splits. Input and target scaling is fitted from training rows only. Advanced: rows read at a time, mini-batch size.
4. **Describe the network:** the output (**Gaussian**, the default, or **Point (baseline)**), hidden-layer widths and one activation per layer, then **Use this network**. Advanced: the minimum sigma.
5. **Optimise the activations** *(optional)*: each ticked combination of activations and learning rates is trained with Adam from fresh weights in the chosen output mode and ranked by validation loss (NLL for Gaussian, MSE for point). The search is capped at 24 candidates. Advanced: epochs and early-stopping patience per candidate, and the scheduler option.
6. **Train:** the basic view has only **Members**, **Max epochs**, **Learning rate** and **Train**. Advanced: early-stopping patience, training-input noise, the Gaussian safeguards and the learning-rate scheduler.
7. **Evaluate:** MAE, RMSE, R-squared, coverage_68 for Gaussian models, and ANNz+ photo-z metrics when the target is a recognised redshift column. The optional health check is a fold-out panel in this step.
8. **Predict** *(optional here)*: upload a catalogue with the model's input columns to write predictions as CSV.
9. **Save:** download the trained model (`.annzmodel`) and/or a full project ZIP. A settings ZIP and the architecture JSON are under **More downloads**.

The **uncertainty settings** (Jacobian or Monte Carlo for `sigma_input`, draws, and whether `sigma_input` is included in `sigma_total`) are one shared panel, shown in both Evaluate and Predict.

### Training defaults and early stopping

| Setting | Default | Purpose |
|---|---|---|
| Members | 5 | networks trained from different random starts; their spread is sigma_model |
| Max epochs | 2000 | upper limit only |
| Learning rate | 0.001 | Adam step size |
| Early-stopping patience (Advanced) | 30 epochs (0 = off) | stops when the validation loss has not improved for this many epochs and keeps the best epoch |

Early stopping needs a validation split; without one it is switched off and a note says so. The message after training says whether it stopped early and which epoch(s) were kept. Keep the scheduler patience smaller than the early-stopping patience.

### Output and members

| Output | Members | What is trained |
|---|---|---|
| Gaussian (default) | 1 | one Gaussian network (mean + learned width) |
| Gaussian | N | modern committee (deep ensemble) of N Gaussian networks |
| Point (baseline) | 1 | one point network; training again continues it |
| Point (baseline) | N | legacy ANNzPlus committee of N point networks |

Gaussian networks can add training-input noise from the mapped error columns. Choose Jacobian or Monte Carlo for `sigma_input`, and whether `sigma_input` is included in `sigma_total`, in the shared uncertainty settings of the Evaluate and Predict steps. See the [uncertainty guide](../development/UNCERTAINTY.md).

### Gaussian training safeguards

| Setting | Default | Purpose |
|---|---|---|
| Minimum sigma | 0.001 (scaled units) | stops the learned width collapsing to zero |
| MSE warm-start epochs | 0 (off) | fits the mean with MSE first; those epochs are never chosen as the best |
| beta-NLL | 0 (ordinary NLL) | 0.5 stops large widths from hiding a poor mean |
| Gradient clipping norm | 5.0 (0 = off) | keeps early NLL training stable |

### Learning-rate scheduler (optional)

Under **Advanced settings** in the Train step. Off by default, so the learning rate stays constant.

| Setting | Default | Purpose |
|---|---|---|
| Reduce the learning rate... | off | turns on `ReduceLROnPlateau` |
| Factor | 0.5 | the learning rate is multiplied by this at each drop |
| Patience (epochs) | 10 | epochs without a better validation loss before a drop |
| Minimum learning rate | 0.000001 | the rate never goes below this; must not exceed the starting rate |

It watches the validation loss (NLL for Gaussian, MSE for point), ignores MSE warm-start epochs and needs a validation split; without one it is switched off and a note appears above the training history. Each committee member has its own scheduler. The training history and chart show the learning rate of every epoch (dashed line, right-hand log axis). When you continue training a single point network, the scheduler carries on from where it stopped, but the learning rate you enter now is used as the new starting rate. In the Optimise step the search uses a constant learning rate unless you tick **Also use the learning-rate scheduler in the search**; a warning appears if the scheduler patience is not smaller than the search's early-stopping patience. The settings are saved in settings/project ZIPs and model bundles.

**Comparing off and on fairly:** keep the catalogue, preparation (percentages and seed), network, output mode, safeguards, members, starting learning rate and epochs the same, and only change the scheduler. Train once with it off, download the model or project, then train again with it on. Compare the best validation loss and the epoch it was reached (from the history), and in the Evaluate step the test RMSE and coverage_68. Repeat with another seed if the difference is small.

### Health check against the point baseline

In the Evaluate step, open **Health check** and click **Run health check**. It trains a point and a Gaussian network on the same split, architecture, activations and seed. Compare:

- **RMSE and bias:** the Gaussian should predict about as well as the point baseline. A warning appears if its RMSE is more than 10% worse.
- **mean sigma_learned vs the point RMS residual:** these should be similar; the learned width estimates the scatter the network cannot explain.
- **coverage_68:** about 0.68 if the widths are well sized; a warning appears outside 0.60-0.76.

If the Gaussian is clearly worse, try more epochs, an MSE warm-start, beta-NLL = 0.5 or a different learning rate.

**Important:** Use validation results for model selection. Keep the test split for final assessment after architecture and hyperparameters have been chosen. The optimiser does not inspect the test split.

## Optimiser

Adam is the only optimiser: it updates the weights after each mini-batch and
uses a learning-rate setting. The legacy ANNzPlus vmmin port was removed in
version 5.0.0 by decision; it is still available at git tag `v2.0.0`.

## Reusable architecture/settings ZIP

Choose **Download reusable settings ZIP** to save a portable configuration without copying the original catalogue. It contains:

- Winning architecture: input/target columns, hidden-layer layout, and activation.
- Data-preparation settings: split fractions, random seed, batch sizes, and training-only scaling values.
- Training settings: output mode, Gaussian safeguards, learning-rate scheduler, learning rate, automatic compute-device setting (CUDA when available, otherwise CPU), and number of epochs.
- Checkpoint consistency: best-validation weights and their matching Adam state are saved together with the full run history and a monotonic continuation counter. Continuing training therefore does not duplicate epoch numbers or discard the previous run history.
- Optimisation recipe: output mode, candidate activations per layer, learning rates, maximum epochs, early-stopping patience, and validation-based selection metric.
- Ranked optimisation results, training history, and the model checkpoint when available.
- Original catalogue filename and SHA-256 fingerprint, but not the catalogue itself.

To reuse after restarting the app:

1. Start the app again.
2. Upload the saved ZIP using **Open a saved project ZIP**.
3. If the ZIP does not contain the catalogue, upload the original catalogue file. For saved scaling, split and checkpoint to remain valid, it must be the same file (matching SHA-256 fingerprint).
4. The app restores the selected architecture, optimisation settings/results, training settings, and checkpoint.

## Full project ZIP

Choose **Download full project ZIP** to save reusable settings plus optional original catalogue data and available analysis reports. If source data is excluded, upload the matching catalogue when reopening the ZIP.

The archive contains a versioned `project.json` manifest, a README, and optional `data/`, `analysis/`, and `training/` members. Project ZIP format 8 and model bundle format 5 are supported. Files from versions before 5.0.0 are rejected with a clear message; retrain and save them again.

## Prediction output

Generated predictions are saved in:

```
<Documents>/Galaxy Neural Network Analysis/
```

The CSV contains the source row number and one predicted column for each target variable. Rows with missing, non-numeric, or infinite selected inputs are skipped. When measurement-error columns are mapped in the prediction section, single-network mode adds one target_input_error_std column per target using the network Jacobian. The legacy committee adds target_committee_std, target_input_error_std, and target_total_std. The modern committee writes target_prediction, target_sigma_input, target_sigma_model, target_sigma_learned, target_sigma_total, target_lower_68 and target_upper_68. Error columns must contain finite, non-negative 1-sigma uncertainties in the same physical units as their corresponding inputs. They are not extra neural-network features.

## Current limitations

The browser upload is still held in memory, although catalogue scans, model training, evaluation, and prediction process data in bounded batches. For extremely large source files, the input upload may use substantial memory. The implementation has not yet been compared scientifically with legacy ANNzPlus.
