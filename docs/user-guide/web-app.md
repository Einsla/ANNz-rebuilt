# Using the web app

This page explains every step of the app (version 5.5.0). To install it, see
[installation](../getting-started/installation.md). For a guided first run,
see the [quick start](../getting-started/quick-start.md).

## Starting and stopping

Double-click `Run_ANNzPlus.bat` (or the **ANNzPlus Python** shortcut). A black
window opens and your browser shows `http://127.0.0.1:8765/`. Keep the window
open while you work; close it to stop the app. Nothing is sent over the
internet.

## Where your work is kept

The app keeps the uploaded catalogue, your settings, the trained model,
reports and prediction files in
`Documents\Galaxy Neural Network Analysis\workspace`. Refreshing the page or
restarting the app does not lose them.

**Train a new model** on the start screen clears the workspace after asking
(earlier prediction files are kept). To keep a model for later, download it
in the Save step first.

## The start screen

| Choice | What it does |
|---|---|
| **Train a new model** | The full training path (below) |
| **Predict with a trained model** | Load a `.annzmodel` file, then go straight to Predict |
| **Open a saved project** | Load a project ZIP and continue at the first unfinished step |
| **Continue where you left off** | Shown when the workspace already holds work |

**Start screen** (top right) returns here without clearing anything.

## How the steps work

- One step is open at a time, with **Back** and **Next** buttons. The banner
  at the top says what to do now.
- Finished steps fold to a one-line summary with a ✓, for example
  "galaxies.csv: g, r → logsigma; 2 error columns". Click one to reopen it.
- Later steps stay grey until the steps they need are done. A disabled
  **Next** says why.
- Optional steps have an **Optional** badge and a **Skip this step** button.
- Settings most people never change are under **Advanced settings**. Every
  setting and its default is listed in the
  [settings reference](settings-reference.md).
- Hover over (or tab to) a **?** to see what a term means.
- Slow work (checking, training, evaluating, predicting) runs in the
  background with a progress bar and a **Stop** button. Each epoch's
  progress message shows the losses and the learning rate in use, so you can
  see the scheduler lower it.

## The training path

### 1. Data and variables

Upload a CSV or TSV file with a header row. It is copied to the workspace in
pieces, so there is no size limit. Tick the **inputs** (for example
magnitudes) and **targets** (for example `logsigma`), then click **Use these
variables**.

Then, optionally, map each input to the column holding its 1-sigma
measurement error. The same mapping is used for training noise, evaluation
and prediction. Error columns must hold finite, non-negative values in the
same units as their input. They are never fed to the network as inputs.

### 2. Check the data (optional)

Scans the whole file for missing, non-numeric and infinite values and shows
summary statistics and correlations (from a sample of up to 20,000 rows).
It only reports: rows with bad values in the selected columns are skipped
automatically later.

### 3. Split the data

Splits the usable rows once into training, validation and test sets (default
70 / 15 / 15, seed 42). The same seed always gives the same split. Each
column is then scaled using the training rows only.

Keep some validation rows: early stopping, the learning-rate scheduler and
the activation search all need them. Keep the test rows untouched until the
end; nothing in the app uses them to make a choice.

### 4. Describe the network

Choose the **output**:

- **Gaussian** (default, recommended): each network predicts a value and its
  own uncertainty (`sigma_learned`).
- **Point (baseline)**: one value per target, as in legacy ANNzPlus.

Then set the number of hidden layers and the neurons in each, and pick an
activation function for each layer. Every layer starts on **Auto (Optimise
step)** (the default); pick `tanh`, `sigmoid`, `relu`, `leaky_relu`, `mish`,
`softplus` or `silu` instead to fix that layer. Click **Use this network**.

If any layer is **Auto**, the Optimise step becomes **required** (no Optional
badge, no Skip) and Train stays greyed out until the search has run. Only the
Auto layers are searched; the other layers keep the activation you picked.
After the search, an Auto layer shows "found by Optimise: …". Changing the
layer sizes or which layers are Auto clears an earlier search result.

### 5. Optimise the activations (optional, or required if a layer is Auto)

Keeps your layer sizes fixed and tries every combination of the activations
you tick (at most 24 candidates). Every candidate uses the Train step's
starting learning rate; to compare learning rates as well, tick **Also try
different learning rates** under Advanced settings. Each is trained briefly
from fresh weights and ranked by validation loss. The winner's activations
are copied into the network.

### 6. Train

The basic view has **Members**, **Max epochs** and **Train**. Defaults: 5
members, 2000 epochs. The starting learning rate (0.001) is under Advanced
settings, because the learning-rate scheduler (on by default) lowers it when
the validation loss stops improving. After a search that tried several
learning rates, the box shows the winner.

| Output | Members | What is trained |
|---|---|---|
| Gaussian | 1 | one Gaussian network |
| Gaussian | 2 or more | a modern committee (deep ensemble) |
| Point | 1 | one point network; training again continues it |
| Point | 2 or more | a legacy ANNzPlus committee |

Early stopping (patience 30) ends each member when its validation loss has
not improved for 30 epochs and keeps the best epoch. The message after
training says whether it stopped early and which epoch was kept. The chart
shows training and validation loss per epoch, and the learning rate on a
log axis when the scheduler is on.

Under **Advanced settings**: early-stopping patience, the starting learning
rate, training-input noise from the error columns, the Gaussian safeguards
and the learning-rate scheduler. See the [settings reference](settings-reference.md).

### 7. Evaluate

Click **Evaluate model**. The model is always scored on the **test** split,
the rows that no earlier step used (training, scaling, early stopping, the
scheduler and Optimise only use the training and validation rows). The table
first shows N, RMSE, R², ⟨σ_total⟩ and `coverage_68`; tick **Show details** for
MAE and each part of the uncertainty. You get MAE,
RMSE and R2 per target, `coverage_68` for Gaussian models, and the three
ANNz+ photo-z metrics when the target is a redshift column (`z`, `redshift`,
`z_spec`, `zspec`, `specz`, `spec_z`).

The optional **Health check**, under **Advanced settings**, trains one point
and one Gaussian network the same way and compares them on the validation
split (the test split is kept for Evaluate). How to read all of this is in
[reading your results](reading-results.md).

### 8. Predict (optional when training)

Upload a catalogue with the model's input columns (and the mapped error
columns, if any) and click **Write prediction file**. The target column is not
needed. Files are saved in the workspace `predictions` folder and listed for
download. Rows with missing or invalid inputs are skipped. The columns are
described in [saved files](saved-files.md#prediction-csv).

### 9. Save

- **Download trained model (.annzmodel)**: enough to predict later without
  retraining.
- **Full project ZIP** (optionally with the catalogue): restores every step,
  including training progress.
- **More downloads**: a settings ZIP without data, and the architecture JSON.

See [saved files](saved-files.md) for what each contains.

## Uncertainty settings

One panel, shown in both Evaluate and Predict, controls how `sigma_input` is
estimated (**Jacobian**, fast, or **Monte Carlo**), the number of Monte Carlo
draws, and whether `sigma_input` is included in `sigma_total`. See the
[uncertainty guide](uncertainty.md).

## The Streamlit interface (deprecated)

`Run_ANNzPlus_Streamlit.bat` starts the older Streamlit interface. It is
**deprecated**: it is no longer updated and will be removed in a future
release. It has a 200 MB upload limit and none of the wizard's guidance. If the
web app does not start, see [troubleshooting](troubleshooting.md) instead.
