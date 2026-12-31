# Saved files

What each file the app writes contains, and how to use it again.

| File | Made in | Contains the catalogue? | Use it to |
|---|---|---|---|
| `.annzmodel` model bundle | Save step | No | predict later without retraining |
| Full project ZIP | Save step | Optional | restore every step and continue training |
| Architecture JSON | Save → More downloads | No | record the network design |
| Prediction CSV | Predict step | No | your results |
| Candidate results (`candidates/*.json`) | Describe the network (Compare candidates) | No | skip retraining networks already compared |

## Model bundle (`.annzmodel`)

Contains the best-validation network weights (or all committee members), the
matching Adam state, the architecture, the training-row scaling values, the
training settings, the full loss history, any candidate-comparison results, the evaluation
report and the error-column mapping. It does not contain the catalogue.

To use it: on the start screen choose **Predict with a trained model**, load
the file, and upload a catalogue with the same input column names. The target
column is not needed.

## Project ZIP

A project ZIP holds:

| Member | Contents |
|---|---|
| `project.json` | architecture, split settings and scaling, training settings |
| `README.txt` | short description of the archive |
| `data/` | the original catalogue, if you ticked "include the catalogue" |
| `analysis/` | `data_quality_summary.csv` and `sample_correlations.csv` |
| `training/checkpoint.pt` | model weights and optimiser state |
| `training/history.csv` | loss per epoch |
| `training/optimisation_results.csv` | ranked candidate-comparison results |
| `candidates/` | the saved result of each compared network (one JSON file each) made from this catalogue; opening the project adds them to the workspace's `candidates` folder, keeping files already there |

Open it with **Open a saved project** on the start screen. If the catalogue is
not inside, upload the identical file when asked: the split and the trained
model are kept. The app checks its SHA-256 fingerprint so that saved splits,
scaling and weights are never reused with a different catalogue by mistake. If
the file is different, the app asks before it clears them.

Untick "include the catalogue" for a small archive with everything except the
data. Settings ZIPs saved by versions before 5.6.2 are the same kind of
archive and open the same way.

## Architecture JSON

The input and target columns, the hidden-layer sizes, `hidden_activations`
(one activation per hidden layer, in order), the output mode, the minimum
sigma and, for mixture output, the number of Gaussians (`n_components`).

## Prediction CSV

The first column, `source_row`, is the row number in the uploaded catalogue
(1 = first data row). If you chose an index column in the Predict step, that
column comes first instead, under its own name and with its values copied as
text. Spreadsheets may round IDs longer than 15 digits when they open the file:
import that column as text. In pandas, use
`pd.read_csv(path, dtype={"objid": str})`. Rows with missing or invalid inputs are skipped. Then,
for each target `t`:

| Model | Columns |
|---|---|
| Gaussian (one network or a modern committee) | `t_prediction`, `t_sigma_input`, `t_sigma_model`, `t_sigma_learned`, `t_sigma_total`, `t_lower_68`, `t_upper_68` |
| Mixture | the Gaussian columns, then `t_mean`, `t_n_peaks`, and `t_peak1`, `t_peak1_probability`, `t_peak1_sigma` (the same for peaks 2 and 3; blank when absent) |
| One point network | `t`; plus `t_input_error_std` if error columns are mapped |
| Legacy committee (point, 2 or more members) | `t`, `t_committee_std`, `t_input_error_std`, `t_total_std` |

All values are in the target's original units. The meaning of each sigma is
in the [uncertainty guide](uncertainty.md).

### Full PDFs (mixture output)

`pdf_<time>.csv` belongs to the `predictions_<time>.csv` of the same time. Each
row holds `source_row` (or your index column) and then, for every target `t` and every Gaussian of
the committee (members × Gaussians per target, numbered from 1),
`t_weight1`, `t_mean1`, `t_sigma1`, `t_weight2` and so on. The weights add up
to 1. The PDF at a value `y` is the sum of
`weight * exp(-0.5 * ((y - mean) / sigma)^2) / (sigma * sqrt(2 * pi))`
over the Gaussians, so it can be worked out exactly at any `y`. A worked example is in the
[methodology](../research/methodology.md#reading-and-redrawing-a-pdf).

There are two ways to turn the file back into graphs:

- **In the app:** the [PDF graph viewer](web-app.md#pdf-graph-viewer) opens
  the file and draws any galaxy.
- **In Python:** `plot_pdf.py` (download it from the viewer page, or find it in
  `src/annz_rebuilt/webapp/static/`) needs only numpy and matplotlib:

  ```
  python -m pip install numpy matplotlib
  python plot_pdf.py pdf_<time>.csv 12
  python plot_pdf.py pdf_<time>.csv 12 40 57 --gaussians --save galaxies.png
  ```

  The numbers are catalogue rows (`source_row`). In a file with an index column,
  give its values instead. `--gaussians` also draws each
  Gaussian on its own, `--target` picks one target and `--save` writes a
  picture instead of opening a window. Its functions can also be imported into
  a notebook.

## Candidate results

Each network that **Compare candidates** trains is saved as one JSON file in
the `candidates` folder of the workspace, named
`<layers>_<activations>_lr<rate>_<key>.json` (for example
`10-10_tanh-relu_lr0.001_3fa2c1d9e0.json`). It holds the network, the
learning rate, the result (validation loss, best epoch, epochs run, whether it
stopped early, the scheduler used), the app version and the time, and an
`identity` block: the catalogue's SHA-256 fingerprint, the split and scaling,
the inputs and targets, the output, the Gaussian safeguards and the
comparison settings (epochs, patience, scheduler).

A later comparison reuses a file only when its network, learning rate and
whole identity match exactly; anything else is trained again and saved as a
new file. The app version is recorded but not part of the match, so results
survive updates. The files hold no weights. Deleting them is safe: they are
only a time saver. The full project ZIP carries the files made from its
catalogue.

## Format versions

Saved files carry a format number so the app can refuse files it cannot read
correctly.

| File | Current format | Opens files from |
|---|---|---|
| Model bundle | 5 | version 5.0.0 onwards |
| Project ZIP (and older settings ZIPs) | 8 | version 5.0.0 onwards |
| Network checkpoint (inside both) | 2 | version 5.0.0 onwards |
| Candidate result | 1 | version 5.7.0 onwards |

Files saved before 5.0.0 are refused with a message asking you to retrain and
save again.
