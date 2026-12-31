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
(prediction files and saved candidate results stay on disk). To keep a model for later, download it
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

With many columns, type in a list's search box to narrow it. In the Inputs
list, **Select all** and **Clear** act on the columns shown. To tick many at once, click a name to
highlight it, Shift+click another to highlight everything between, Ctrl+click
to add or remove one, then press Space or **Tick highlighted** (if they are
all ticked already, this unticks them).

Then map each input to the column holding its 1-sigma measurement error
(optional). The **matching table** lists Input | Error column | Status. Each
input is matched automatically from the names (for example zErr for z, or
magerr_g, mag_g_err and err_g for mag_g) and marked **Suggested** (amber
lightbulb) until you accept it. **Confirmed** (green tick) means you picked
or accepted the column; **None** (grey warning) means no error column. Click
a column to open a searchable list, with the best match first and marked
"best match"; picking from it confirms the choice. **Auto-match all**
matches every input again, **Accept all suggestions** confirms them, and
**Clear all** sets every input to Not provided. Choices you made before are
kept, and an input set to Not provided is not matched again. The same mapping is used for training noise, evaluation
and prediction. Error columns must hold finite, non-negative values in the
same units as their input. They are never fed to the network as inputs.

### 2. Check the data (optional)

Click **Check data** to scan the whole file for missing, non-numeric and
infinite values and to work out correlations (from a sample of up to 20,000
rows). The data quality table lists, per column, n<sub>missing</sub> (blank
or NaN), n<sub>bad</sub> (every unusable value), n<sub>good</sub>, % good,
and the minimum and maximum of the good values. **Show details ▸** adds each
cause of bad values and the mean and spread of the good values. A NaN counts
as missing (not as infinite), so each bad value is counted once. Placeholder
values such as -9999 or 99 count as ordinary numbers, so you can see them in
the minimum or maximum and remove them with a row filter. The report only
reports: rows with bad values in the selected columns are skipped
automatically later.

**Row filters** are set from the table. Click the funnel next to a column
to open a small box with a minimum and a maximum (both kept; leave one empty
for no limit). As you type, it shows how many rows the filter removes and
how many are kept. **Apply** (or Enter) saves the filter and checks the kept
rows again, so the table always describes the rows you will train on. The
funnel turns blue and filled when its column has a filter. The active
filters are listed as chips above the table, with the number of rows kept.
Click a chip to change its filter, its **×** to remove it, or **Remove all**.
Changing a filter clears a split or model made before. The catalogue file is
never changed, so widening or removing a filter brings rows back, and the
filters are saved in the project ZIP. **Export catalogue**, at the right of
the row under the table, downloads the kept rows as a CSV file. The
correlation table comes last.

### 3. Split the data

Splits the usable rows once into training, validation and test sets (default
70 / 15 / 15, seed 42; the seed is under **Advanced settings**). The same seed always gives the same split. Each
column is then scaled using the training rows only.

The **Test %** box fills itself in (100 - training - validation) and turns
red if the two add up to more than 100%. With **Stratify by** a column, the
rows are sorted by it and dealt out in small blocks (70/15/15: 14/3/3 of
every 20), so each split covers its whole range.

The **split check** table then shows, for each input, target and the
stratify column, the mean in each split and the training spread (★, the
values used for scaling), plus the largest gap between the three means in
training standard deviations: ✓ below 0.05σ, *look* from 0.05 to 0.1σ, ⚠
above 0.1σ. A ⚠ means the splits differ noticeably in that column; try
another seed or stratify by it.

Keep some validation rows: early stopping, the learning-rate scheduler and
the candidate comparison all need them. Keep the test rows untouched until the
end; nothing in the app uses them to make a choice.

### 4. Describe the network

Choose the **output** with the three tabs on top of the network settings. The open
tab, the bright one, is the output that is trained. If you already have a trained model, the app
asks before changing the output, because the model is then cleared. The symbols
in a tab are what the network predicts: a weight w, a mean μ and a width σ per
peak, or a single value ŷ.

- **Mixture (w, μ, σ)**: each network predicts several peaks per target, each
  with a weight and a learned width, for objects that fit more than one answer (such as a
  redshift of 0.3 or 2.0).
  See [several peaks](uncertainty.md#mixture-members-several-peaks).
- **Gaussian (μ, σ)** (default, simplest): each network predicts one peak, a value
  and its own uncertainty (`sigma_learned`).
- **Point (ŷ)** (baseline): one value per target, as in legacy ANNzPlus.

Not sure between Gaussian and mixture? Train both and
[compare them](reading-results.md#mixture-models-several-peaks).

Then describe the hidden layers. Each candidate is drawn as a network, left
to right, and the diagram is where you edit it:

![Two candidate networks drawn as diagrams](images/candidate-diagram.png)

- the **inputs** node (read only) shows how many input columns you chose
  (hover for their names);
- one blue box per **hidden layer** (labelled hidden 1, hidden 2, ...) holds
  its number of neurons; click the underlined number to change it, and **×** removes
  that layer;
- the **blue arrow into each hidden layer** carries that layer's
  activation: `tanh` (the default), `sigmoid`, `relu`, `leaky_relu`, `mish`,
  `softplus` or `silu`;
- the grey arrow into the outputs is **linear** (no activation);
- the dashed **+** box after the last hidden layer adds a hidden layer
  (copying the last one);
- the **outputs** node (read only) follows the output choice: "target:
  μ, σ" for Gaussian (σ is kept positive by softplus plus the minimum sigma)
  or "target: ŷ" for point; hover it for the target column names.

A long network stays on one line; scroll the diagram sideways to see the rest.

To compare networks, click **+ Add candidate** (it copies the last candidate
one layer deeper, for example 5, 10, 5 becomes 5, 10, 10, 5, with the same
activations) and edit its diagram. To compare activations, add a candidate
with the same layers and other activations. **Remove candidate** (red)
deletes a candidate.
The button below the candidates follows what you set:

- **Use this network**: one candidate. The network is taken as it is.
- **Compare candidates**: several candidates (or one candidate with several
  learning rates, see Advanced settings). Each is trained briefly from fresh
  weights and ranked by validation loss (NLL for Gaussian and mixture, MSE for point; at
  most 24 networks). The winner's layers and activations become the network,
  and the results table shows every candidate. The test split is never used.

The comparison does not keep a trained network: the winner is trained in the
Train step with your full settings.

**Saved results.** Each compared network's result is written as one JSON file
in the `candidates` folder of the workspace, named after the network (for
example `10-10_tanh-relu_lr0.001_3fa2c1d9e0.json`). Running the comparison
again with the same catalogue, split, inputs and targets, output, safeguards
and comparison settings reuses those files instead of training again, so
adding one new candidate only trains that one. The table's **result** column
says `saved` (reused) or `trained`. Any change to those settings means a fresh
result. The folder survives **Train a new model**, and you can delete files in
it at any time; they are only a time saver.

Candidates with the same number of layers and similar sizes are trained at the
same time, which is faster and does not change their scores beyond rounding. If
you stop a comparison, only the networks that had already finished are kept.

While the candidates train, a pop-up shows one card for each of them, as in the
[Train step](#5-train). Cards of a later group say *waiting for its turn*, and a
reused result has a green card without a curve.

Under **Advanced settings**: max epochs (2000), early-stopping patience (30) and minimum
improvement (0.00000001) per candidate,
**Also try different learning rates** (off = every candidate uses the Train
step's starting learning rate), and whether the comparison uses the
learning-rate scheduler. With the scheduler, a
candidate's early-stopping count starts only at the minimum learning rate, so
the comparison takes longer.

### 5. Train

The basic view has **Members**, **Max epochs** and **Train**. Defaults: 5
members, 9999 epochs. The starting learning rate (0.001) is under Advanced
settings, because the learning-rate scheduler (on by default) lowers it when
the validation loss stops improving. After a comparison that tried several
learning rates, the box shows the winner.

| Output | Members | What is trained |
|---|---|---|
| Gaussian | 1 | one Gaussian network |
| Gaussian | 2 or more | a modern committee (deep ensemble) |
| Mixture | 1 or more | mixture networks whose Gaussians are pooled |
| Point | 1 | one point network; training again continues it |
| Point | 2 or more | a legacy ANNzPlus committee |

Early stopping (patience 30) ends each member when its validation loss has
not improved for 30 epochs and keeps the best epoch. A drop counts as an
improvement once it reaches the **minimum improvement** (0.00000001), in one epoch or
added up over several; the epoch with the lowest loss is kept even when its
last gain was smaller. With the learning-rate
scheduler (on by default) the 30 epochs are counted only once it has lowered the
rate to its minimum, so no network stops while its rate can still drop. The message after
training says whether it stopped early and which epoch was kept. The chart
shows training and validation loss per epoch, and the learning rate on a
log axis when the scheduler is on.

The members of a committee train at the same time, which is several times faster
than one after another. They do not affect each other: each has its own weights,
learning rate, early stopping and best epoch.

When training starts, **Training now** opens as a pop-up and the page behind it
goes dark. Every network has its own card, and the cards lie in a stack:

- The card in front shows that network's training and validation loss, learning
  rate (and the one it was lowered from), lowest validation loss and early
  stopping count ("12 of 30" epochs without improvement).
- The dark tab on the left edge of the screen slides out into a list of all
  cards, which scrolls when it is long. Click a card there, or the edge of a card
  further down the stack, to bring it to the front. **All** opens one chart with
  a coloured line per network and a table of their figures.
- Every network has its own colour, from red for the first to violet for the
  last. The visible spectrum (650 to 400 nm) is divided evenly by wavelength, and
  each network gets the colour of its wavelength. It is the border in the list
  and the line in **All**. With many networks the neighbouring colours are close,
  so go by the number.
- A card turns green when its network has finished or stopped early, and its
  number gets a tick.

Until you pick a card, the pop-up shows a network that is still training, and
the best one at the end. In **All**, the lines often rise and fall together,
because every network sees the rows in the same order.

The time left is for the whole group. Nobody can know when early stopping will
end a network, so it is an upper limit ("at most") while networks train
together. The training ends when the last network has stopped. With one member
there is a single card.

**Collapse** (or Escape, or a click on the dark page) brightens the page and
leaves the slim progress bar at the bottom; **Show live chart** there opens the
pop-up again. When training finishes, the page brightens by itself and the
pop-up stays with the final curve until you close it. If you had collapsed it,
it stays collapsed. You can reload the page at any time; training carries on.

The settings of every step are locked while training runs, because the run uses
the settings it started with. You can still open the steps and read them. To
change something, press **Stop**: the app asks first, because nothing from that
run is kept, not even the networks already trained. A model trained before
stays. Compare candidates and the health check lock the settings too.

#### Pause, shutdown and resume

You do not need to save anything yourself. While training runs, the app saves
its progress in the workspace: after the first epoch, about once a minute (or
after every epoch, when an epoch takes longer than that) and whenever a network
finishes. The pop-up says when it last did.

- **Pause** finishes the current epoch, saves and ends the run. You can then
  close the app or turn off the computer.
- **After a sudden shutdown** only the epochs since the last save are lost.

When you open the app again, *Continue where you left off* on the start screen
shows how far the run was. **Resume training** goes on from there, and the
result is the same as without the break when it runs on the same device. The
Train step has the same button, and **Discard** to forget the run.

A run resumes only on the same catalogue, data split and network. If you
changed one of them, the app says which; change it back, or discard the run.
It keeps the Train settings it started with, so changing those has no effect
on it. Starting a new training or a new analysis discards the unfinished run,
and the app asks first. Project ZIPs do not contain it.

With **Notify me when training finishes** ticked, the browser shows a
notification if you are in another window by then (allow it when the browser
asks). Keep the app's tab open; in a background tab the notification can come
up to a minute late. The tab's title shows the progress too.

Under **Advanced settings**: early-stopping patience, its minimum improvement,
the starting learning rate, the compute device (Auto, CPU or GPU) and the learning-rate scheduler. See the [settings reference](settings-reference.md).

### 6. Evaluate

Click **Evaluate model**. The model is always scored on the **test** split,
the rows that no earlier step used (training, scaling, early stopping, the
scheduler and the candidate comparison only use the training and validation
rows). The table
first shows N, RMSE, R², ⟨σ_total⟩ and `coverage_68`; click **Show details ▸** for
MAE and each part of the uncertainty. You get MAE,
RMSE and R2 per target, `coverage_68` for Gaussian models, and the three
ANNz+ photo-z metrics when the target is a redshift column (`z`, `redshift`,
`z_spec`, `zspec`, `specz`, `spec_z`). Mixture models also show the share of
test objects with several peaks, and small plots of the first four of them.

The optional **Health check**, under **Advanced settings**, trains one point
and one Gaussian network the same way and compares them on the validation
split (the test split is kept for Evaluate). How to read all of this is in
[reading your results](reading-results.md).

### 7. Predict (optional when training)

Upload a catalogue with the model's input columns (and the mapped error
columns, if any) and click **Write prediction file**. The target column is not
needed. Files are saved in the workspace `predictions` folder and listed for
download. Rows with missing or invalid inputs are skipped. The columns are
described in [saved files](saved-files.md#prediction-csv).

**Index column** is optional. Pick a column that names each galaxy, such as an
object ID, and it becomes the first column of the prediction files instead of
the row number. The page and the PDF graph viewer then name and find galaxies
by it. With **None**, galaxies are numbered by their row, as `source_row`. Values may be blank or
repeated; the message after the prediction says how many are.

The list shows only the files made with the current model, and so with the
catalogue it was trained on. After a new project, another catalogue or new
training it starts empty. The older files stay in the `predictions` folder, and
are listed again when you open the model or project they were made with.

With **mixture** output the page then says how many objects have more than one
peak and draws the PDFs of the first four of them. The solid line marks the
prediction (the most probable peak) and the dotted line the mean. Type a
number in **Show catalogue row** (or a value of your index column) to see the
PDF of any object. This needs the
full PDFs to be saved, which is on by default. With Gaussian output every
object has exactly one peak, so no PDFs are drawn.

#### PDF graph viewer

The viewer is a page of its own for turning a saved `pdf_<time>.csv` file back
into graphs. Open it with the **PDF graph viewer** button at the top of the
app, which is always available, or from **view the graphs** beside a file in
the Predict step. It needs no trained model and no finished steps.

1. Pick a file the app has written with the current model, or open one from your computer.
2. Type a catalogue row (or, in a file made with an index column, a value of
   that column), or go through the galaxies with **Previous** and
   **Next**.

Move the mouse over the curve to read off values. **Show each Gaussian** draws
the separate bell curves that add up to the PDF, and the table under the graph
lists their weights, means and sigmas. **Save picture (PNG)** saves the graph
for a report.

**Stack several galaxies** puts up to 40 curves in one graph. The page says how
many galaxies the file has; choose how many to draw (at random or from the
top), or type rows such as `12, 40, 57-60`. In a file with an index column,
type its values with commas between them instead. Change a curve's colour with the
colour box or by typing its hex code, such as `#ff8800`. **Layout** draws the
curves on one baseline or one above another; all of them use the same height
scale, so they can be compared. The graph can be saved as PNG or as SVG, which
stays sharp at any size.

The viewer needs a `pdf_<time>.csv` file. An ordinary catalogue holds no PDFs
until the Predict step has run on it with a mixture model.

The page also offers a
[Python script](saved-files.md#full-pdfs-mixture-output) that draws the graph
without the app.

### 8. Save

- **Download trained model (.annzmodel)**: enough to predict later without
  retraining.
- **Full project ZIP** (optionally with the catalogue): restores every step,
  including training progress.
- **More downloads**: the architecture JSON.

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
Streamlit is not part of the standard installation; the first time you start
the old interface, the launcher offers to install it (about 190 MB).
