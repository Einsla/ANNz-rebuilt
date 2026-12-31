# Changelog

All notable user-facing changes to ANNzPlus Python Rebuild are recorded here.
For when a bug was reported, its cause and its fix, see the
[bug fix log](docs/history/bug-fix-log.md).

## Versioning

From version 3.0.0 the project uses semantic versioning (MAJOR.MINOR.PATCH):

- **PATCH** (3.0.1, 3.0.2, ...) for bug fixes that do not change behaviour
  users rely on.
- **MINOR** (3.1.0, 3.2.0, ...) for new features that keep existing models,
  bundles and project ZIPs working.
- **MAJOR** (4.0.0, ...) for changes that break compatibility, for example a
  saved format that older versions or older files can no longer use.

The release checklist is in
[docs/development/contributing.md](docs/development/contributing.md#versioning-and-releases).

## [Unreleased]

### Added
- **Index column for predictions** (optional, Predict step). Pick a column of
  the catalogue, such as an object ID, and the prediction files start with it
  instead of `source_row`, the row number. The page, the PDF graph viewer and
  `plot_pdf.py` then name and find galaxies by it. IDs are copied as text, so
  long numbers keep every digit. Without a choice nothing changes. In the
  library this is `index_column` on the `write_..._predictions_csv` functions.

### Changed
- **The output tabs are now in the order Mixture (w, μ, σ), Gaussian (μ, σ),
  Point (ŷ)**, and name what each network predicts. Gaussian stays the default,
  and projects keep the output they have.
- **Random seed moved to Advanced settings** in Split the data, because it is
  rarely changed. It is still 42 by default, and saved projects keep their
  seed. Any other seed is shown next to the closed Advanced settings.
- **Training reads the catalogue once instead of twice in every epoch.** The
  training and validation rows are filtered and scaled once, then kept in GPU
  memory (or in RAM without a GPU, or when they do not fit) for every epoch
  and every network of the committee. A catalogue that fits in neither is read
  from the file in every epoch, as before. The rows, their order and the input
  noise are the same as before, so on the same device the trained networks are
  too, and a paused run can still be resumed. Comparing candidate networks uses
  the same faster way. The progress message says where the data is.
- **All networks of a committee train at the same time** instead of one after
  another, for every output type. They stay separate: each has its own weights,
  learning rate, early stopping and best epoch, and a network that has stopped
  no longer takes time. The results match training them in turn up to rounding,
  which grows slowly over many epochs, so the last digits of a retrained model
  can differ. A run paused by an older version still resumes, one network at a
  time.
- **The live training window has a card for every network.** The cards lie in a
  stack, and a dark tab on the left edge of the screen slides out into a list
  that brings one to the front. Each has its own colour, evenly spaced
  by wavelength from red to violet. The card in front
  shows that network's losses, learning rate, lowest validation loss and early
  stopping count, and turns green when the network has finished or stopped
  early. **All** shows one coloured validation line per network, with a table.
- **With the learning-rate scheduler, early stopping starts counting at the
  minimum learning rate** in the Train step. A network can no longer stop while
  the scheduler can still lower its rate: the count of 30 epochs starts once the
  rate is at its minimum, and the live window says "waits for the minimum
  learning rate" until then. The scheduler is on by default, so training takes
  more epochs than before. Without it nothing changes. A run paused by an older
  version goes on with the earlier rule. In the library this is
  `early_stopping_after_min_lr`, off by default.
- **New default limits.** Train runs at most 9999 epochs (was 2000) and Compare
  candidates 2000 (was 100; up to 20,000 can be set), with an early-stopping
  patience of 30 for candidates (was 10). The *Minimum improvement* is
  now 0.00000001 (was 0.0001) and decides both when the learning-rate scheduler
  lowers the rate (before: a drop of 0.01% of the best loss) and when early
  stopping counts, in Train and in Compare candidates. Almost any drop of the
  validation loss now counts, so training can take longer; set it to 0.0001 for
  shorter runs. Settings you changed yourself are kept, and a paused run goes on
  with the values it started with. Candidates are trained again instead of
  reusing results saved with other values.
- **Fewer boxes in the advanced settings.** *Minimum sigma* and the *Gaussian
  training safeguards* (MSE warm-start, beta-NLL, gradient clipping) are only
  shown in a project that uses other values than the defaults. The values and the training are unchanged.
- **Compare candidates with the learning-rate scheduler starts each candidate's
  early-stopping count at the minimum learning rate.** Results saved
  with the scheduler on are trained again instead of reused. Without the
  scheduler (the default) nothing changes.
- **Compare candidates has the same live window**, with a card for every
  candidate over the darkened page. Candidates that wait for their turn and
  reused results are marked.
- **Compare candidates trains networks at the same time too**, when they have
  the same number of layers and similar sizes. Activations, layer sizes and
  learning rates may differ. The scores match training each network alone up to
  rounding, and saved results are still reused. If you stop a comparison, only
  the networks that had already finished are kept.

### Removed
- **The training-input noise option in the Train step.** It was off by default;
  the web app now always trains without it. Models already trained with it still
  open, evaluate and predict as before (`sigma_input` stays out of
  `sigma_total`), and a paused run that uses it keeps it when resumed. The
  Python library and `POST /api/train` keep the option for scripts.

### Fixed
- **Prediction files are listed only with the model that made them.** After a
  new project, another catalogue or new training, the Predict step and the PDF
  graph viewer no longer show the files of the earlier model. No file is
  deleted: they stay in the workspace `predictions` folder and are listed again
  when you open the model or project they were made with.
  ([bug 9](docs/history/bug-fix-log.md#9-old-prediction-files-shown-with-another-model))

## [5.13.0] - 2026-12-29

### Added
- **PDF graph viewer**: a separate page that opens a saved `pdf_<time>.csv`
  file and draws the predicted PDF of any galaxy, with its Gaussians, a value
  read-out and a PNG download. It needs no trained model. Open it from
  the button at the top of the app, which is always available, or from the file
  list in the Predict step.
- **Stack several galaxies** in the PDF graph viewer: up to 40 curves in one
  graph, picked at random, from the top or by row number, on one baseline or
  one above another. Every curve has its own colour (picker or hex code), and
  the graph can be saved as PNG or SVG.
- `plot_pdf.py`, a small stand-alone Python script that draws the same graphs
  from the same file with numpy and matplotlib.
- **Early stopping count** in the training pop-up, such as "12 of 30 epochs
  without improvement". It goes back to 0 when the network improves; at 30 of
  30 that network stops. It says "off" when early stopping is off.
- **Minimum improvement** for early stopping (Train step, Advanced settings,
  default 0.0001; API: `early_stopping_min_improvement` on `/api/train`). A
  smaller drop of the validation loss no longer restarts the count, unless
  small drops add up to it. The network with the lowest loss is still the one
  kept. Training can therefore end sooner than before; 0 restarts the count at
  any drop, as before. Runs paused by an older version go on without a minimum.

### Changed
- **The random split now gives exact shares.** With *Stratify by* on None, the
  usable rows are shuffled with the seed and cut at the percentages, so
  validation and test at 15% each differ by at most one row. Before, each row
  was drawn on its own and the counts could differ by hundreds. Saved projects
  and trained models keep the split they were made with. A new split has
  different rows than before, even with the same seed. Open projects with a new
  split in this version or later: older versions would divide the rows
  differently, so test rows could be ones the model was trained on.
- **The output choice is now three tabs**, like the tabs of a browser. In
  Describe the network, Gaussian, Mixture and Point sit on top of the network
  settings; the open tab is bright and the others are darker. The settings
  start with the title and description of the open tab, which is the output
  that is trained. Gaussian stays the default.
- Changing the output asks first when there is a trained model, because the
  change clears it.

### Fixed
- **The learning rate now drops when a negative loss goes flat.** With Gaussian
  or Mixture output the validation loss can be negative; a flat or very
  slightly worse loss then counted as an improvement, so the scheduler could
  keep the rate high for too long. Positive losses behave as before. A paused
  run follows the corrected rule from the epoch it resumes at. Candidate
  comparisons made with the scheduler on and Gaussian or Mixture output are
  trained again instead of reused.
  ([bug 8](docs/history/bug-fix-log.md#8-learning-rate-stayed-high-with-a-negative-loss))

### Documentation
- The methodology explains how to read a PDF graph: one graph is one galaxy, how
  the Gaussians of all networks add up to one curve, why three Gaussians do not
  mean three peaks, and how to redraw the curve from the saved file.
- The other pages describe the PDF graph viewer, the output tabs and the check
  of an uploaded catalogue.

## [5.12.1] - 2026-12-28

### Fixed
- **Reopening a project saved without its catalogue no longer loses the
  trained model.** When you upload the same catalogue file, the app recognises
  it by its fingerprint (SHA-256) and keeps the split and the trained model.
  The Data step names the file it needs.
- A different catalogue no longer clears a split or a trained model without
  asking. The page asks first, and Cancel leaves everything as it was. In
  scripts, `POST /api/catalogue` answers 428 in that case until it is sent with
  `?replace=true`.

## [5.12.0] - 2026-12-28

### Added
- **Pause and resume training.** While training runs, the app saves its progress
  in the workspace by itself: after the first epoch, about once a minute and
  whenever a network finishes. After a shutdown, a crash or the new **Pause**
  button, the start screen's *Continue where you left off* offers **Resume
  training**. The run goes on as if it had never stopped, and networks already
  trained are kept. It resumes only on the same catalogue, split and network.
  In scripts: `on_run_state` and `resume_state` of `train_model` and
  `train_committee`.
- **Learning rate in the live training pop-up**: the value in use now and,
  once the scheduler has lowered it, the one the network started with.
- **Predict shows several peaks.** After writing predictions with a mixture
  model, the Predict step says how many objects have more than one peak and
  draws the PDFs of the first four of them. **Show catalogue row** draws the
  PDF of any other object.
- **Full PDFs saved.** With mixture output, Predict also writes
  `pdf_<time>.csv` (on by default): the weight, mean and width of every
  Gaussian of every object, which together are its whole PDF. In scripts:
  `write_modern_predictions_csv(..., pdf_path=...)` and `read_pdf_row`.

### Changed
- **Lighter loading screen.** The galaxy animation now draws at most 30
  frames a second, draws the still background once, and draws its stars in a
  few batches instead of one by one. Before, it used enough CPU to slow the
  app's own start by about 1.5 seconds on a laptop. The loading screen also
  checks for the app ten times a second (was four), and the cover over the
  app page fades in 0.35 s with no extra pause (was 0.25 s + 0.6 s); the page
  can be clicked as soon as the fade starts.
- The Predict step says which output the model has. With Gaussian output it
  explains that every object gets one peak and how to get several.
- The uncertainty settings explain what the sigmas mean with mixture output.
- **Clearer output choices.** They now read "Gaussian: one peak + learned width
  (simplest)" and "Mixture: several peaks, each with a learned width".
  Gaussian is still the default, but is no longer called the recommended one.

### Fixed
- **The launcher could leave a blank page in Chrome.** The loading screen
  was opened from the disk and switched to `http://127.0.0.1:8765/`, where
  Chrome could show an `index.html` it had saved before the update together
  with the new `app.js`; the page then stopped with only the header showing.
  The app now serves the loading screen itself (a tiny standard-library
  server, `webapp/early_page.py`, on the app's own port, handed over to the
  real app when it is ready) and opens the browser on it; the switch goes to
  a fresh address (`/?v=...`) that no saved copy can match; and if an old
  copy is still mixed in, `app.js` reloads the page once from a fresh
  address. Starting the app twice now just opens the running one.
- **No more stale page after an update.** The browser now checks whether the
  page files (style.css, app.js and the rest) changed before using its saved
  copy, so a fix shows without Ctrl+F5. An unchanged file costs only a short
  "not modified" answer.

### Documentation
- The methodology says how Predict shows and saves the full PDF, and that a
  paused run gives the same result as an uninterrupted one.
- New dated [bug fix log](docs/history/bug-fix-log.md).

## [5.11.0] - 2026-12-28

### Added
- **Live training pop-up** over a darkened page. While training runs it draws the
  training and validation loss (and the learning rate) epoch by epoch, with
  the networks already trained as faint lines, so overfitting or a stuck run
  shows early. Reloading the page brings the whole curve back. **Collapse**
  leaves the slim progress bar and brightens the page again; so does the end of
  training, with the final curve still open.
- **Time left**, in the pop-up and in the progress bar. With early stopping it
  reads "at most" until the first network has finished, and "about" once the
  length of a finished network is known.
- **Notify me when training finishes** (on by default; the browser asks for
  permission once). The browser tab's title also shows the progress.

### Changed
- **Faster start, again.** The page now appears before pandas has loaded:
  the first page answer (`GET /api/state`) reads the catalogue preview and
  the result tables with Python's own csv module (`webapp/light_csv.py`, same
  answer as before), and pandas loads in the background once the page is
  showing, followed by PyTorch (`webapp/lazy_import.py`). `import annz_rebuilt`
  no longer loads every module straight away; each public name loads its
  module on first use.
- The page's state no longer reads the whole saved model file just to see
  whether there is one, which also makes every refresh quicker with a large
  committee.
- **Settings are locked while networks are trained** (Train, Compare
  candidates and the health check). Before, the boxes of every step could
  still be edited, but the run had already taken its settings, so the page
  could show values the model was not trained with. Every step stays
  readable; Stop unlocks them.
- **Stop asks first** when a training run would be lost, and says how many
  networks are already trained. The model from before the run stays.
- **Compare candidates** trains each candidate for up to 100 epochs by default
  instead of 80. Saved results of 80-epoch comparisons are not reused for a
  100-epoch one, because the ranking must compare like with like.
- The training progress bar counts networks: one that stops early counts as
  finished, so the bar no longer lags behind.

### Fixed
- The sub-headers of the split check table line up with their numbers.

### Documentation
- The methodology's flow diagram shows both the Gaussian and the mixture
  output, and section 10 says how the app displays the density.

## [5.10.0] - 2026-12-24

### Changed
- **Faster start.** The page no longer waits for PyTorch to load: the app
  loads it in the background once the page is up, and Train > Advanced
  "Compute on" says "Checking whether this computer has a GPU..." until it
  knows. On a PC with the GPU build of PyTorch the page was usable after
  about 9 seconds; most of that was PyTorch.
- The browser opens as soon as the server answers instead of after a fixed
  1.5 second wait.

### Added
- **Mixture output (several peaks).** A third choice under Output in the
  Network step, for objects that fit more than one answer, such as a
  redshift of about 0.3 or about 2.0. Each network predicts several Gaussians
  per target (3 by default, 2 to 10), each with a weight, a mean and a width,
  trained with the mixture negative log-likelihood. Gaussian stays the
  default, and Gaussian and point models are unchanged.
  - A committee pools the Gaussians of all members into one density, every
    member counting equally. Mapped input errors widen each Gaussian.
  - `prediction` is the most probable peak, not the mean, which can fall
    between two peaks. The prediction file also has the mean, the number of
    peaks, and the position, probability and width of up to three peaks.
  - Evaluate adds the share of objects with several peaks, the NLL of the
    whole density, the same for a single Gaussian, and small plots of the
    first test objects with several peaks.
  - New module `mixture.py`; `Architecture(output_mode="mixture",
    n_components=3)` in scripts.
- beta-NLL has no mixture version, so it is hidden and not used there.
- Versions before 5.10.0 cannot open mixture models or projects, and the
  optional Streamlit page refuses them with a message.
- **Loading screen.** `Run_ANNzPlus.bat` opens an animated loading screen
  (a turning galaxy with a small neural network, a progress bar and tips)
  the moment it starts, and it switches to the app when the app answers.
  It is a file on the disk (`webapp/static/loading.html`) that asks the app
  for a tiny image, `GET /api/ready`, until it gets one.
- **Smooth hand-over to the app.** The app page shows the same loading screen
  (same galaxy, carrying on from the same point, same tip, the bar going on
  to 100%) until it has loaded the workspace and drawn every step, then fades
  it away, so the page never appears half built. The galaxy drawing, tips
  and look are shared files: `galaxy-sky.js`, `loading-tips.js`,
  `loading.css`.

### Documentation
- **Methodology for researchers** (`docs/research/methodology.md`): the
  statistical model, network, training, committee, error propagation,
  evaluation, a worked example, limits and references in one page.
- The ML guide now says the learning-rate scheduler is on by default in the
  web app; two references were corrected.

## [5.9.0] - 2026-12-11

### Added
- **Choosing columns (Data and variables).** The Inputs and Targets lists
  have a search box. The Inputs list also has **Select all** and **Clear**
  (both act on the columns the search shows), and Explorer-style
  highlighting: click a name,
  Shift+click a range, Ctrl+click to add or remove one, then press Space or
  **Tick highlighted** to tick them (or untick them when all are ticked).
  Arrow keys move the highlight (Shift extends it). The buttons have icons:
  Select all (green, tick icon) and Clear (soft red, bin icon) are joined as
  one pair for the columns shown, and the
  main button names what it will do ("Tick 3 highlighted", or "Untick" when
  they are all ticked). A button that would change nothing is greyed out.
- **Interface polish.** A small galaxy mark and version pill in the header,
  with the workspace path shortened; the step bar stays on one row on a
  wide window; every button and field has hover, pressed and keyboard-focus
  states and one height; the file chooser matches the other buttons; tables
  have aligned figures, a quiet header, row hover and a rounded frame; the
  network summary is a small code panel; messages have a coloured edge.
  Motion is short and switched off for people who ask for reduced motion.
- **Balanced Inputs and Targets lists.** Both sit in matching cards with
  the same header, search box, toolbar row (a short tip in the Targets
  card) and list height, so the two lists line up.
- **Error-column matching table.** Input | Error column | Status. Every
  input is matched automatically from the names (for z: zErr; for deVAB_u:
  deVABErr_u; for mag_g: mag_g_err, magerr_g, err_g, g_err) and shown as
  Suggested (amber lightbulb) until accepted; Confirmed (green tick) once
  picked or accepted; None (grey warning) without an error column. Each
  column opens a searchable list, best match first. Auto-match all, Accept
  all suggestions and Clear all act on every row. Short parts such as a
  band letter must match exactly; names containing err, sig or unc rank
  higher. Choices saved before are kept (as confirmed); the status is saved
  in the workspace (`error_status`).
- **Data report (Check the data).** The quality table now reads
  variable | n<sub>missing</sub> | n<sub>bad</sub> | n<sub>good</sub> | % good.
  n<sub>missing</sub> counts blank and NaN cells; n<sub>bad</sub> counts
  every unusable value (missing, non-numeric or infinite), each in exactly
  one cause, then the minimum and maximum of the good values. **Show
  details** adds each cause and the mean and spread of the good values. Placeholder values such as -9999 are ordinary numbers
  here; remove them with a row filter.
- **Show details toggles.** The "Show details" checkboxes under the data
  quality table and the evaluation table are now a small "Show details ▸"
  button whose arrow turns down (▾, "Hide details") when open.
- **Row filters in the data quality table (Check the data).** Each column
  in the table has a funnel. It opens a small min/max box that shows, as
  you type, how many rows the filter removes and how many are kept;
  **Apply** saves it and checks the kept rows again, so the table always
  describes the rows you will train on. The funnel turns blue and filled
  when a filter is active, and the active filters show as chips above the
  table (click to change, × to remove, or Remove all) with the rows kept.
  The table now always shows the minimum and maximum of the good values,
  so placeholder values such as -9999 stand out. The catalogue file is
  never changed, so widening or removing a filter brings rows back.
  Filters are saved in project ZIPs, and changing one clears a split or
  model made before. A check made with other filters (or before 5.9.0) is
  marked out of date. **Export catalogue**, at the right of the Show
  details row, downloads the kept rows as a CSV file.
- **Test % (Split the data)** is shown beside Validation %, worked out as
  100 - training - validation as you type, in red with a warning when the
  two add up to more than 100%.
- **Stratified split.** Optional **Stratify by** one column: the rows are
  sorted by it, cut into blocks sized by the percentages (70/15/15 gives
  blocks of 20 rows: 14/3/3; 33/33/34 gives blocks of 3) and dealt to the
  splits in a seeded random order inside each block, so every split covers
  the whole range of that column.
- **Split check.** One table replaces "Scaling learned from the training
  rows": for each input, target and the stratify column, the mean in each
  split, the training spread, and the largest gap between the split means in
  training standard deviations (✓ below 0.05σ, *look* 0.05 to 0.1σ, ⚠ above
  0.1σ). ★ marks the values used for scaling. The stratify column is pinned
  to the top.

### Changed
- Any split percentages are allowed (for example 33/33/34), as long as
  training and validation add up to at most 100%. Before, training had to be
  50% to 90% and validation at most 40%.
- The scaling itself is unchanged, and a random split without filters gives
  exactly the same rows and saved settings as before, so earlier projects,
  models and saved candidate results still match.

### Notes
- These tools are in the web app. The older Streamlit page keeps its
  previous Data and Split steps.

## [5.8.0] - 2026-12-10

### Changed
- The installer now lets you choose the PyTorch build. When an NVIDIA GPU is
  found it asks for the CPU-only build (the default, press Enter; about
  0.1-0.6 GB download, about 1 GB installed) or the NVIDIA GPU (CUDA 12.8)
  build (about 3-3.5 GB download, about 7.5 GB installed). Before, it always
  installed the GPU build on NVIDIA computers. Without an NVIDIA GPU it
  installs the CPU build without asking, as before.
- The installer warns when the drive has too little free space (about 2 GB
  needed for CPU, 11 GB for GPU) and asks whether to continue.
- Running the installer again with the other choice swaps the PyTorch build.
- `install.py` accepts `--cpu`, `--gpu` and `--yes` for unattended installs.
- Streamlit is no longer a required package, which saves about 190 MB
  (streamlit, pyarrow, pydeck, altair, pillow). It is an optional extra
  (`pip install -e ".[streamlit]"`), and `Run_ANNzPlus_Streamlit.bat` offers
  to install it when it is missing. Existing installations keep it.
- PyTorch is kept within a tested range (2.8 to 2.15; `pyproject.toml` and
  the installer). An installed PyTorch in that range is reused instead of
  being upgraded on every install, so running the installer again no longer
  downloads PyTorch again. `install.py --upgrade-torch` moves to the newest
  version in the range on purpose.

### Added
- `Update_ANNzPlus.bat` (and an **Update ANNzPlus Python** Start Menu entry):
  downloads the newest release from GitHub (or runs `git pull` in a git
  checkout), copies it over the folder while keeping `.venv`, then installs
  only missing or too-old packages and keeps the chosen PyTorch build.
  `install.py --keep` keeps the installed build without asking.
- Compute device setting under Train → Advanced settings → **Compute on**:
  Auto (default, GPU when available), CPU or GPU (NVIDIA). Used by every step
  that runs a network. Without a usable GPU only CPU is offered and a hint
  explains why. The choice is stored per computer in the workspace's
  `preferences.json` (kept on reset, not put in project ZIPs).

### Documentation
- README and installation guide list the size of each build and explain
  why the GPU build is so large, and describe how to update without
  deleting the folder.

## [5.7.3] - 2026-12-08

### Documentation
- Docs updated for the candidate diagram (5.7.1-5.7.2): the quick start,
  web-app guide, settings reference, legacy comparison pages and README now
  describe editing layers in the diagram (no sizes text box, no Auto
  activation), the sideways scroll, the red Remove candidate button and the
  "target: μ, σ" output box. The web-app guide shows a screenshot of the
  diagram.

## [5.7.2] - 2026-12-08

### Changed
- The candidate diagram follows the user's sketch, in the app's colours:
  rounded boxes for the inputs and outputs (grey, read only) and for each
  hidden layer (blue, labelled hidden 1, hidden 2, ... underneath); blue
  block arrows carrying each hidden layer's activation; a grey "linear"
  arrow into the outputs; and one dashed **+** box after the last hidden
  layer that adds a layer (it replaces the small + buttons on every arrow).
  × still removes a layer.
- The diagram is now the only editor: the "Hidden layers" text box beside
  each candidate is gone. The activation name is centred on its arrow, and
  **Remove candidate** is red.
- Diagram accessibility: the "linear" arrow uses dark text on light grey
  (readable contrast); neuron counts have a dashed underline so they look
  editable; input and output are labelled "read only"; the × button is
  bigger (24 px) and sits above the arrow; every diagram control has a
  screen-reader label and a visible keyboard focus ring.
- The output box reads "target: μ, σ" for Gaussian output or "target: ŷ"
  for point output ("3 targets: μ, σ each" with several), with the symbols
  in maths notation (MathML, drawn by the browser with no download). Hover
  the box for the target column names.
- Long networks stay on one line and the diagram scrolls sideways (with a
  visible scrollbar; it can also be scrolled with the arrow keys once
  focused).

## [5.7.1] - 2026-12-08

### Added
- Each candidate in Describe the network is drawn as a network diagram:
  the inputs (read only), one circle per hidden layer holding its neuron
  count (click to edit, × to remove), arrows carrying each layer's
  activation (pick it on the arrow, + inserts a layer), a linear arrow into
  the outputs, and an outputs node that follows the output choice (μ and σ
  per target for Gaussian, one value per target for point). The text box
  with the sizes (e.g. `5,10,10,5`) stays in sync with the diagram. Plain
  HTML and CSS, so it works offline.

### Changed
- The **Auto** activation option is removed from Describe the network. Every
  layer now has a real activation (tanh by default). To compare activations,
  add candidates that differ only in them; **+ Add candidate** copies the last
  row's activations. One candidate is used as it is (**Use this network**);
  several are compared (**Compare candidates**), as is one candidate with
  several learning rates under Advanced settings. The "Activations Auto
  tries" setting is gone.
- Workspaces saved by 5.4.0 to 5.7.0 with Auto layers are migrated when
  loaded (state version 4): if a search had run or a model was trained, the
  chosen activations are kept; otherwise the layer shows tanh and the network
  has to be confirmed again. `/api/network` still accepts `auto_activations`
  and `/api/optimise` still accepts several activations per layer, for
  scripts.

## [5.7.0] - 2026-12-08

### Changed
- **Describe the network** and **Optimise the activations** are now one
  step. Type each candidate's hidden layers (for example `10` or `10,10`) and
  pick an activation per layer, or **Auto**. **+ Add candidate** adds another
  layout (starting one layer deeper). With one candidate and no Auto layer,
  **Use this network** takes it as it is; otherwise **Compare candidates**
  trains every candidate (and every activation an Auto layer tries) briefly,
  ranks them by validation loss and makes the winner the network. Layer sizes
  and depths can now be compared, not only activations. The test split is
  still never used.
- The comparison no longer keeps its short-trained winner as the model: the
  winner is trained in the Train step with the full settings.
- `/api/optimise` takes `candidates`; the older `activation_choices` is still
  read, as one candidate of the current layout.

### Added
- **Saved candidate results.** Each compared network's result is written as
  one JSON file in the workspace's new `candidates` folder (for example
  `10-10_tanh-relu_lr0.001_3fa2c1d9e0.json`). A later comparison reuses a file
  instead of training again when the network, learning rate, catalogue
  fingerprint, split and scaling, inputs and targets, output, safeguards and
  comparison settings all match exactly. The results table has a **result**
  column (`saved` or `trained`). The folder is kept by **Train a new model**.
- The full project ZIP carries the saved results made from its catalogue in a
  `candidates/` folder, and opening the project adds them to the workspace
  (existing files are kept). Project format stays 8; older ZIPs still open.

## [5.6.2] - 2026-12-08

### Removed
- The **Settings ZIP (no data)** download in the Save step. A full project
  ZIP with "include the catalogue" unticked does the same job. Settings ZIPs
  saved earlier still open with "Open a saved project", and
  `/api/download/project?settings_only=true` still works for scripts.

## [5.6.1] - 2026-12-08

### Changed
- In the uncertainty settings, **Monte Carlo draws per object** is shown
  only when the Monte Carlo method is selected (it has no effect with
  Jacobian), and no longer sits under Advanced settings.
- Whether σ_input is included in σ_total is no longer a choice: the app
  decides from the model (left out when it was trained with input noise,
  included otherwise) and the panel says which. The 5.6.0 Auto / Always
  include / Always leave out control is gone, and `/api/settings` ignores
  `include_sigma_input`. Saved results still record the decision.

### Documentation
- [Differences from legacy ANNzPlus](docs/legacy/differences.md) and
  [Coming from ANNzPlus](docs/legacy/coming-from-annzplus.md) updated for
  everything up to 5.6.1: activation search with Auto, the learning-rate
  scheduler and early stopping, the Gaussian uncertainty terms, the automatic
  sigma_input rule, test-only evaluation, how each split is used and the
  health check.
- The Evaluate table first shows only Target, N, RMSE, R², ⟨σ_total⟩ and
  coverage₆₈ (plus the photo-z metrics for redshift targets). **Show
  details** adds MAE, ⟨σ_input⟩, ⟨σ_model⟩, ⟨σ_learned⟩, the σ_input method
  and whether σ_input is in σ_total. The saved results keep every column.

## [5.6.0] - 2026-12-08

### Added
- The progress message for each epoch in the Optimise, Train and health
  check steps now shows the learning rate used in that epoch, so you can see
  the scheduler lower it while a job runs.
- **sigma_input in sigma_total** (Evaluate/Predict uncertainty settings) is
  now **Auto** by default: sigma_input is left out of sigma_total when the
  model was trained with training-input noise (it would be counted twice)
  and included otherwise. The page shows the current decision. "Always
  include" and "Always leave out" replace the old checkbox. Workspaces and
  saved files that had it on (the old default) become Auto; off stays off.
- The Evaluate and health-check tables show their column headers as maths
  symbols (R², ⟨σ_input⟩, ⟨σ_total⟩, coverage₆₈, ...) and targets such as
  `logR_u` as log R_u. Hover a header to see its plain name; downloaded CSV
  files keep the plain column names.
- The Evaluate step no longer asks for a split: it always scores the
  **test** split, the only rows no earlier step used. Evaluating a split
  with no rows now gives a clear message. (The API still accepts `split`.)
- The **health check** moved under the Evaluate step's Advanced settings and
  always compares on the **validation** split, so the test split stays
  unseen until Evaluate. `/api/compare` now defaults to `validation`.

### Fixed
- After the Optimise step, the Train step showed Max epochs 10 and Members 1
  (the search's own short run) instead of the defaults, 2000 and 5. It now
  shows the defaults until you train; Train still remembers your own last
  settings.

## [5.5.0] - 2026-12-08

### Changed
- **Auto (Optimise step)** is now the default activation for every hidden
  layer in the web page's Network step, so the Optimise step is required
  unless you pick fixed activations. Projects and models that already have
  activations keep them. The API is unchanged: `/api/network` without
  `auto_activations` still means no Auto layers.
- The learning-rate scheduler (reduce on plateau: factor 0.5, patience 10,
  minimum 0.000001) is now **on by default** in the web page. Workspaces
  saved by older versions are switched on once when they are opened; untick
  it in Train > Advanced settings for a constant learning rate.
- The Train step's **starting learning rate** (0.001) moved into Advanced
  settings.
- The Optimise step searches **activations only** by default: every
  candidate uses the Train step's starting learning rate. Comparing learning
  rates is still available as **Also try different learning rates** under
  the step's Advanced settings.

### Fixed
- After a search that tried several learning rates, the Train step's
  learning rate box now shows the winner straight away (before, it kept
  showing 0.001 until the page was reloaded).

## [5.4.0] - 2026-12-08

### Changed
- The separate "choose them myself / let the Optimise step choose them"
  selection in the Network step is replaced by an **Auto (Optimise step)**
  option in each layer's activation dropdown. If any layer is Auto, the
  Optimise step is required, and it searches only the Auto layers (the
  other layers keep the activation you picked). Without Auto layers the step
  stays optional and searches every layer, as before. An Auto layer shows the
  activation the search found. The step keeps the name "Optimise".
- API: `/api/network` takes `auto_activations` (one flag per layer); the
  workspace keeps them as `auto_activations`. The `activation_choice`
  setting from 5.3.0 is removed. Changing which layers are Auto clears an
  earlier search result.

No library, Streamlit or saved-format changes.

## [5.3.0] - 2026-12-08

### Added
- The Network step of the web page asks how the activation functions are
  picked: **I'll choose them myself** (default, as before) or **Let the
  Optimise step choose them**. With the second, the activation pickers are
  hidden and the Optimise step becomes required (no Optional badge or Skip),
  so Train stays greyed out until the search has run. Saved in the workspace
  as `activation_choice` (API: `/api/settings`).

### Fixed
- Changing the number or sizes of the hidden layers now clears an earlier
  activation-search result, which was for the old layer sizes.

No library, Streamlit or saved-format changes.

## [5.2.1] - 2026-12-08

Documentation release; no code or saved-format changes.

### Changed
- Documentation reorganised by reader under `docs/`: `getting-started/`,
  `user-guide/`, `learn/`, `legacy/`, `development/` and `history/`, with
  a new home page at `docs/README.md`. Old paths moved as follows:
  `docs/ML_GUIDE.md` → `docs/learn/ml-guide.md`;
  `docs/user-guide/LOCAL_APP.md` → `docs/user-guide/web-app.md`;
  `docs/development/UNCERTAINTY.md` → `docs/user-guide/uncertainty.md`;
  `docs/development/PYTHON_CODE_READING_GUIDE.md` →
  `docs/learn/code-reading-guide.md` (rewritten for the web app);
  `docs/development/LEGACY_VS_PYTHON.md` and `ANNZPLUS_PARITY.md` merged
  into `docs/legacy/differences.md`; `installation/windows/README.md` →
  `docs/getting-started/installation.md`; `docs/checkpoints/` →
  `docs/history/checkpoints/`.
- README shortened to an overview, install steps and links.
- Corrected statements left over from older versions (upload held in memory,
  prediction folder, error-column mapping in the Predict step, single
  activation, vmmin advice, Streamlit as the main interface, MSE as the only
  objective, the weight-decay to-do).

### Deprecated
- The Streamlit interface (`app.py`, `Run_ANNzPlus_Streamlit.bat`). It still
  works in this release but is no longer updated and will be removed in a
  future release; use the web app.

### Added
- `examples/` with two small synthetic catalogues.
- New pages: quick start, settings reference, reading your results, saved
  files, troubleshooting, using the library from Python, coming from
  ANNzPlus, architecture (modules and web API) and contributing.

## [5.2.0] - 2026-12-08

### Changed
- The web page is now a step-by-step wizard. A start screen offers **Train a
  new model**, **Predict with a trained model** and **Open a saved project**
  (plus **Continue where you left off**), and each path shows only the steps
  it needs. One step is open at a time with Back/Next; finished steps fold to
  a one-line summary with a tick; later steps are greyed out until the steps
  they need are done, and a disabled Next says why. A banner says what to do
  next.
- Steps reordered: Data and variables (now including the measurement-error
  columns) → Check the data → Split → Network → Optimise → Train → Evaluate
  (with the health check) → Predict → Save. Check the data, Optimise, the
  health check and (when training) Predict are marked **Optional** and can
  be skipped.
- Expert settings (rows per batch/chunk, mini-batch size, minimum sigma,
  search epochs and patience, early-stopping patience, input noise, Gaussian
  safeguards, scheduler, Monte Carlo draws, including sigma_input) are under
  **Advanced settings**. The basic Train view shows only members, max epochs
  and learning rate.
- One uncertainty panel (Jacobian or Monte Carlo) is shared by Evaluate and
  Predict.
- Web training defaults: **5 members** and **2000 max epochs** (was 1 and 10).

### Added
- **Early-stopping patience** in the Train step (default 30 epochs, 0 = off;
  API: `early_stopping_patience` on `/api/train`). Without a validation split
  it is switched off with a training note. The finished-training message says
  whether training stopped early and which epoch(s) were kept, and the
  setting is saved in `training_config`.
- Hover help (?) for scaled units, NLL, beta-NLL, MSE, the four sigmas,
  coverage_68, members, epochs, and the training/validation/test splits.

No library, Streamlit or saved-format changes: checkpoints stay at format 2,
model bundles at 5 and project ZIPs at 8.

## [5.1.0] - 2026-12-07

### Added
- Optional learning-rate scheduler (`ReduceLROnPlateau`), **off by default**:
  `train_model(..., lr_scheduler={"factor": 0.5, "patience": 10,
  "min_lr": 1e-6})` (`{}` uses these defaults). It is stepped once per epoch
  on the validation loss that early stopping uses (Gaussian NLL or point
  MSE), not during MSE warm-start epochs.
- Without a validation split the scheduler is switched off and the result's
  new `training_notes` list says so. A warning (also in `training_notes`)
  appears when scheduler patience is not smaller than early-stopping patience.
- Training history has a `learning_rate` column (the rate used in each
  epoch); the web app draws it on a second, logarithmic axis.
- Each committee member has its own scheduler. `run_activation_search`
  keeps a constant learning rate unless `use_lr_scheduler=True`.
- Web app (step 6 settings, step 5 "also use in search", training notes),
  Streamlit (training expander), settings/project ZIPs and model bundles
  (`training_config` keys `lr_scheduler` and `lr_scheduler_settings`).

### Compatibility
- With the scheduler on, checkpoints store its state under the new optional
  key `lr_scheduler_state`. The checkpoint format stays 2, the model bundle
  format 5 and the project ZIP format 8: nothing was removed or changed in
  meaning, older checkpoints and files open unchanged (a fresh scheduler is
  started), and the reader already ignores keys it does not use.
- Continuing training restores the scheduler's memory, but the newly chosen
  learning rate, factor, patience and minimum win.
- With the scheduler off, training is unchanged apart from the extra
  history column.

## [5.0.0] - 2026-12-05

vmmin removed; available in git tag v2.0.0; Gaussian is now the default
output, point kept as baseline.

### Breaking
- The legacy ANNzPlus vmmin optimiser was removed by decision of the research
  team (`legacy_vmmin.py`, `vmmin_training.py` and every vmmin code path,
  option and validation). It remains available at git tag `v2.0.0`.
- Adam is the only optimiser. The optimiser setting was removed completely:
  `train_model()`, `train_committee()` and the activation search no longer
  take `optimizer_name`, and saved configurations no longer contain an
  `optimizer` field.
- `output_mode` now defaults to `"gaussian"` everywhere (library, web app and
  Streamlit) and is always written to saved architectures.
- Model bundles are now format 5, project ZIPs format 8 and single-network
  checkpoints format 2 (no vmmin state). Older files are rejected with a clear
  message asking you to retrain and save again.

### Added
- Gaussian-training safeguards, shown in both interfaces:
  `Architecture.sigma_floor` (minimum learned width, default 0.001 in scaled
  units, replacing the fixed 1e-6), optional MSE warm-start for the mean
  (`mse_warmup_epochs`, default 0), optional beta-NLL (`beta_nll`, default 0)
  and gradient clipping (`gradient_clip_norm`, default 5.0 for Gaussian, off
  for point).
- Health check comparing a Gaussian network with the point baseline
  (`compare_point_and_gaussian` in `baseline.py`, `POST /api/compare`, and a
  panel in step 7 of the web app): RMSE and bias of both, the Gaussian's mean
  sigma_learned against the point RMS residual, and 68% coverage, with
  warnings when the Gaussian is clearly worse or its coverage is off.
- The activation search trains candidates in the chosen output mode (ranked
  by validation NLL for Gaussian, MSE for point).

### Removed
- Predictive Q2 is no longer reported by evaluation (single networks, legacy
  and modern committees) or stored in model metadata. For large samples it is
  almost identical to R2, which is still reported.

### Changed
- Training choices are now **Output** (Gaussian default, Point (baseline)) and
  **Members**. Gaussian members always form a modern committee (one member =
  one Gaussian network); point members form a single network (1) or a legacy
  ANNzPlus committee (more than 1).
- `train_committee()` picks the committee type from the output mode when
  `committee_type` is not given.
- Checkpoint packing now refuses extra values that reuse a standard key
  (format_version, epoch, signature, model_state, optimizer_state, history)
  and names the clash, instead of silently overwriting the real value.

### Unchanged
- Normalisation, initialisation, the committee combination maths and the
  error-propagation maths. Point-network Adam training is unchanged.

## [4.0.0] - 2026-12-05

### Breaking
- `Architecture` no longer has a single `activation` field. `hidden_activations`
  is required and is the only activation setting: exactly one supported name
  per hidden layer. A plain string such as `"tanh"` is rejected; use
  `("tanh",)`.
- Model bundles are now format 4 and project ZIPs format 7. Files saved by
  earlier versions are rejected with a clear message asking you to retrain and
  save again.
- Checkpoint signatures are built from `hidden_activations`, so checkpoints
  from earlier versions cannot be continued.

### Changed
- `to_config_dict()` and `to_export_config_dict()` always write
  `hidden_activations` and never `activation`; `from_config_dict()` requires it.
- `effective_activations` is removed; use `hidden_activations`.
- `NetworkStructure.with_activations()` and `architecture_from_selections()` no
  longer take a single activation.
- Saving a bundle or project now validates the architecture (count and names).

### Unchanged
- Training, normalisation, committee and error-propagation behaviour.

## [3.1.0] - 2026-12-05

### Added
- Local web app: an HTML/CSS/JavaScript page served by a FastAPI server that
  runs only on this computer (`127.0.0.1:8765`). `Run_ANNzPlus.bat` now starts
  it and opens the browser. It covers all nine steps, including the modern
  committee and uncertainty settings.
- Uploads are streamed to disk, removing the 200 MB Streamlit upload limit.
- Training, optimisation, analysis, evaluation and prediction run as
  background jobs with a progress bar and a Stop button.
- A workspace folder (`Documents/Galaxy Neural Network Analysis/workspace`)
  keeps the catalogue, settings, trained model and reports between sessions.
- `docs/ML_GUIDE.md`: machine learning explained for Python programmers who
  are new to ML, mapped to the functions in this project.
- `annz_rebuilt.optimisation`: the activation-function search, now shared by
  both interfaces.
- End-to-end tests of the web API.

### Changed
- Adam training is split into small documented steps
  (`_start_or_resume_adam`, `_run_one_adam_epoch`, `_BestModelTracker`); its
  behaviour is unchanged and all previous tests pass unmodified.
- New dependencies: `fastapi`, `uvicorn`, `python-multipart` (and `httpx` for
  development tests).

### Compatibility
- The Streamlit interface is kept as a fallback (`Run_ANNzPlus_Streamlit.bat`).
- Model bundles and project ZIPs are unchanged and open in both interfaces.

## [3.0.0] - 2026-12-05

Version 3 adds a modern committee (deep ensemble) with separate uncertainty
components, Monte Carlo input-error propagation and Python 3.14 support.
See [docs/user-guide/uncertainty.md](docs/user-guide/uncertainty.md).

### Added
- Gaussian (probabilistic) network option: each network outputs a mean and a
  learned width (softplus), trained with the Gaussian negative
  log-likelihood using Adam. The best epoch is chosen by validation NLL.
- Modern committee training mode: N members (default 5) from different seeds
  on the same splits, with optional training-input noise drawn from the mapped
  1-sigma error columns and redrawn every epoch.
- Modern committee combination: prediction = mean of member means,
  sigma_model = standard deviation of member means, sigma_learned =
  sqrt(mean of member widths squared).
- Monte Carlo input-error propagation (K draws per object, default 100,
  vectorised and chunked) alongside the existing Jacobian method; the user
  chooses which estimates sigma_input.
- sigma_total = sqrt(sigma_input^2 + sigma_model^2 + sigma_learned^2), with an
  option to leave sigma_input out to avoid double counting.
- Modern prediction CSV columns `<target>_prediction`, `_sigma_input`,
  `_sigma_model`, `_sigma_learned`, `_sigma_total`, `_lower_68`, `_upper_68`.
- `coverage_68` in modern-committee evaluation: the fraction of objects whose
  true value lies within prediction +/- sigma_total.
- Python 3.14 support (tested with PyTorch 2.15 CPU) and a Python 3.14 job in
  the GitHub test workflow.

### Changed
- The input measurement-error column mapping now appears before training, so
  the same mapping is used for training noise, evaluation and prediction.
- The training-mode choice now offers Single network, Legacy ANNzPlus
  committee and Modern committee (deep ensemble). Modern committees use Adam.

### Compatibility
- The legacy ANNzPlus committee, single networks, Adam and vmmin are unchanged.
- Model bundle format 3 (formats 1 and 2 still load), project ZIP format 6
  (formats 1 to 5 still load) and committee checkpoint format 2 (format 1
  still loads as a legacy committee).
- Point-network configurations and checkpoint signatures are unchanged, so
  existing checkpoints continue training and predicting.
- Out of scope for this release: calibration/conformal methods, PIT/CRPS and
  binned metrics, mixture density outputs, out-of-distribution flags,
  intrinsic-scatter subtraction, a UI redesign, and any change to
  normalisation or initialisation.

## [2.0.0] - 2026-11-22

Version 2 is a major feature release integrating the committee/error-propagation
work and the subsequent training, optimisation, and checkpoint improvements.

### Added
- Committee training with independently initialised network members and
  averaged predictions.
- Committee disagreement, input-measurement-error propagation through network
  Jacobians, and combined prediction uncertainty.
- Named mapping of input variables to their 1-sigma measurement-error columns.
- Seven hidden activation functions supported by both Adam and legacy vmmin:
  Tanh, Sigmoid, Leaky ReLU, ReLU, Mish, Softplus, and SiLU.
- Legacy vmmin optimiser port with dense variable-metric updates, line search,
  reset rules, and periodic weight-decay parameter updates.
- Reusable model bundles and project ZIP workflows for saving and restoring
  architectures, preprocessing settings, training history, and checkpoints.

### Improved
- Training validation is shared consistently by Adam and vmmin.
- Best-validation weights are stored with their matching optimiser state;
  complete training history and monotonic continuation counters are preserved.
- vmmin checkpoints retain the weight-decay alpha/beta values associated with
  the selected weights.
- Optimisation keeps the user-described network topology fixed while searching
  supported activation combinations; Adam additionally searches learning rates.
- Prediction, evaluation, and catalogue processing use bounded chunks/batches.
- Windows setup and launch documentation describes automatic CUDA detection
  and CPU fallback.

### Compatibility and scientific notes
- Model bundle format version 2 is supported, with backward loading of format
  version 1. Project ZIP formats 1 through 5 are supported.
- This release does not claim bit-for-bit or end-to-end scientific parity with
  the original C++ ANNzPlus. Differences in normalization, initialisation,
  floating-point execution, and numerical end-to-end comparisons remain
  documented in [the differences page](docs/legacy/differences.md).
- vmmin uses a dense inverse-Hessian approximation with O(P^2) CPU memory;
  Adam remains the recommended optimiser for larger networks.
