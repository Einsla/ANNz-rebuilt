# Changelog

All notable user-facing changes to ANNzPlus Python Rebuild are recorded here.

## Versioning

From version 3.0.0 the project uses semantic versioning (MAJOR.MINOR.PATCH):

- **PATCH** (3.0.1, 3.0.2, ...) for bug fixes that do not change behaviour
  users rely on.
- **MINOR** (3.1.0, 3.2.0, ...) for new features that keep existing models,
  bundles and project ZIPs working.
- **MAJOR** (4.0.0, ...) for changes that break compatibility, for example a
  saved format that older versions or older files can no longer use.

Each release updates `version` in `pyproject.toml`, `__version__` in
`src/annz_rebuilt/__init__.py`, the version line in `README.md` and the user
guide, and adds an entry below.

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
See [docs/development/UNCERTAINTY.md](docs/development/UNCERTAINTY.md).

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
  documented in [the parity assessment](docs/development/ANNZPLUS_PARITY.md).
- vmmin uses a dense inverse-Hessian approximation with O(P^2) CPU memory;
  Adam remains the recommended optimiser for larger networks.
