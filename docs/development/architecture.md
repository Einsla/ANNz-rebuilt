# Architecture

How the package and the local web app are put together. For a gentler,
reading-order introduction see the [code reading guide](../learn/code-reading-guide.md).

## Layers

| Layer | Files | Responsibility |
|---|---|---|
| Page | `webapp/static/index.html`, `app.js`, `style.css` | collect choices, draw results; no calculations |
| PDF graph viewer | `webapp/static/pdf-viewer.html`, `pdf-viewer.js`, `pdf-stack.js` | separate page that reads a `pdf_<time>.csv` file in the browser and draws it; needs no model |
| Plotting script | `webapp/static/plot_pdf.py` | draws the same graphs without the app; needs only numpy and matplotlib |
| Server | `webapp/server.py` | one FastAPI route per action; validates input, calls the library |
| Jobs | `webapp/jobs.py` | runs one slow task at a time on a background thread, with progress and Stop |
| Live training | `webapp/live.py` | the loss curves so far, the status of every network, the finished share and the time left, for Train and Compare candidates |
| Autosave | `webapp/autosave.py` | the unfinished training run in one file, `training_run.zip`, replaced as a whole so a power cut never leaves half a file |
| Workspace | `webapp/workspace.py` | keeps state and files on disk so a refresh or restart loses nothing |
| Library | `src/annz_rebuilt/*.py` | all data handling and machine learning; usable without the web app |
| Deprecated UI | `app.py` | older Streamlit front end on the same library; to be removed |

## Library modules

| Module | Main functions | Notes |
|---|---|---|
| `data_analysis.py` | `analyze_catalogue_csv` | chunked quality scan and correlation sample |
| `data_preparation.py` | `DataPreparation`, `fit_data_preparation`, `iter_prepared_batches` | deterministic split from a seed; training-only scaling; mini-batches |
| `architecture.py` | `NetworkStructure`, `Architecture`, `architecture_from_selections` | frozen dataclasses; `hidden_activations` has one entry per layer |
| `training_data.py` | `load_training_data` | the training and validation rows, kept in GPU memory or RAM between epochs, or re-read from the file when they do not fit |
| `neural_network.py` | `build_network`, `train_model`, `evaluate_model`, `predict_single`, `write_predictions_csv` | Adam training loop, Gaussian and mixture NLL, safeguards, scheduler, checkpoints |
| `mixture.py` | `find_peaks`, `mixture_moments`, `mixture_quantiles`, `density_curve`, `describe_density` | NumPy maths of the pooled density for mixture output |
| `group_training.py` | `train_together` | trains all networks of a committee, or similar candidate networks, at once; row n of every tensor belongs to network n, so they never mix |
| `committee.py` | `train_committee`, legacy `predict_committee` / `evaluate_committee`, modern `combine_modern_committee` / `predict_modern_committee` / `evaluate_modern_committee` | committee type follows the output mode |
| `optimisation.py` | `plan_candidate_search`, `run_candidate_search`; older `plan_activation_search`, `run_activation_search` | ranks candidate networks by validation loss; one JSON result per candidate, reused on an exact identity match |
| `baseline.py` | `compare_point_and_gaussian` | the health check |
| `model_bundle.py` | `create_model_bundle`, `open_model_bundle` | `.annzmodel` files, format 5 |
| `project.py` | `create_project_zip`, `open_project_zip` | project ZIPs, format 8, SHA-256 of the source data, saved candidate results |

## Web API

All routes are under `http://127.0.0.1:<port>/api/`. Slow routes start a
background job and return at once; the page then polls `GET /api/job`.

| Route | Method | Does | Background job |
|---|---|---|---|
| `/api/state` | GET | everything the page needs to draw itself | |
| `/api/job` | GET | progress of the current job; training and comparing candidates add `live`, with the loss points after the first `since` | |
| `/api/job/cancel` | POST | Stop button | |
| `/api/job/pause` | POST | Pause button: save the training run after the current epoch and end the job (status `paused`) | |
| `/api/reset` | POST | clear the workspace (Train a new model) | |
| `/api/catalogue` | POST | upload a catalogue (streamed to disk); a different file that would clear a split or model gets status 428 until sent with `?replace=true` | |
| `/api/selection` | POST | inputs and targets | |
| `/api/analyse` | POST | Check the data | yes |
| `/api/prepare` | POST | Split the data | yes |
| `/api/network` | POST | layer sizes and activations (Use this network), plus the typed candidate rows | |
| `/api/settings` | POST | output mode, safeguards, error columns, uncertainty, scheduler | |
| `/api/optimise` | POST | Compare candidates (`candidates`; the older `activation_choices` is read as one candidate) | yes |
| `/api/train` | POST | train one network or a committee; replaces an unfinished run | yes |
| `/api/train/resume` | POST | go on with the unfinished run (`unfinished_training` in `/api/state`), with its own settings | yes |
| `/api/train/discard` | POST | forget the unfinished run | |
| `/api/compare` | POST | health check | yes |
| `/api/evaluate` | POST | evaluation report | yes |
| `/api/predict` | POST | upload a catalogue and write predictions | yes |
| `/api/predictions/pdf` | GET | the PDF curves of one catalogue row (mixture) | |
| `/api/pdf-curves` | POST | the curves of one line of any PDF file, for the viewer; stores nothing | |
| `/api/download/predictions/{name}` | GET | one prediction or full-PDF CSV | |
| `/api/download/model` | GET | `.annzmodel` | |
| `/api/download/project` | GET | project ZIP (`include_data`; `settings_only` is kept for scripts, the page no longer uses it) | |
| `/api/download/architecture` | GET | architecture JSON | |
| `/api/open/project` | POST | open a project ZIP | |
| `/api/open/model` | POST | open a `.annzmodel` | |

Request bodies are pydantic models at the top of `server.py`
(`PrepareBody`, `TrainBody`, …); their `Field(...)` values are the web app's
defaults and limits. `tests/test_webapp.py` exercises the routes end to end.

## Workspace folder

Default `Documents/Galaxy Neural Network Analysis/workspace`, changeable with
`--workspace`.

| File | Contents |
|---|---|
| `state.json` | settings chosen in the page |
| `catalogue.csv` or `.tsv` | the uploaded catalogue |
| `checkpoint.bin` | trained weights (single network or committee) |
| `history.csv` | loss per epoch |
| `evaluation.csv` | latest evaluation report |
| `optimisation.csv` | ranked candidate-comparison results |
| `candidates/` | one JSON result per compared network, reused by later comparisons; kept by `/api/reset` |
| `quality.csv`, `correlations.csv` | Check the data results |
| `training_run.zip` | the unfinished training run, while there is one |
| `predictions/` | prediction CSVs and full-PDF CSVs, kept by `/api/reset`; `made_with.json` holds the SHA-256 of the model behind each file, and `/api/state` lists only those of the current model |

## Saved-format versions

When a saved format changes so that older files cannot be read correctly, its
format number goes up and the release is a major version (see
[contributing](contributing.md#versioning-and-releases)). Current formats:
checkpoint 2, committee checkpoint 2, model bundle 5, project ZIP 8. User-facing
details are in [saved files](../user-guide/saved-files.md).
