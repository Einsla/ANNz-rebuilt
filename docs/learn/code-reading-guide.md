# Code reading guide

This guide helps you read the source code if you know basic Python (functions,
classes, dictionaries, pandas tables) but have not used NumPy, PyTorch or
FastAPI much. For the machine-learning ideas themselves (layers, loss, epochs,
committees) read the [ML guide](ml-guide.md) first.

## How the pieces fit

```text
browser page (static/index.html, app.js)
        │  HTTP requests to 127.0.0.1:8765
        ▼
webapp/server.py ── webapp/jobs.py (runs slow work in the background)
        │          webapp/workspace.py (keeps state on disk)
        ▼
annz_rebuilt library
  data_analysis.py     check the catalogue
  data_preparation.py  split and scale
  architecture.py      describe the network
  optimisation.py      candidate comparison
  neural_network.py    train / evaluate / predict one network
  committee.py         committees and uncertainties
  group_training.py    trains a committee's networks at the same time
  mixture.py           peaks and curves of mixture output
  baseline.py          Gaussian-vs-point health check
  model_bundle.py      .annzmodel files
  project.py           project ZIPs
```

The library knows nothing about the web page. The page only collects choices
and draws results; every calculation happens in the library. The Streamlit
`app.py` is an older, deprecated front end on the same library.

## Suggested reading order

1. `architecture.py`: `NetworkStructure` (columns and layer sizes) and
   `Architecture` (adds one activation per layer, the output mode and the
   minimum sigma). Short, and only plain Python dataclasses.
2. `data_preparation.py`: `fit_data_preparation` (split and scaling) and
   `iter_prepared_batches` (hands out mini-batches).
3. `neural_network.py`: `build_network`, then `_run_one_adam_epoch`, then
   `_train_adam`, then `train_model`. The module docstring is a map.
4. `committee.py`: `train_committee`, `combine_modern_committee`,
   `_monte_carlo_sigma_input`.
   `group_training.py` holds the faster training of all members at once; its
   steps are the ones of `_train_adam`.
5. `optimisation.py` and `baseline.py`: both reuse `train_model`.
6. `model_bundle.py` and `project.py`: saving and loading.
7. `webapp/server.py`: each `@app.post("/api/...")` function is one button in
   the page. See [architecture](../development/architecture.md#web-api).

## Python conventions used

- **Type hints** such as `source: Path` say what kind of value is expected;
  they do not convert anything.
- **Keyword-only arguments:** a `*` in a parameter list means everything after
  it must be passed by name, for example `train_model(src, arch, prep, epochs=50)`.
- **Leading underscore** (`_train_adam`) marks a helper used only inside the
  module.
- **`@dataclass(frozen=True)`** makes a small record class whose fields cannot
  be changed after creation (`Architecture`, `DataPreparation`).
- **Callbacks** such as `on_epoch` are functions you pass in; the library calls
  them after each epoch so the page can update its progress bar.
- **`bytes` checkpoints:** trained weights are passed around as `bytes` so they
  can be stored in files and ZIPs unchanged.

## Main libraries

| Library | Role | Calls you will meet |
|---|---|---|
| pandas (`pd`) | tables and CSV files | `read_csv(..., chunksize=...)`, `to_numeric(errors="coerce")`, `DataFrame`, `to_csv` |
| NumPy (`np`) | fast arrays and maths | `asarray`, `isfinite`, `mean`, `sqrt`, `square`, `stack` |
| PyTorch (`torch`, `nn`) | networks, gradients, GPU | `nn.Linear`, `nn.Sequential`, `as_tensor`, `no_grad`, `backward`, `autograd.grad`, `optim.Adam` |
| FastAPI | the local web server | `@app.get`, `@app.post`, `UploadFile`, pydantic `BaseModel` request bodies |
| uvicorn | runs the FastAPI app | `uvicorn.run(app, host="127.0.0.1")` |
| Streamlit (`st`) | the deprecated interface in `app.py` | `selectbox`, `button`, `session_state` |
| Standard library | files and archives | `Path`, `json`, `zipfile.ZipFile`, `io.BytesIO`, `hashlib`, `threading` |

### pandas

- `pd.read_csv(path, chunksize=50_000)` returns the file in pieces of 50,000
  rows instead of all at once. Every step that reads the catalogue does this,
  so catalogues larger than memory work.
- `pd.to_numeric(column, errors="coerce")` turns text that is not a number
  into `NaN` (missing), which is then skipped.

### NumPy

- `axis=0` works down the rows (one result per column); `axis=1` works across
  each row.
- `np.isfinite` is `False` for missing and infinite values; it is used to
  decide which rows to skip.

### PyTorch

- A **tensor** is PyTorch's array; it can live on the CPU or a GPU.
  `torch.as_tensor(array, device=...)` converts a NumPy array.
- `model(x)` runs the network forward and returns predictions.
- `loss.backward()` works out the gradient of the loss for every weight;
  `optimizer.step()` then moves the weights; `optimizer.zero_grad()` clears
  the gradients before the next mini-batch.
- `with torch.no_grad():` switches gradient tracking off when only
  predicting, which saves memory.
- `torch.autograd.grad(output, inputs)` gives derivatives of the outputs with
  respect to the inputs: the Jacobian used for `sigma_input`.

### FastAPI

- `@app.post("/api/train")` above a function means "run this function when the
  page sends a POST request to `/api/train`".
- Request bodies are pydantic classes such as `TrainBody`; `Field(30, ge=0)`
  gives a default of 30 and rejects values below 0 automatically.
- Slow work is not done inside the request. The function hands a `work`
  function to `JobRunner.start`, returns at once, and the page polls
  `GET /api/job` every half second for progress.

## The uncertainty formula in code

`J[j, i]` is the derivative of predicted target `j` with respect to input `i`.
For independent input errors:

```python
variance_j = sum((J[j, i] * input_error[i]) ** 2 for i in inputs)
sigma_input_j = sqrt(variance_j)
```

In the code this is vectorised with `np.square`, `np.sum` and `np.sqrt`. The
Jacobian is first converted from scaled to original units. See the
[uncertainty guide](../user-guide/uncertainty.md).

## Saved architecture

`hidden_activations` is always written as an ordered list, one entry per
hidden layer: the first item belongs to hidden layer 1, and so on. Since
version 4.0.0 there is no single `activation` field, and the checkpoint
signature is built from this list, so a checkpoint cannot be continued with a
different set of activations.
