# Machine learning in this project: a guide for Python programmers

This guide is for someone who is comfortable with ordinary Python (functions,
lists, dictionaries, classes, pandas tables) but has not written machine
learning code before. It explains each idea in everyday terms and points to
the exact function that does it. Read it next to the code.

The task throughout: **predict a number we cannot measure cheaply (for
example log velocity dispersion) from numbers we can (magnitudes in a few
photometric bands).**

---

## 1. The data: inputs, targets and three splits

*File: `src/annz_rebuilt/data_preparation.py`*

- **Inputs** (also called features) are the columns the network sees, e.g.
  `g`, `r`, `i` magnitudes.
- **Targets** are the columns it must learn to predict, e.g. `logsigma`.
- Each catalogue row is one galaxy, one **example**.

The rows are split once, at random but repeatably (fixed `random_seed`):

| Split | Used for | Why |
|---|---|---|
| training (e.g. 70%) | adjusting the network's weights | the network learns from these |
| validation (e.g. 15%) | choosing the best epoch, network and settings | an honest check during development |
| test (e.g. 15%) | the final score, once, at the end | never used for any choice, so it is unbiased |

`fit_data_preparation()` decides which row goes where (`_split_masks`) and
measures each column's mean and standard deviation **on training rows only**.

### Scaling

Neural networks learn best when every column is roughly "0 plus or minus 1".
So every value is converted to

```
scaled = (value - training_mean) / training_std
```

`iter_prepared_batches()` reads the catalogue in chunks, applies this scaling
and hands out small groups of rows called **mini-batches** (default 512 rows).
Predictions are converted back with `value = scaled * std + mean`.

---

## 2. The network: a stack of layers

*File: `src/annz_rebuilt/neural_network.py`, function `build_network()`*

A fully connected network is a chain of simple steps:

```
inputs (3 numbers) -> hidden layer (10 numbers) -> output (1 number)
```

Each **layer** (`nn.Linear`) computes, for every one of its neurons,

```
neuron = w1*x1 + w2*x2 + w3*x3 + b
```

The `w` values are **weights** and `b` is a **bias**. They start as small
random numbers. "Training" means finding good values for all of them.

Between layers sits an **activation function** (tanh, ReLU, ...). It bends
the straight-line combination, e.g. `tanh` squashes any number into -1..1.
Without it, any stack of layers would still be a straight line, and the
network could not learn curved relationships.

PyTorch stores numbers in **tensors**, which are like NumPy arrays that can
also live on a GPU and remember how they were computed (needed for
gradients, below). `torch.as_tensor(array)` converts a NumPy array.

### Point and Gaussian networks

- A **Gaussian** network (the default) outputs two numbers per target: the
  guess `mu` and a width `sigma` saying how uncertain it is for this galaxy.
  `split_output()` cuts the raw output in half and passes the second half
  through `softplus`, a smooth function that is always positive, then adds
  a small minimum (`sigma_floor`, default 0.001 in scaled units) so the
  width can never shrink to zero.
- A **point** network outputs one number per target: its best guess. It is
  kept as a **baseline**: if a Gaussian network predicts clearly worse than
  a point network of the same shape, something in the Gaussian training
  needs attention (see the health check in section 6).

---

## 3. Training: making the network less wrong, a little at a time

*File: `src/annz_rebuilt/neural_network.py`, functions `_train_adam()` and
`_run_one_adam_epoch()`*

### The loss: one number for "how wrong"

- Point networks use the **mean squared error (MSE)**: the average of
  `(prediction - truth)^2`.
- Gaussian networks use the **Gaussian negative log-likelihood (NLL)**,
  `0.5 * (log(sigma^2) + (truth - mu)^2 / sigma^2)`. The second term
  punishes wrong guesses, but less where the network admits a large `sigma`;
  the first term stops it from simply claiming huge `sigma` everywhere. The
  balance makes `sigma` match the real scatter. (`_gaussian_nll()`)

### One training step

For each mini-batch, `_run_one_adam_epoch()` does four things:

```python
optimizer.zero_grad()  # forget the previous step's gradients
loss = loss_fn(model(x), y)  # 1. predict  2. measure how wrong
loss.backward()  # 3. gradients: which way should each weight move?
optimizer.step()  # 4. move every weight a small step that way
```

`loss.backward()` is PyTorch's **automatic differentiation**: it works out,
for every weight, how much the loss would change if that weight changed a
tiny bit (the **gradient**). The **optimiser** then uses the gradients to
update the weights. The **learning rate** sets how big the steps are.

- **Adam** (`torch.optim.Adam`) is the only optimiser in this project. It
  adapts the step size for each weight separately and updates after every
  mini-batch. (The legacy ANNzPlus optimiser, vmmin, was removed in version
  5.0.0; it is kept in git at tag `v2.0.0`.)

### Keeping Gaussian training stable

Learning a width as well as a mean is harder than learning the mean alone,
so Gaussian training has a few safeguards (`train_model` arguments, also in
the web page):

- **Minimum sigma** (`sigma_floor`): if `sigma` could reach zero, the
  `1/sigma^2` term would explode.
- **MSE warm-start** (`mse_warmup_epochs`): fit the mean with plain MSE for
  the first few epochs, then switch to NLL. Those epochs are never picked as
  the best.
- **beta-NLL** (`beta_nll`): multiplies each value's loss by `sigma^(2*beta)`
  (without letting that factor affect the gradient), so the network cannot
  "give up" on hard galaxies by declaring a large `sigma`. 0 = ordinary NLL.
- **Gradient clipping** (`gradient_clip_norm`): if one update would be very
  large, it is scaled down to this size (`clip_grad_norm_`).

### Epochs, validation and early stopping

- One **epoch** = every training row seen once. Training runs many epochs.
- After each epoch, `_train_adam()` scores the network on the **validation**
  split (`_validation_loss` / `_validation_losses`).
- `_BestModelTracker` remembers the weights from the epoch with the lowest
  validation loss. The training loss nearly always keeps falling, but if the
  validation loss starts rising the network is memorising the training rows
  (**overfitting**); the best-validation weights are the ones returned.
- **Early stopping** (optional `patience`) ends training when the validation
  loss has not improved for that many epochs.

### Learning-rate scheduler (optional)

The **learning rate** is the size of each step Adam takes. By default it stays
constant. Large steps make fast progress early on but can keep "jumping over"
the best weights later; small steps settle more precisely but are slow. A
**scheduler** starts large and makes the steps smaller once progress stalls.

This project offers PyTorch's `ReduceLROnPlateau`, **off by default**:

```python
result = train_model(
    source,
    architecture,
    preparation,
    epochs=200,
    learning_rate=0.001,
    early_stopping_patience=30,
    lr_scheduler={"factor": 0.5, "patience": 10, "min_lr": 1e-6},
)
```

- After each epoch it looks at the **same validation loss** early stopping
  uses (Gaussian NLL, or MSE for point networks). If that loss has not
  improved for `patience` epochs, the learning rate is multiplied by `factor`
  (0.5 halves it), but never goes below `min_lr`. `lr_scheduler={}` uses
  these defaults; `None` (the default) keeps the rate constant.
- **MSE warm-start epochs are skipped**: the scheduler only starts watching
  once NLL training begins, just like early stopping.
- It needs a **validation split**. Without one it is switched off and
  `result["training_notes"]` says so.
- If the scheduler's patience is **not smaller** than the early-stopping
  patience, training would normally stop before the rate could ever drop, so
  a warning is shown (and added to `training_notes`). Typical choice:
  scheduler patience about a third of the early-stopping patience.
- The history gains a **`learning_rate`** column (the rate used for that
  epoch), so you can see where the drops happened next to the loss curves.
  The web page draws it on the right-hand, logarithmic axis of the chart.
- Every committee member has its own scheduler. The activation search keeps a
  constant rate unless you tick "Also use the learning-rate scheduler in the
  search" (`run_activation_search(..., use_lr_scheduler=True)`), so candidates
  are normally compared on their starting rate alone.

**A fair comparison (scheduler off vs on).** Change only the scheduler and
keep everything else identical: the same catalogue file, the same prepared
split (same percentages and random seed), the same architecture and
activations, the same output mode and safeguards, the same starting learning
rate, epochs and early-stopping patience, and the same member count (each
member's starting weights come from the seed). Then compare:

1. the **best validation loss** (the one used to pick the returned weights);
2. the **epoch where early stopping triggered** (or the best epoch, if you
   train for a fixed number of epochs) - a scheduler often trains longer but
   ends lower;
3. on the **test** split, **RMSE** and, for Gaussian models, **coverage_68**
   (should stay near 0.68).

One run each is a start, but differences of a few per cent can be noise:
repeating both with a few different seeds shows whether the gap is real.

### Checkpoints

A **checkpoint** is the saved weights plus the optimiser's memory and the
loss history (`_pack_checkpoint`, `_read_checkpoint`). It lets training stop
and continue later, and is what the `.annzmodel` file contains. With the
scheduler on, it also holds the scheduler's memory (`lr_scheduler_state`: the
best loss so far and how many epochs it has waited). When you continue
training, that memory is restored, but the **learning rate you type now wins**
(as always), and the factor, patience and minimum you choose now replace the
saved ones; any later reduction starts from the new rate.

---

## 4. Committees: many networks are better than one

*File: `src/annz_rebuilt/committee.py`*

Training starts from random weights, so two networks trained on the same
data give slightly different answers. A **committee** (or **ensemble**)
trains several (`train_committee`) and averages them.

- How much the members **disagree** tells us how unsure the model itself is
  (`sigma_model`); it is large where training data was sparse.
- The **legacy committee** follows the ANNzPlus C++ formulas.
- The **modern committee** uses Gaussian members and combines them in
  `combine_modern_committee()`:
  - prediction = average of member `mu`
  - `sigma_model` = spread of member `mu`
  - `sigma_learned` = typical member `sigma` (the scatter the data has)

---

## 5. Measurement errors on the inputs: sigma_input

Magnitudes have measurement errors. How do they affect the prediction?

- **Jacobian method**: the **Jacobian** is the table of slopes
  "change in output per unit change in input", found with
  `torch.autograd.grad`. For small, independent errors,
  `sigma_input^2 = sum((slope * input_error)^2)`.
- **Monte Carlo method** (`_monte_carlo_sigma_input`): make K noisy copies of
  each galaxy by adding random errors to its inputs, predict all copies, and
  measure the spread of the answers. Slower, but correct even when the
  network is curved.

`sigma_total` combines all three:
`sqrt(sigma_input^2 + sigma_model^2 + sigma_learned^2)`.
See [development/UNCERTAINTY.md](development/UNCERTAINTY.md) for when to leave
`sigma_input` out.

---

## 6. Judging the result

*Functions `evaluate_model()`, `evaluate_committee()`,
`evaluate_modern_committee()`*

| Metric | Meaning |
|---|---|
| MAE | average size of the error, in target units |
| RMSE | like MAE but punishes large errors more |
| R2 | fraction of the target's variation that the model explains (1 = perfect) |
| coverage_68 | fraction of galaxies whose true value lies within prediction +/- sigma_total; about 0.68 means the uncertainties are the right size |

### Health check against the point baseline

*File: `src/annz_rebuilt/baseline.py`, function `compare_point_and_gaussian()`*

Trains a point and a Gaussian network with the same data split, shape,
activations and seed, then compares them on held-out rows:

- **RMSE and bias** of both: the Gaussian should predict about as well as the
  point network (a warning appears if it is more than 10% worse).
- **Mean `sigma_learned` versus the point model's RMS residual:** the learned
  width estimates the scatter the network cannot explain, so the two should
  be similar.
- **coverage_68** of the Gaussian: about 0.68 when the widths are right.

---

## 7. Where the web page fits in

*Folder: `src/annz_rebuilt/webapp/`*

The page (`static/index.html`, `static/app.js`) only collects choices and
draws results. Each button sends a request to the local Python server
(`server.py`), which calls the functions described above. Slow steps run in
the background (`jobs.py`), and everything is saved in a workspace folder
(`workspace.py`) so nothing is lost if the page is refreshed.

## Suggested reading order

1. `data_preparation.py` - splits and scaling
2. `architecture.py` - what a network description contains
3. `neural_network.py` - `build_network`, then `_run_one_adam_epoch`, then
   `_train_adam`
4. `committee.py` - `train_committee`, `combine_modern_committee`
5. `optimisation.py` - trying several activation functions
6. `baseline.py` - the Gaussian-versus-point health check
7. `webapp/server.py` - how the page calls all of the above

## Glossary

- **activation function**: the bend applied after each hidden layer.
- **batch / mini-batch**: a small group of rows processed together.
- **bias**: the `+ b` term of a neuron.
- **epoch**: one pass over all training rows.
- **gradient**: how the loss changes when one weight changes.
- **hidden layer**: a layer between the inputs and the outputs.
- **loss**: a single number measuring how wrong the predictions are.
- **optimiser**: the rule that updates weights from gradients (here, Adam).
- **overfitting**: learning the training rows by heart instead of the pattern.
- **tensor**: PyTorch's array type.
- **weight**: a number inside the network that training adjusts.
