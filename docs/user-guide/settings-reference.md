# Settings reference

Every setting in the web app, its default, and when to change it. Settings
marked *Advanced* are under **Advanced settings** in their step. Values in
"scaled units" are in units of the training data's standard deviation (see
the [ML guide](../learn/ml-guide.md#scaling)).

## Split the data

| Setting | Default | Allowed | Change it when |
|---|---|---|---|
| Training % | 70 | 1 to 99 | you have very few rows (raise it a little) |
| Validation % | 15 | 0 to 98 | rarely; 0 turns off early stopping and the scheduler |
| Test % | 15 | worked out: 100 - training - validation | (read only; red when training + validation is over 100%) |
| Random seed *(Advanced)* | 42 | 0 or more | you want to check results do not depend on one particular split |
| Stratify by | none (random split) | any one column | the target is skewed or the catalogue small, so a random split could leave a range of it out of one split |
| Rows read at a time *(Advanced)* | 50,000 | 1,000 to 1,000,000 | the computer runs short of memory (lower it) |
| Mini-batch size *(Advanced)* | 512 | 1 to 65,536 | the GPU runs out of memory (lower it) |

The test set is whatever is left (default 15%).

With **Stratify by** on none, the usable rows are shuffled with the seed and
cut at the percentages, so each count is within one row of its share. Splits
made up to version 5.12.1 were drawn row by row, so their counts are only close.

With **Stratify by**, the rows are sorted by that column and dealt out in
blocks sized by the percentages: 70/15/15 gives blocks of 20 rows (14
training, 3 validation, 3 test), 80/10/10 blocks of 10, 33/33/34 blocks of 3.
The order inside each block is random but fixed by the seed.

## Check the data

| Setting | Default | Change it when |
|---|---|---|
| Row filters | none | you want to keep only a range of a column (for example 0.01 ≤ z ≤ 0.3), or to drop placeholder values such as -9999; each filter has a column, a minimum and a maximum (either may be empty) |
| Rows read at a time *(Advanced)* | 50,000 | the computer runs short of memory (lower it) |

## Describe the network

| Setting | Default | Change it when |
|---|---|---|
| Output (the three tabs) | Gaussian | mixture: some objects fit more than one answer; point: you want the baseline for comparison. Changing it clears the trained model, after asking |
| Gaussians per target (mixture only) | 3 (2 to 10) | you expect more than two separate answers; it is the most peaks one network can make, not the number you will see; changing it clears the trained model |
| Hidden layers (per candidate) | one layer of 10 | 1 or 2 layers of 5 to 20 neurons suit a few inputs; edit them in the candidate's diagram (click a number to change it, **+** adds a layer, **×** removes one; 1 to 10 layers of 1 to 4096 neurons) |
| Activation per layer | tanh | picked on the arrow into each hidden layer; the legacy README recommends `tanh`, `leaky_relu` or `relu`; to compare activations, add candidates that differ only in them |
| Candidates | 1 | add more with **+ Add candidate** to compare layer sizes and depths |
| Max epochs per candidate *(Advanced)* | 2000 | an upper limit: early stopping usually ends a candidate sooner. Lower it for a quicker, rougher ranking |
| Early-stopping patience per candidate *(Advanced)* | 30 | lower it, to 10 for example, for a quicker, rougher ranking |
| Minimum improvement *(Advanced)* | 0.00000001 | as in [Train](#train): a smaller drop below the lowest validation loss adds 1 to the early-stopping count (and the scheduler's), a larger one sets it back to 0 |
| Also try different learning rates *(Advanced)* | off | off = every candidate uses the Train step's starting learning rate; on = tick rates to try (0.0003 and 0.001 ticked), and each network is tried with each rate |
| Also use the scheduler in the comparison *(Advanced)* | off | off compares candidates at a constant learning rate; on also starts each candidate's early stopping count at the minimum learning rate, so the comparison takes longer |
| Minimum sigma *(Advanced)* | 0.001 (scaled) | the box is only shown in a project that uses another value; the learned widths collapse to tiny values; changing it clears the trained model |

One candidate is used as it is (**Use this network**).
Otherwise **Compare candidates** trains each network briefly; at most 24
networks (candidates × learning rates) are allowed.
Results are saved in the workspace's `candidates` folder and reused when the
same comparison runs again with the same data and settings.

## Train

| Setting | Default | Allowed | Change it when |
|---|---|---|---|
| Members | 5 | 1 to 20 | more members give a steadier `sigma_model` but take longer |
| Max epochs | 9999 | 1 to 20,000 | only an upper limit when early stopping is on |
| Early-stopping patience *(Advanced)* | 30 | 0 to 1000; 0 = off | small data sets can use 50 to 100. With the scheduler, the count starts at its minimum learning rate |
| Minimum improvement *(Advanced)* | 0.00000001 | 0 to 1; 0 = any drop | training goes on for too long with tiny gains (raise it, to 0.0001 for example); smaller drops do not restart the counts of the scheduler and of early stopping unless they add up to this much |
| Starting learning rate *(Advanced)* | 0.001 | above 0, up to 1 | loss jumps about (lower it) or falls very slowly (raise it); the scheduler lowers it during training |
| Training-input noise *(Advanced)* | off | Gaussian and mixture | your inputs have significant errors; see [uncertainty](uncertainty.md#optional-training-input-noise) |

### Gaussian training safeguards (Advanced)

The Train step only shows these in a project that uses other values than the
defaults, because networks this small rarely need tuning here. The library takes
them as arguments of `train_model` and `train_committee`.

| Setting | Default | What it does | Try it when |
|---|---|---|---|
| MSE warm-start epochs | 0 (off) | fits only the mean for the first N epochs; those epochs are never kept | the Gaussian predicts worse than the point baseline |
| beta-NLL (Gaussian only) | 0 (off) | stops the network hiding a poor mean behind large widths; 0.5 is typical | same as above |
| Gradient clipping norm | 5.0 (0 = off) | limits the size of each update | training is unstable at the start |

### Learning-rate scheduler (Advanced)

On by default (since 5.5.0), so the learning rate is lowered when training
stalls. Untick it for a constant learning rate.

| Setting | Default | What it does |
|---|---|---|
| Reduce the learning rate… | on | turns on `ReduceLROnPlateau` |
| Factor | 0.5 | the rate is multiplied by this at each drop |
| Patience (epochs) | 10 | epochs without improvement before a drop |
| Minimum learning rate | 0.000001 | the rate never goes below this |

It watches the same validation loss as early stopping and needs a validation
split. Early stopping starts counting only when the rate has
reached the minimum, so every drop gets its chance; a higher minimum therefore
ends training sooner. When you continue training, the learning rate you type now is the new
starting rate.

**Comparing scheduler off and on fairly:** change only the scheduler. Keep the
catalogue, split and seed, network, output, safeguards, members, starting
learning rate and epochs the same. Compare the best validation loss, the epoch
it was reached, and the test RMSE and `coverage_68`. Repeat with another seed
if the difference is small.

### Compute on (Advanced)

| Setting | Default | What it does |
|---|---|---|
| Device | Auto | **Auto** uses the NVIDIA GPU when one is available and the CPU otherwise; **CPU** always uses the CPU; **GPU (NVIDIA)** always uses the GPU |

The choice applies to every step that runs a network (comparing candidates,
training, evaluating, predicting). It belongs to this computer, not to the
analysis: it is kept when you start a new analysis and is not stored in
project ZIPs. Without a usable GPU (the CPU-only build of PyTorch, or no
NVIDIA driver) only CPU is offered, and the hint below says why. A GPU choice
made earlier falls back to Auto when the GPU is no longer available.

## Health check (Evaluate step, Advanced)

| Setting | Default |
|---|---|
| Epochs (each) | 50 |
| Learning rate | 0.001 |
| Split | validation (fixed, so the test split stays unseen until Evaluate) |

## Uncertainty settings (Evaluate and Predict)

| Setting | Default | Notes |
|---|---|---|
| sigma_input method | Jacobian | Monte Carlo is slower but handles curved responses |
| Monte Carlo draws per object | 100 | 2 to 10,000; shown only when Monte Carlo is selected |
| sigma_input in sigma_total | automatic (not a setting) | left out only when the model was trained with input noise (to avoid counting that scatter twice), included otherwise; the panel says which |

## Library defaults that differ from the web app

When you call the Python functions directly, some defaults are more cautious
than the web app's:

| Function | Setting | Library default | Web app default |
|---|---|---|---|
| `train_model` | `epochs` | 10 | 9999 |
| `train_model`, `train_committee` | `early_stopping_patience` | None (off) | 30 |
| `train_model`, `train_committee` | `early_stopping_min_improvement` | 0 (any drop) | 0.00000001, also as the scheduler's `min_improvement` |
| `train_model`, `train_committee` | `early_stopping_after_min_lr` | False | on whenever the scheduler is on |
| `train_committee` | `committee_size`, `epochs` | 5, 100 | 5, 9999 |

See [using the library](../learn/using-the-library.md).
