# Prediction uncertainty: legacy and modern committees

Gaussian networks are the default output (since 5.0.0). One Gaussian network,
or a **modern committee** (deep ensemble) of several, is the main way to get
predictions with uncertainties; the **legacy ANNzPlus committee** of point
networks remains available as a baseline. This page explains what each
uncertainty term means, how it is calculated, and when to include it.

## The four sigmas at a glance

| Term | Where it comes from | Shrinks when |
|---|---|---|
| `sigma_input` | the measurement errors of the inputs, pushed through the network | the inputs are measured more precisely |
| `sigma_model` | disagreement between committee members | there is more training data like this galaxy |
| `sigma_learned` | the scatter each network learned the target has around its prediction | the target itself scatters less (it cannot go below what the data allow) |
| `sigma_total` | all three combined in quadrature | any of them shrinks |

The legacy committee (point networks) reports two of these under older
names: `committee_std` (like `sigma_model`, with the legacy M/(M-1)
correction) and `input_error_std` (like `sigma_input`, Jacobian method),
plus their total `total_std`. It has no `sigma_learned`.

## Probabilistic (Gaussian) members

A point network outputs one value per target and is trained with mean squared
error. A Gaussian network outputs two values per target:

- `mu`: the predicted mean;
- `sigma_learned = softplus(raw) + sigma_floor`: a learned 1-sigma width that
  is always at least `sigma_floor` (default 0.001 in scaled target units).

Gaussian networks are trained with the Gaussian negative log-likelihood

`NLL = 0.5 * [log(sigma^2) + (y - mu)^2 / sigma^2]` (averaged, constant omitted)

using Adam. The best epoch is chosen by **validation NLL** (validation MSE of
`mu` is also recorded in the history). Adam is the only optimiser.

### Training safeguards

| Setting | Default | Effect |
|---|---|---|
| `sigma_floor` (part of the architecture) | 0.001 | smallest possible width, in scaled target units |
| `mse_warmup_epochs` | 0 | first N epochs fit `mu` with MSE; never selected as the best epoch and not counted for early stopping |
| `beta_nll` | 0 | beta-NLL (Seitz et al. 2022): each value's NLL is weighted by `sigma^(2*beta)`, held constant for the gradient; 0.5 is typical |
| `gradient_clip_norm` | 5.0 (Gaussian), off (point) | largest allowed gradient norm per update; 0 turns it off |

Validation selection always uses the ordinary NLL, whatever `beta_nll` is.

### Point baseline and health check

Point networks (MSE) are kept as a baseline. `compare_point_and_gaussian`
(`baseline.py`, or **Run health check** in the Evaluate step of the web app) trains a
point and a Gaussian network on the same split, architecture, activations and
seed and reports RMSE and bias for both, the Gaussian's mean `sigma_learned`
next to the point RMS residual, and the Gaussian's `coverage_68`. It warns if
the Gaussian RMSE is more than 10% worse or coverage is outside 0.60-0.76.

`sigma_learned` estimates the scatter of the target around the mean that the
network cannot explain from its inputs: intrinsic scatter, target measurement
error, and any scatter caused by noisy inputs during training.

## Modern committee

A modern committee trains N Gaussian members (default 5) from different seeds
on the same train/validation/test splits. Each object then has N means and N
widths, combined as:

| Quantity | Formula | Meaning |
|---|---|---|
| `prediction` | mean of member `mu` | committee prediction |
| `sigma_model` | standard deviation of member `mu` (population, ddof = 0) | committee disagreement; model (epistemic) uncertainty |
| `sigma_learned` | `sqrt(mean of member sigma_learned^2)` | average learned width |

With one member, `sigma_model` is zero. Unlike the legacy committee, there is
no M/(M-1) correction and no rule that sets the spread to zero for two
members; that rule still applies to the legacy committee.

### Optional training-input noise

If error columns are mapped, each member can add Gaussian noise
`N(0, error)` to its training inputs. The noise is redrawn every epoch from a
reproducible stream seeded by the member seed and the epoch. Validation inputs
are never perturbed. Missing, non-finite or negative error values give that
input zero noise; rows are not dropped, so splits do not change.

## Input-error propagation: sigma_input

`sigma_input` propagates the mapped 1-sigma input measurement errors to the
prediction. Errors are assumed independent. Two methods are available:

- **Jacobian (default):** member Jacobians of `mu` are converted to original
  units and averaged, then
  `sigma_input^2 = sum_i (J_i * error_i)^2`. This is the same first-order rule
  as the legacy committee. It is fast, but assumes the network is close to
  linear over the size of the errors.
- **Monte Carlo:** each object is copied K times (default 100); each copy's
  inputs are perturbed by `N(0, error)`; every copy goes through every member
  in one vectorised pass; `sigma_input` is the sample standard deviation of
  the K committee-mean predictions. This captures non-linear response. Work is
  done in blocks of at most 65,536 perturbed rows, and draws are reproducible
  for a fixed seed. It costs about K x N forward passes per object.

For a near-linear model with small errors the two methods agree (see
`tests/test_uncertainty.py`).

## Total uncertainty and the double-counting option

`sigma_total = sqrt(sigma_input^2 + sigma_model^2 + sigma_learned^2)`

The prediction CSV also reports `lower_68 = prediction - sigma_total` and
`upper_68 = prediction + sigma_total`.

**When to leave `sigma_input` out.** If the members were trained with input
noise (or the training inputs were already noisy at the level of their
errors), the extra target scatter caused by input errors is already part of
what `sigma_learned` learned. Adding `sigma_input` on top can count the same
scatter twice and make `sigma_total` too large. The web app therefore
decides automatically (setting **Auto**, the default): it leaves `sigma_input`
out of `sigma_total` when the model was trained with training-input noise and
includes it otherwise. `sigma_input` is still reported in its own column. You
can override this with "Always include" or "Always leave out", for example if
your training inputs were already noisy at the level of their errors; use the
coverage check below to see which choice is better sized for your data.

## Coverage check

Evaluating a modern committee reports `coverage_68`: the fraction of
evaluated objects whose true value lies within `prediction +/- sigma_total`.
If the uncertainties are well sized and roughly Gaussian, this is about 0.68.
Lower values mean `sigma_total` is too small; higher values mean it is too
large. `sigma_input` in the evaluation needs error columns in the evaluated
catalogue; without them it is zero and the report says so.

This is a single global check. Calibration, PIT/CRPS, binned coverage and
out-of-distribution flags are not implemented yet.

## Prediction CSV columns

Gaussian models write, for each target `t`: `t_prediction, t_sigma_input,
t_sigma_model, t_sigma_learned, t_sigma_total, t_lower_68, t_upper_68`.
The columns written for point networks and the legacy committee are listed in
[saved files](saved-files.md#prediction-csv).

## Where to go next

- [Reading your results](reading-results.md): what to do when `coverage_68`
  is too low or too high.
- [Settings reference](settings-reference.md#uncertainty-settings-evaluate-and-predict):
  the uncertainty settings and their defaults.
- [ML guide](../learn/ml-guide.md#5-measurement-errors-on-the-inputs-sigma_input):
  the same ideas explained from the beginning.
