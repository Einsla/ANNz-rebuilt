# Prediction uncertainty: legacy and modern committees

Version 3.0.0 adds a **modern committee** (a deep ensemble of probabilistic
networks) alongside the existing **legacy ANNzPlus committee**. Both remain
available. This page explains what each uncertainty term means, how it is
calculated, and when to include it.

## Probabilistic (Gaussian) members

A point network outputs one value per target and is trained with mean squared
error. A Gaussian network outputs two values per target:

- `mu`: the predicted mean;
- `sigma_learned = softplus(raw) + 1e-6`: a learned 1-sigma width that is
  always positive.

Gaussian networks are trained with the Gaussian negative log-likelihood

`NLL = 0.5 * [log(sigma^2) + (y - mu)^2 / sigma^2]` (averaged, constant omitted)

using Adam. The best epoch is chosen by **validation NLL** (validation MSE of
`mu` is also recorded in the history). Legacy vmmin does not support Gaussian
networks. Point networks with Adam or vmmin behave exactly as before; their
saved configurations, checkpoint signatures and bundles are unchanged.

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
scatter twice and make `sigma_total` too large. The app therefore has an
option to exclude `sigma_input` from `sigma_total`; `sigma_input` is still
reported in its own column. Use the coverage check below to decide which
choice is better sized for your data.

## Coverage check

Evaluating a modern committee reports `coverage_68`: the fraction of
evaluated objects whose true value lies within `prediction +/- sigma_total`.
If the uncertainties are well sized and roughly Gaussian, this is about 0.68.
Lower values mean `sigma_total` is too small; higher values mean it is too
large. `sigma_input` in the evaluation needs error columns in the evaluated
catalogue; without them it is zero and the report says so.

This is a single global check. Calibration, PIT/CRPS, binned coverage and
out-of-distribution flags are not implemented yet.

## Prediction CSV columns (modern committee)

`source_row`, then for each target `t`:

`t_prediction, t_sigma_input, t_sigma_model, t_sigma_learned, t_sigma_total,
t_lower_68, t_upper_68`

Legacy-committee and single-network CSV columns are unchanged.

## Saved formats

- Committee checkpoints: format 2 (adds committee type, output mode and noise
  columns). Format 1 checkpoints load as legacy committees.
- Model bundles (`.annzmodel`): format 4 (format 3 added `output_mode`,
  committee type, input-noise columns and uncertainty settings; format 4
  stores only per-layer `hidden_activations`). Older formats are rejected.
- Project ZIPs: format 7. Older formats are rejected.
