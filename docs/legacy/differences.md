# Differences from legacy ANNzPlus (C++)

ANNzPlus Python rebuilds the C++ [ANNzPlus](https://github.com/imdadmpt/ANNzPlus)
software. The research team decided that exact agreement with the C++ results
is **not** a goal: the rebuild keeps the network type and the legacy committee
rules, and changes other parts on purpose to follow modern practice. This page
says what is the same, what was changed deliberately, and what has not been
checked.

## At a glance

| Area | Legacy C++ ANNzPlus | Python | Kind |
|---|---|---|---|
| How you run it | command line, parameter files, one source folder per activation | local web app wizard or Python functions | intentional |
| Data format | whitespace records: inputs, their errors, optional targets | CSV/TSV with named columns and an input → error-column mapping | intentional |
| Network | fully connected, bias on every node, linear outputs | same | same |
| Activations | Tanh, Sigmoid, Leaky ReLU (slope 0.01), ReLU, Mish, Softplus, SiLU | same seven, and each hidden layer can use a different one | same, extended |
| Output | one value per target | Gaussian (value + learned width) by default; one value ("point") as baseline | intentional |
| Loss | squared error plus weight decay | Gaussian NLL (default) or MSE (point); no weight decay | intentional |
| Optimiser | variable-metric quasi-Newton ("vmmin") with periodic weight-decay update | Adam, optional learning-rate scheduler, early stopping | intentional (5.0.0) |
| Scaling | fitted on training + validation rows | fitted on training rows only, to avoid leakage | intentional |
| Splits | separate training and validation files you prepare | automatic, repeatable train/validation/test split | intentional |
| Model selection | best validation RMS weights saved | best validation loss weights saved | same idea |
| Committee | mean of members; scatter with M/(M-1) correction, zero for 1 or 2 members | legacy rules kept for point committees; Gaussian committees use the modern deep-ensemble rules | same, extended |
| Input-error propagation | averaged member Jacobians, committee only | same rule; also for single networks; Monte Carlo option | same, extended |
| Photo-z metrics | sigma_RMS, sigma_68, outlier fraction | same three, plus MAE, RMSE, R2, coverage_68 | same, extended |
| Saved models | per-network weight files | `.annzmodel` bundle and project ZIP | intentional |
| Numerical agreement | reference | not compared on matched data | not checked |

## What is reproduced from the C++ code

- Adjacent layers fully connected, no skip connections, linear outputs, a
  bias weight on every non-input node.
- The seven activation functions.
- Legacy committee prediction (arithmetic mean of members) and scatter, as in
  `Tanh/test.cpp`: for more than two members
  `M/(M-1) * (mean(y_member^2) - mean(y_member)^2)`; zero for one or two
  members.
- Legacy input-error propagation: member Jacobians are converted to original
  units, averaged, and independent errors are added in quadrature,
  `sigma^2 = sum_i (J_i * error_i)^2`.
- Measurement errors are used only for uncertainty, never as extra network
  inputs (in C++ training parses but ignores them).
- The photo-z metrics, with `delta_z = (z_phot - z_spec) / (1 + z_spec)`:
  `sigma_RMS = sqrt(mean(delta_z^2))`,
  `sigma_68 = (quantile_84.1 - quantile_15.9) / 2` (unweighted), and
  `outlier_fraction_percent = 100 * mean(|delta_z| >= 0.15)`.

## Deliberate changes

1. **Adam only.** The C++ variable-metric optimiser and its weight-decay
   update are not used. A Python port existed in versions 2.0.0 to 4.0.0 and
   is preserved at git tag `v2.0.0` (`legacy_vmmin.py`, `vmmin_training.py`)
   for anyone who needs to reproduce it.
2. **Gaussian output by default**, with the point output kept as a baseline
   and for the legacy committee. There is no C++ counterpart to the Gaussian
   output, the modern committee, `sigma_learned`, Monte Carlo propagation or
   `coverage_68`. See the [uncertainty guide](../user-guide/uncertainty.md).
3. **Training-only scaling.** C++ uses training plus validation rows, which
   lets validation information leak into training.
4. **Automatic three-way split** instead of user-prepared files, so a test
   set is always held back.
5. **Named columns** instead of a fixed record layout.
6. **R2** is reported using the evaluated split's own mean. Predictive Q2 was
   removed in 5.0.0 (almost identical to R2 for large samples).

## Not checked or not implemented

- **Matched comparison with C++.** No catalogue has been run through both
  programs to compare predictions and uncertainties. Passing the Python tests
  shows the code behaves as designed, not that it agrees with C++.
- **Initialisation and floating point.** Starting weights and numerical
  details differ from C++ and have not been quantified.
- **ANNz+ file adapter.** Old whitespace-delimited input files must be
  converted to CSV by hand.
- **Split strategy.** The split is random, not grouped by survey field or
  stratified by redshift; which is right depends on the scientific question.
- **Cross-validation.** K-fold or leave-one-out is not implemented.
- **Correlated input errors.** Errors are assumed independent; correlated
  errors would need a covariance matrix.

## C++ source layout (for reference)

The upstream repository has one folder per activation (`Tanh`, `Sigmoid`,
`Leaky_ReLU`, `ReLU`, `Mish`, `Softplus`, `SiLU`), each repeating the same
core files, plus `example/` and `ANNz_manual.pdf`.

| C++ file | Contents | Python equivalent |
|---|---|---|
| `network.h/.cpp` | network, forward pass, derivatives, Jacobians, architecture and weight files | `architecture.py`, `neural_network.py` |
| `train_network.h/.cpp` | per-pattern squared error and weight gradients | PyTorch autograd in `neural_network.py` |
| `train.h/.cpp` | data loading, normalisation, vmmin, weight decay, validation selection | `data_preparation.py`, `neural_network.py` (Adam) |
| `test_network.h/.cpp` | loading a trained network, normalisation, input Jacobians | `neural_network.py` (`predict_single`) |
| `test.h/.cpp` | committee inference, scatter, input-error propagation | `committee.py` |
| `util.h/.cpp` | parsing data and parameter files | pandas `read_csv` |

See also [coming from ANNzPlus](coming-from-annzplus.md).
