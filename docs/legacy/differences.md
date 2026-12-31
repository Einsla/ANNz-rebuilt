# Differences from legacy ANNzPlus (C++)

ANNzPlus Python rebuilds the C++ [ANNzPlus](https://github.com/imdadmpt/ANNzPlus)
software. The research team decided that exact agreement with the C++ results
is **not** a goal: the rebuild keeps the network type and the legacy committee
rules, and changes other parts on purpose to follow modern practice. This page
says what is the same, what was changed deliberately, and what has not been
checked. It describes version 5.6.1.

## At a glance

| Area | Legacy C++ ANNzPlus | Python | Kind |
|---|---|---|---|
| How you run it | command line, parameter files, one source folder per activation | local web app wizard or Python functions | intentional |
| Data format | whitespace records: inputs, their errors, optional targets | CSV/TSV with named columns and an input → error-column mapping | intentional |
| Network | fully connected, bias on every node, linear outputs | same | same |
| Activations | Tanh, Sigmoid, Leaky ReLU (slope 0.01), ReLU, Mish, Softplus, SiLU; one per build | same seven; each hidden layer can use a different one (tanh by default) | same, extended |
| Choosing the activation | compile and train each activation folder, compare by hand | **Compare candidates** in Describe the network: candidates that differ in their activations are trained briefly and the one with the lowest validation loss is kept (search added in 5.4.0, merged into Describe the network in 5.7.0, the Auto option replaced by explicit candidates in 5.7.1) | intentional |
| Choosing the layout | write one layout per parameter file, train each, compare by hand | draw candidate layouts (e.g. one layer of 10, two layers of 10) as editable diagrams in Describe the network (5.7.1, restyled in 5.7.2); **Compare candidates** ranks them by validation loss and saves each result as a JSON file that is reused when the same comparison runs again (5.7.0) | intentional |
| Output | one value per target | Gaussian (value + learned width) by default; one value ("point") as baseline | intentional |
| Loss | squared error plus weight decay | Gaussian NLL (default) or MSE (point); no weight decay | intentional |
| Optimiser | variable-metric quasi-Newton ("vmmin") with periodic weight-decay update | Adam (5.0.0) | intentional |
| Learning rate | fixed by the vmmin line search | starting rate 0.001 (Train > Advanced); reduce-on-plateau scheduler **on by default** (halves it after 10 epochs without improvement, minimum 1e-6; 5.5.0); progress shows the rate per epoch (5.6.0) | intentional |
| Stopping | fixed number of iterations | maximum 2000 epochs with early stopping (patience 30, counted from the scheduler's minimum learning rate), best validation epoch kept | intentional |
| Scaling | fitted on training + validation rows | fitted on training rows only, to avoid leakage | intentional |
| Splits | separate training and validation files you prepare | automatic, repeatable train/validation/test split | intentional |
| Model selection | best validation RMS weights saved | best validation loss weights saved | same idea |
| Committee | mean of members; scatter with M/(M-1) correction, zero for 1 or 2 members | legacy rules kept for point committees; Gaussian committees (default 5 members) use the modern deep-ensemble rules | same, extended |
| Uncertainty terms | committee scatter and input-error term | point: same as C++; Gaussian: `sigma_model` (member spread), `sigma_learned` (predicted width), `sigma_input` (input errors), combined in quadrature into `sigma_total` | same, extended |
| Input-error propagation | averaged member Jacobians, committee only | same rule; also for single networks; Monte Carlo option (draws setting shown only for Monte Carlo) | same, extended |
| `sigma_input` in the total | always added | added automatically unless the model was trained with input noise, where it would be counted twice (5.6.1; not a setting) | intentional |
| Evaluation | on the files you supply | always on the held-back **test** split (5.6.0); table shows N, RMSE, R², ⟨sigma_total⟩, coverage_68, with the rest under Show details | intentional |
| Photo-z metrics | sigma_RMS, sigma_68, outlier fraction | same three, plus MAE, RMSE, R2, coverage_68 | same, extended |
| Gaussian vs point check | none | optional health check (Evaluate > Advanced) trains both and compares them on the validation split | new |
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
   set is always held back. How each split is used:

   | Split | Used for |
   |---|---|
   | train | weight updates and the scaling |
   | validation | best epoch, early stopping, the scheduler, ranking compared candidates, the health check |
   | test | only the Evaluate step |

   The **Check the data** summary and correlations use every row; they change
   nothing in the model.
5. **Named columns** instead of a fixed record layout.
6. **R2** is reported using the evaluated split's own mean. Predictive Q2 was
   removed in 5.0.0 (almost identical to R2 for large samples).
7. **Candidate comparison and learning-rate adaptation replace hand tuning.**
   Describe the network compares the candidate networks you list (layouts
   and activations); every candidate uses the starting learning rate by default,
   and comparing several learning rates is an Advanced option, because the
   scheduler adapts the rate during training. Each result is saved as a JSON
   file and reused only when the catalogue, split, inputs, targets, output,
   safeguards and comparison settings match exactly (5.7.0). The comparison
   only ranks networks: the winner is then trained fully in Train.
8. **Gaussian training safeguards** with no C++ counterpart: minimum sigma
   (0.001 scaled), MSE warm-start epochs (0), beta-NLL (0) and gradient
   clipping (5.0). See the [settings reference](../user-guide/settings-reference.md).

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
