# Legacy ANNzPlus C++ vs Python rebuild

## Purpose and scope

The latest feature-branch review and checkpoint continuation behaviour are recorded in the [22 November 2026 checkpoint](../checkpoints/2026-11-22-deep-code-review.md).

This document distinguishes behaviour reproduced from the original [ANNzPlus C++ repository](https://github.com/imdadmpt/ANNzPlus) from Python implementation choices and work that still needs scientific validation. "Implemented" means the feature exists in the Python app; it does not automatically mean bit-for-bit or scientifically identical output.

## At-a-glance comparison

| Area | Legacy C++ ANNzPlus | Current Python app |
|---|---|---|
| Interface | Command-line / parameter-file workflow | Streamlit graphical interface |
| Catalogue format | Whitespace-delimited records and parameter files | CSV/TSV with named columns |
| Data loading | Legacy file-reading workflow | Chunked catalogue scanning and prediction |
| Network | Fully connected feed-forward network with biases and linear outputs | PyTorch fully connected network with biases and linear outputs |
| Hidden activations | Tanh, Sigmoid, Leaky ReLU, ReLU, Mish, Softplus and SiLU, implemented in activation-specific source directories | Same seven activation choices; each hidden layer can have its own activation |
| Architecture selection | User configures and compares network settings through legacy workflow | User describes layer widths; optimisation tests selected activation combinations while keeping the described topology fixed |
| Optimisation | C++ variable-metric vmmin-style optimiser | Adam mini-batch training only. The Python vmmin port was removed in 5.0.0 by decision (available at git tag `v2.0.0`) |
| Network output | One value per target, trained on squared error | Gaussian (mean + learned width, Gaussian NLL) by default; point output (MSE) kept as a baseline |
| Normalisation | Legacy training code calculates normalisation using training and validation data | Scaling statistics are fitted on training rows only to avoid validation leakage |
| Data splits | Legacy training and validation files; test workflow is separate | Deterministic train/validation/test split |
| Validation/model selection | Validation RMS is used to select saved network state | Validation loss ranks candidate configurations and checkpoints; Adam can use patience-based early stopping |
| Weight decay | Included in legacy vmmin objective and periodically updated by legacy procedure | Not used: Adam training has no weight-decay term |
| Committee prediction | Averages predictions from multiple trained networks | Independently trains committee members and averages their predictions |
| Committee scatter | Legacy sample-variance correction; zero for one or two members | Implements the same correction |
| Input measurement errors | Input rows include measurement-error values; used by test/committee uncertainty calculation, not as extra network inputs | User maps named error columns at prediction time; errors are not added to network inputs |
| Error propagation | Uses network Jacobians and committee rules | Uses PyTorch Jacobians and propagates independent errors in quadrature; committee path follows legacy equations |
| Evaluation | Legacy photo-z outputs and metrics | MAE, RMSE, R-squared, predictive Q-squared and recognised photo-z metrics |
| Modern committee | Not available | Python-only deep ensemble of Gaussian (mean + learned width) networks trained with Gaussian NLL using Adam; reports sigma_model, sigma_learned, sigma_input (Jacobian or Monte Carlo), sigma_total and 68% coverage. See [UNCERTAINTY.md](UNCERTAINTY.md) |
| Model persistence | Legacy network state/weight files | Model bundles and project ZIPs preserve best-validation weights, matching Adam state, architecture, scaling, settings, full run history and a monotonic continuation counter |

## Optimiser in the Python app

Adam is the only optimiser (since 5.0.0).

- Uses PyTorch Adam with mini-batch updates and a user-configurable learning rate.
- The app automatically selects CUDA when available and otherwise uses CPU.
- Adam is not a reproduction of the legacy C++ optimiser. Reproducing the C++ optimiser is no longer a goal of this project.

### Removal of the legacy vmmin port

Versions 2.0.0 to 4.0.0 contained a Python port of the legacy variable-metric
(vmmin) optimiser, with its dense inverse-Hessian update, line search,
reset/convergence rules and periodic weight-decay update. The research team
decided to use Adam only, and the port was removed in 5.0.0. It remains
available at git tag `v2.0.0` (`src/annz_rebuilt/legacy_vmmin.py` and
`vmmin_training.py`) for anyone who needs to reproduce the old behaviour.

### Gaussian default and point baseline

Gaussian networks (mean + learned width) are the default. They are trained
with the Gaussian negative log-likelihood and have safeguards: a minimum sigma,
an optional MSE warm-start, optional beta-NLL and gradient clipping. Point
networks (one value per target, MSE) are kept as a baseline: the health check
(`compare_point_and_gaussian`, or **Run health check** in step 7 of the web
app) trains both on the same split and seed and warns if the Gaussian
predicts clearly worse or its 68% coverage is far from 0.68.

## Important scientific differences and limitations

1. **Normalisation:** Python fits scaling on training rows only. Legacy C++ uses training plus validation data when calculating normalisation. This can change predictions even when architecture and weights otherwise match.
2. **Initialisation and numerical execution:** Python and C++ initial weight generation, tensor operations and floating-point execution are not yet demonstrated to match exactly.
3. **Input representation:** Python uses named CSV/TSV columns and explicit mappings from each input to its 1-sigma error column. The legacy format uses a fixed record layout containing inputs, input errors and optional targets.
4. **Uncertainty assumptions:** Python's input-error propagation assumes independent input errors. Correlated measurement errors would require a covariance matrix. Single-network Jacobian propagation is a first-order extension; the committee equations follow the legacy implementation.
5. **Data splitting:** Python currently uses deterministic random splitting, not survey-field/object grouping or a redshift-stratified strategy. The best scientific split depends on the generalisation question.
6. **Metrics:** Python reports predictive Q-squared using the training-target mean as the reference denominator. Its R-squared uses the evaluated split's own mean. Predictive Q-squared is not LOOCV Q-squared and is not Pearson correlation squared.
7. **Parity evidence:** Passing software tests confirms code paths and regression behaviour, not scientific equivalence. Matched C++/Python fixtures and catalogue-level comparisons are still required.

## What is already implemented

- Chunked CSV/TSV analysis and prediction.
- Automatic CUDA/CPU selection.
- Configurable fully connected architectures and per-hidden-layer activations.
- Adam training with Gaussian (default) and point (baseline) outputs, Gaussian-training safeguards and a point-versus-Gaussian health check.
- Activation-combination search with the described hidden-layer count and widths held fixed.
- Train/validation/test workflow, metrics and model evaluation.
- Committee training, mean prediction and legacy committee-scatter calculation.
- Named input-error mapping and Jacobian-based uncertainty propagation.
- Model bundles and project ZIP persistence.

## Remaining parity work

- Build controlled input/output fixtures from the compiled C++ implementation for every activation and compare forward values and derivatives.
- Match or explicitly quantify normalisation and initialisation differences.
- Compare committee predictions, committee scatter and propagated input uncertainties against C++ fixtures.
- Run matched real catalogues and report prediction residuals and uncertainty differences.
- Document any intentional Python-only behaviour separately from legacy-compatible behaviour.

## Primary reference

- [ANNzPlus C++ source repository](https://github.com/imdadmpt/ANNzPlus)
- Detailed implementation/parity notes: [ANNZPLUS_PARITY.md](ANNZPLUS_PARITY.md)
