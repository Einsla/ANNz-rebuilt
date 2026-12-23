# Methodology

How ANNzPlus Python turns a catalogue into predictions with uncertainties:
the statistical model, the network, the training procedure, the committee, the
error propagation and the evaluation. It is written for researchers who want
to understand, check or cite the method. It describes version 5.9.0, with the
defaults of the web app.

New to machine learning? Start with the [ML guide](../learn/ml-guide.md).
Every setting and its limits are in the
[settings reference](../user-guide/settings-reference.md).

**Contents:**
[1 Summary](#1-summary) ·
[2 Problem](#2-the-problem) ·
[3 Data](#3-data-preparation) ·
[4 Network](#4-network-architecture) ·
[5 Training](#5-training) ·
[6 Choosing a network](#6-choosing-a-network) ·
[7 Committee](#7-the-committee) ·
[8 Input errors](#8-propagating-input-errors) ·
[9 Total uncertainty](#9-total-uncertainty) ·
[10 Evaluation](#10-evaluation) ·
[11 Worked example](#11-worked-example) ·
[12 Assumptions and limits](#12-assumptions-and-limits) ·
[13 Reproducibility](#13-reproducibility) ·
[14 Code map](#14-where-each-step-is-in-the-code) ·
[References](#references)

## 1. Summary

The app fits a small fully connected neural network that maps inputs which are
cheap to measure (for example magnitudes in three bands) to a target which is
not (for example log velocity dispersion or redshift). By default each network
predicts a Gaussian for every galaxy, a mean and a width. Five such networks,
started from different random weights, form a committee. Their average is the
prediction, and three separate uncertainty terms are reported with it.

```mermaid
flowchart TD
    A[Catalogue: inputs, targets, 1-sigma input errors] --> B[Row filters, unusable rows dropped]
    B --> C[Split: training / validation / test]
    C --> D[Scaling fitted on training rows only]
    D --> E[Optional: compare candidate networks on validation loss]
    E --> F[Train 5 Gaussian networks with Adam, different starting weights]
    F --> G[Keep each network's best validation epoch]
    G --> H[Average the members: prediction, sigma_model, sigma_learned]
    H --> I[Propagate input errors: sigma_input]
    I --> J[sigma_total and 68% interval]
    J --> K[Evaluate once on the test rows]
    J --> L[Predict new galaxies]
```

| Component | Default choice |
|---|---|
| Network | fully connected, one hidden layer of 10 neurons, tanh, linear output |
| Output | Gaussian: mean and width per target |
| Loss | Gaussian negative log-likelihood |
| Optimiser | Adam, starting learning rate 0.001, mini-batches of 512 |
| Learning-rate schedule | halved when the validation loss stops improving |
| Regularisation | early stopping; no weight decay or dropout |
| Committee | 5 networks, same data, different starting weights (deep ensemble) |
| Input-error propagation | first order, through the network's Jacobian; Monte Carlo optional |

## 2. The problem

For galaxy $n$ we have inputs $x_n$ (with optional $1\sigma$ measurement
errors $\epsilon_n$) and, in the training catalogue, targets $y_n$. The network
with weights $\theta$ models the distribution of each target given the inputs
as a Gaussian:

```math
p(y \mid x, \theta) = \mathcal{N}\big(y;\ \mu_\theta(x),\ \sigma_\theta^2(x)\big)
```

The width depends on $x$, so the predicted scatter can differ from one galaxy
to the next. This is mean-variance estimation, or heteroscedastic regression
(Nix & Weigend 1994). With several targets, each gets its own mean and width.
They share the hidden layers, but no covariance between targets is modelled.

A **point** output, one value per target, is also available. It is the baseline
for comparison and the member type of the legacy committee.

## 3. Data preparation

**Usable rows.** A row is used only if every selected input and target is a
finite number and it passes every row filter (a minimum and/or maximum on any
column). Nothing is imputed. A placeholder such as `-9999` is a finite number,
so it must be removed with a filter.

**Splitting.** Rows go to training, validation or test (70/15/15) in one of two
ways, both fixed by a seed (42):

- **Random:** each row is assigned by an independent uniform draw, so the
  actual fractions vary slightly around the requested ones.
- **Stratified:** usable rows are sorted by one chosen column and cut into small
  blocks (20 rows for 70/15/15). Each block is dealt 14/3/3 in random order, so
  all three sets cover the same range of that column.

| Set | Used for |
|---|---|
| Training | scaling and weight updates |
| Validation | best epoch, early stopping, learning-rate schedule, ranking candidate networks, health check |
| Test | the final evaluation only |

The app also shows each variable's mean in the three sets, and the largest gap
between them in units of the training standard deviation.

**Scaling.** Inputs and targets are standardised with the mean and sample
standard deviation of the **training rows only**, so nothing leaks from the
validation or test rows:

```math
\tilde{x}_i = \frac{x_i - \bar{x}_i^{\,\mathrm{train}}}{s_i^{\mathrm{train}}}
```

Training happens in scaled units. Results are converted back to the original
units before they are reported.

## 4. Network architecture

With $h_0 = \tilde{x}$, hidden layer $l$ computes

```math
h_l = f_l\,(W_l\, h_{l-1} + b_l)
```

and a final linear layer gives the outputs. There are no skip connections,
normalisation layers or dropout. The number of layers and neurons is chosen by
the user, and each layer can have its own activation $f_l$: tanh (default),
ReLU, leaky ReLU (slope 0.01), sigmoid, SiLU, Mish or softplus.

For each target, a Gaussian network has two raw outputs, $a$ and $c$:

```math
\mu = a, \qquad \sigma = \ln(1 + e^{c}) + \sigma_{\mathrm{floor}}
```

The softplus keeps the width positive. The floor, 0.001 in scaled units, stops
it collapsing to zero, where the loss would diverge.

The default network with three inputs and one target has 62 free parameters:
$(3+1)\times 10$ in the hidden layer and $(10+1)\times 2$ in the output layer.

Input errors are never given to the network as extra inputs. They are used only
in [section 8](#8-propagating-input-errors) and, if chosen, as
[training noise](#training-with-input-noise-optional).

## 5. Training

**Loss.** Gaussian networks minimise the negative log-likelihood, averaged over
rows and targets, with the constant omitted:

```math
\mathcal{L} = \left\langle \tfrac{1}{2}\left[\ln \sigma^2 + \frac{(y-\mu)^2}{\sigma^2}\right] \right\rangle
```

The second term penalises errors relative to the claimed width, and the first
penalises claiming a large width everywhere. Point networks minimise the mean
squared error.

**Optimiser.** Adam (Kingma & Ba 2015) with PyTorch's default momentum settings
and layer initialisation. Rows are reshuffled every epoch within each block of
50,000 catalogue rows.

**Learning-rate schedule.** `ReduceLROnPlateau` multiplies the rate by 0.5 once
the validation loss has gone more than 10 epochs without improving, down to a
minimum of $10^{-6}$.

**Stopping and selection.** After every epoch the loss is computed on the
validation set. Training stops after 30 epochs without a new best, or at 2000
epochs. The weights kept are those of the **best validation epoch**, not the
last one. This is the only protection against overfitting besides the small
network size.

**Safeguards for Gaussian training:**

| Safeguard | Default | Purpose |
|---|---|---|
| Width floor | 0.001 (scaled) | keeps the loss finite |
| Gradient-norm clipping | 5.0 | limits very large early updates caused by the $1/\sigma^2$ term |
| MSE warm-start | off | fits only the mean for the first epochs; these are never selected |
| β-NLL (Seitzer et al. 2022) | off | weights each term by $\sigma^{2\beta}$, treated as a constant in the gradient, so that a large width cannot hide a poor mean |

Validation always uses the ordinary likelihood, whatever β is.

### Training with input noise (optional)

Gaussian networks can be trained on inputs perturbed by
$\mathcal{N}(0, \epsilon^2)$, redrawn every epoch, using the catalogue's error
columns. This teaches the network the response averaged over the measurement
errors. The catalogue inputs already contain one realisation of those errors,
so this adds a second one on top. Validation inputs are not perturbed.

## 6. Choosing a network

The user can list up to 24 candidate networks (layouts, activations and,
optionally, learning rates). Each is trained once for at most 80 epochs, with
early stopping after 10 and a constant learning rate. The lowest validation
loss wins, and the winner is then trained in full from the beginning.

Each candidate is trained from a single random start, so a small difference in
validation loss may not be meaningful.

## 7. The committee

A committee of $M$ Gaussian networks (default 5) is a deep ensemble
(Lakshminarayanan et al. 2017). All members see the same training rows in the
same order. They differ in their random starting weights and, if input noise is
on, in their noise draws. For each galaxy:

```math
\hat{y} = \frac{1}{M}\sum_m \mu_m, \qquad
\sigma_{\mathrm{model}}^2 = \frac{1}{M}\sum_m (\mu_m - \hat{y})^2, \qquad
\sigma_{\mathrm{learned}}^2 = \frac{1}{M}\sum_m \sigma_m^2
```

- $\sigma_{\mathrm{model}}$ is the disagreement between networks: the
  **epistemic** part, which more training data can reduce.
- $\sigma_{\mathrm{learned}}$ is the typical predicted width: the **aleatoric**
  part, the scatter of the target that the inputs do not explain. It includes
  intrinsic scatter and measurement error in the target.

The sum $\sigma_{\mathrm{model}}^2 + \sigma_{\mathrm{learned}}^2$ is exactly the
variance of the equal-weight mixture of the $M$ Gaussians.

Two points on interpretation. Because members share their training rows,
$\sigma_{\mathrm{model}}$ measures sensitivity to the starting weights, not to
which galaxies happened to be in the sample. And because it divides by $M$
rather than $M-1$, it is slightly low for small committees: by a factor of
about 0.89 for $M=5$ compared with the usual sample estimate.

**Legacy committee.** With the point output, the original ANNzPlus rules apply:
the scatter uses the $M/(M-1)$ correction and is set to zero for one or two
members. There is no learned width. See
[differences from legacy ANNzPlus](../legacy/differences.md).

## 8. Propagating input errors

$\sigma_{\mathrm{input}}$ is the scatter in the prediction caused by the
measurement errors $\epsilon_i$ of the inputs. The errors are assumed to be
Gaussian and independent. Two methods are available.

**Jacobian (default).** First-order propagation, using the exact derivatives of
each network from automatic differentiation, averaged over the committee:

```math
\sigma_{\mathrm{input}}^2 = \sum_i \left( \frac{1}{M}\sum_m \frac{\partial \mu_m}{\partial x_i}\ \epsilon_i \right)^2
```

This is the rule used by the C++ ANNzPlus. It is fast, and accurate when the
network is close to linear over the size of the errors.

**Monte Carlo.** Each galaxy is copied $K$ times (default 100) with its inputs
perturbed by $\mathcal{N}(0, \epsilon^2)$. $\sigma_{\mathrm{input}}$ is the
sample standard deviation of the $K$ committee means. This includes the
curvature of the network, but costs about $K$ times more. With 100 draws, the
estimate itself has a statistical uncertainty of about 7%.

If no error columns are mapped, $\sigma_{\mathrm{input}}$ is zero. A missing or
negative error counts as zero in training and evaluation, but the row is
skipped when predicting a new catalogue.

## 9. Total uncertainty

```math
\sigma_{\mathrm{total}}^2 = \sigma_{\mathrm{input}}^2 + \sigma_{\mathrm{model}}^2 + \sigma_{\mathrm{learned}}^2
```

The reported 68% interval is $\hat{y} \pm \sigma_{\mathrm{total}}$, which treats
the total as Gaussian.

**Double counting.** Scatter caused by input errors widens the relation the
network sees, so part of it ends up in $\sigma_{\mathrm{learned}}$. For a model
trained with input noise, the app therefore leaves $\sigma_{\mathrm{input}}$ out
of the total automatically, and still reports it in its own column. For a model
trained without added noise it is included. The training inputs are themselves
measured values, so the total can then be somewhat too large. Coverage on the
test set ([section 10](#10-evaluation)) is the check.

More detail is in [prediction uncertainty](../user-guide/uncertainty.md).

## 10. Evaluation

These are computed on the test rows, in the target's original units:

| Metric | Definition |
|---|---|
| MAE | $\langle \lvert\hat{y}-y\rvert \rangle$ |
| RMSE | $\sqrt{\langle(\hat{y}-y)^2\rangle}$ |
| $R^2$ | $1 - \sum(\hat{y}-y)^2 / \sum(y-\bar{y})^2$, with $\bar{y}$ the test-set mean |
| `coverage_68` | fraction of galaxies with $\lvert\hat{y}-y\rvert \le \sigma_{\mathrm{total}}$; about 0.68 if the uncertainties have the right size |

On $N$ test galaxies, `coverage_68` has a sampling uncertainty of about
$\sqrt{0.68 \times 0.32 / N}$, which is 0.02 for 500 galaxies.

For a **single point network** with a redshift target (a column named `z`,
`redshift`, `zspec` or similar), three photo-z metrics are added, using
$\delta_z = (z_{\mathrm{phot}} - z_{\mathrm{spec}})/(1+z_{\mathrm{spec}})$:
$\sigma_{\mathrm{RMS}}$, $\sigma_{68}$ (half the width of the central 68%) and
the percentage of outliers with $\lvert\delta_z\rvert \ge 0.15$.

**Health check (optional).** A point and a Gaussian network of the same shape
are trained from the same seed and compared on the validation set. A warning
appears if the Gaussian RMSE is more than 10% worse, or if the fraction of
galaxies within $\pm\sigma_{\mathrm{learned}}$ is outside 0.60 to 0.76.

## 11. Worked example

`examples/sample_catalogue.csv` holds 3,000 **synthetic** galaxies whose
`logsigma` was generated from `g`, `r` and `i` with a random scatter of 0.035.
That scatter is the best RMSE any method could be expected to reach. With the
defaults above and the three error columns mapped (split: 2,097 / 443 / 460
rows), the test set gives:

| | Result |
|---|---|
| RMSE | 0.0352 |
| $R^2$ | 0.877 |
| Mean $\sigma_{\mathrm{learned}}$ | 0.0356 |
| Mean $\sigma_{\mathrm{input}}$, Jacobian | 0.0086 |
| Mean $\sigma_{\mathrm{input}}$, Monte Carlo | 0.0087 |
| Mean $\sigma_{\mathrm{model}}$ | 0.0017 |
| Mean $\sigma_{\mathrm{total}}$ | 0.0368 |
| `coverage_68` | 0.711 (sampling uncertainty 0.022) |

The method recovers the scatter that was put in, the two propagation methods
agree, and the networks hardly disagree because the relation is simple and well
sampled. Without $\sigma_{\mathrm{input}}$ in the total, coverage is 0.696.

These numbers were obtained on a CPU with PyTorch 2.9.1. Small differences are
expected elsewhere. The example shows that the method works as intended on
simple data; it says nothing about performance on real galaxies.

## 12. Assumptions and limits

- **One peak per target.** The output is a single Gaussian. If the same inputs
  are compatible with two different answers, as in a colour-redshift
  degeneracy, the prediction falls between them with a large width. A
  mixture-density output (Bishop 1994), which can represent several peaks, is
  planned but is **not part of the version described here**.
- **Representative training data.** Predictions are reliable only for galaxies
  like those in the training set. The app does not flag inputs outside the
  training range, and row filters used in training are not applied to a new
  catalogue. $\sigma_{\mathrm{model}}$ often grows away from the training
  data, but this is not guaranteed.
- **Independent input errors.** Correlations between bands, for example from
  shared calibration, are ignored.
- **Errors in the target** are not used. They are absorbed into
  $\sigma_{\mathrm{learned}}$.
- **Every row counts equally.** There are no weights to correct for survey
  selection.
- **Global calibration only.** `coverage_68` is one number for the whole test
  set. It can look right while the uncertainties are too small for some galaxies
  and too large for others. Binned coverage, PIT and CRPS are not implemented.
- **One split.** There is no cross-validation. Repeat with other seeds to see
  how much a result depends on the split.
- **Not compared with C++.** Predictions have not been checked against the C++
  ANNzPlus on the same catalogue.

## 13. Reproducibility

- One seed (42) fixes the split, the shuffling and the starting weights. Member
  $m = 0, 1, \dots$ starts from seed $42 + 104729 \times m$.
- The split depends on the order of the rows, so keep the file unchanged. A
  project ZIP records the catalogue's SHA-256 fingerprint and refuses a
  different file.
- Results on a CPU and a GPU, or with different PyTorch versions, can differ
  slightly.

When reporting a result, give the app version, the inputs and target, any row
filters, the split and seed, the network layout and activations, the committee
size, the propagation method, whether input noise was used, and the test
metrics with the number of test galaxies.

## 14. Where each step is in the code

All files are in `src/annz_rebuilt/`. The web app adds no calculations of its
own to these steps. How the app itself is built is in
[Architecture](../development/architecture.md).

| Step | File | Function |
|---|---|---|
| Split and scaling | `data_preparation.py` | `fit_data_preparation`, `stratified_labels`, `iter_prepared_batches` |
| Network and output | `neural_network.py` | `build_network`, `split_output` |
| Loss and training | `neural_network.py` | `_gaussian_nll`, `train_model`, `_train_adam` |
| Candidate comparison | `optimisation.py` | `run_candidate_search` |
| Committee | `committee.py` | `train_committee`, `combine_modern_committee` |
| Input errors | `committee.py` | `_predict_modern` (Jacobian), `_monte_carlo_sigma_input` |
| Total uncertainty | `committee.py` | `total_uncertainty` |
| Evaluation | `committee.py`, `neural_network.py` | `evaluate_modern_committee`, `evaluate_committee`, `evaluate_model` |
| Health check | `baseline.py` | `compare_point_and_gaussian` |

## References

- Bishop, C. M. (1994). [Mixture Density Networks](https://publications.aston.ac.uk/id/eprint/373). Technical report, Aston University.
- Collister, A. A. & Lahav, O. (2004). [ANNz: Estimating Photometric Redshifts Using Artificial Neural Networks](https://arxiv.org/abs/astro-ph/0311058). PASP 116, 345.
- Kingma, D. P. & Ba, J. (2015). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). ICLR.
- Lakshminarayanan, B., Pritzel, A. & Blundell, C. (2017). [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://arxiv.org/abs/1612.01474). NeurIPS.
- Mahmud Pathi, I. et al. (2025). [ANNZ+: an enhanced photometric redshift estimation algorithm with applications on the PAU Survey](https://arxiv.org/abs/2409.09981). JCAP 01, 097.
- Nix, D. A. & Weigend, A. S. (1994). [Estimating the mean and variance of the target probability distribution](https://doi.org/10.1109/ICNN.1994.374138). IEEE ICNN.
- Seitzer, M. et al. (2022). [On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks](https://arxiv.org/abs/2203.09168). ICLR.
