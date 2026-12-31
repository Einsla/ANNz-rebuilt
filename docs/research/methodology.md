# Methodology

How ANNzPlus Python turns a catalogue into predictions with uncertainties:
the statistical model, the network, the training procedure, the committee, the
error propagation and the evaluation. It is written for researchers who want
to understand, check or cite the method. It describes version 5.13.0, with the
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
[10 Mixture output](#10-mixture-output-several-peaks) ·
[11 Evaluation](#11-evaluation) ·
[12 Worked examples](#12-worked-examples) ·
[13 Assumptions and limits](#13-assumptions-and-limits) ·
[14 Reproducibility](#14-reproducibility) ·
[15 Code map](#15-where-each-step-is-in-the-code) ·
[References](#references)

## 1. Summary

The app fits a small fully connected neural network that maps inputs which are
cheap to measure (for example magnitudes in three bands) to a target which is
not (for example log velocity dispersion or redshift). By default each network
predicts a Gaussian for every galaxy, a mean and a width. Five such networks,
started from different random weights, form a committee. Their average is the
prediction, and three separate uncertainty terms are reported with it.

Where the same inputs can belong to galaxies with different targets, a
[mixture output](#10-mixture-output-several-peaks) can be chosen instead. It can
predict several separate values, each with its own probability.

```mermaid
flowchart TD
    A["Catalogue: inputs, targets, 1-sigma input errors"] --> B["Row filters, unusable rows dropped"]
    B --> C["Split: training / validation / test"]
    C --> D["Scaling fitted on training rows only"]
    D --> O{"Which output?"}
    O -->|"Gaussian (default): one answer per galaxy"| G1["Train 5 networks, each predicting a mean and a width"]
    O -->|"Mixture: several possible answers"| M1["Train 5 networks, each predicting 3 weighted Gaussians"]
    G1 --> G2["Average the members: prediction, sigma_model, sigma_learned"]
    G2 --> G3["Propagate input errors: sigma_input"]
    G3 --> G4["Prediction +/- sigma_total (68% interval)"]
    M1 --> M2["Widen each Gaussian by the input errors"]
    M2 --> M3["Pool all 15 Gaussians into one probability density (PDF), no averaging"]
    M3 --> M4["Read off the peaks: position, probability and width of each"]
    M3 --> M5["Save the PDF of each new galaxy; draw it as a graph"]
    G4 --> K["Evaluate on the test rows"]
    M4 --> K
    K --> L["Predict new galaxies"]
```

Both paths train in the same way: Adam, different starting weights for each
network, and the best validation epoch kept. Before training, candidate networks
can be compared on validation loss ([section 6](#6-choosing-a-network)). The
mixture path is explained in [section 10](#10-mixture-output-several-peaks).

| Component | Default choice |
|---|---|
| Network | fully connected, one hidden layer of 10 neurons, tanh, linear output |
| Output | Gaussian: mean and width per target; mixture of several Gaussians optional |
| Loss | Gaussian negative log-likelihood |
| Optimiser | Adam, starting learning rate 0.001, mini-batches of 512 |
| Learning-rate schedule | halved when the validation loss stops improving |
| Regularisation | early stopping, counted from the minimum learning rate; no weight decay or dropout |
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

Two other outputs are available. A **mixture** of Gaussians can describe several
separate answers ([section 10](#10-mixture-output-several-peaks)). A **point**
output, one value per target, is the baseline for comparison and the member type
of the legacy committee. Sections 4 to 9 describe the default Gaussian output
unless they say otherwise.

## 3. Data preparation

**Usable rows.** A row is used only if every selected input and target is a
finite number and it passes every row filter (a minimum and/or maximum on any
column). Nothing is imputed. A placeholder such as `-9999` is a finite number,
so it must be removed with a filter.

**Splitting.** Rows go to training, validation or test (70/15/15) in one of two
ways, both fixed by a seed (42):

- **Random:** the usable rows are shuffled and cut at the requested fractions,
  so every set is within one row of its share. Up to version 5.12.1 each row was
  assigned by an independent uniform draw, so the actual fractions varied
  slightly around the requested ones; splits saved then are kept as they were.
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
minimum of $10^{-6}$. An improvement here is a drop of more than $10^{-8}$ below
the best loss, so nearly any drop counts. Up to version 5.13.0 it was 0.01% of the
size of the best loss, which up to 5.12.1 went wrong for negative losses
([bug 8](../history/bug-fix-log.md#8-learning-rate-stayed-high-with-a-negative-loss)).

**Stopping and selection.** After every epoch the loss is computed on the
validation set. Once the learning rate is at its minimum, training stops after 30
epochs in which the loss has not dropped by at least $10^{-8}$ in total; it always
stops at 9999 epochs. Up to version 5.13.0 these were 0.0001 and 2000 epochs, and
the 30 epochs were counted from the start, so a network could stop before its rate reached the minimum. The weights kept are those of the **best validation epoch**, not the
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

The web app does not use this; it is an option of the Python library. Gaussian
and mixture networks can be trained on inputs perturbed by
$\mathcal{N}(0, \epsilon^2)$, redrawn every epoch, using the catalogue's error
columns. This teaches the network the response averaged over the measurement
errors. The catalogue inputs already contain one realisation of those errors,
so this adds a second one on top. Validation inputs are not perturbed.

## 6. Choosing a network

The user can list up to 24 candidate networks (layouts, activations and,
optionally, learning rates). Each is trained once for at most 2000 epochs, with
early stopping after 30 and a constant learning rate. The lowest validation
loss wins, and the winner is then trained in full from the beginning.

Each candidate is trained from a single random start, so a small difference in
validation loss may not be meaningful.

## 7. The committee

A committee of $M$ Gaussian networks (default 5) is a deep ensemble
(Lakshminarayanan et al. 2017). All members see the same training rows in the
same order. They differ in their random starting weights and, if input noise is
on, in their noise draws. They are computed at the same time for speed, but each
has its own gradients, optimiser state, learning rate and early stopping, so no
network influences another. For each galaxy:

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
test set ([section 11](#11-evaluation)) is the check.

More detail is in [prediction uncertainty](../user-guide/uncertainty.md).

## 10. Mixture output: several peaks

A single Gaussian has one peak. If galaxies with the same inputs can have two
quite different targets, minimising the loss of [section 5](#5-training) puts the
mean between them, where there may be no galaxies at all. More members do not
help, because every member does the same. The mixture output replaces the
Gaussian by a mixture density network (Bishop 1994).

**Model.** Each network predicts $K$ Gaussians per target (default 3, from 2 to
10), with weights that are positive and add up to 1 (a softmax):

```math
p(y \mid x, \theta) = \sum_{k=1}^{K} w_k\ \mathcal{N}\big(y;\ \mu_k,\ \sigma_k^2\big), \qquad \sum_k w_k = 1
```

Weights, means and widths all depend on $x$. The widths use the same softplus
and floor as before. With three inputs and one target, the default network has
139 parameters instead of 62.

**Training.** The loss is the negative log-likelihood of the mixture, with the
same constant omitted as in the Gaussian loss:

```math
\mathcal{L} = \left\langle -\ln \sum_k \frac{w_k}{\sigma_k} \exp\left[-\frac{(y-\mu_k)^2}{2\sigma_k^2}\right] \right\rangle
```

The **validation losses of the two outputs are therefore directly comparable**,
which is the fair way to choose between them. The offsets of the $K$ means start
evenly spread from $-1$ to $1$ in scaled units, because Gaussians that start
together tend to stay together. β-NLL is not used. Everything else in training
is as in [section 5](#5-training).

**Committee.** The Gaussians of all $M$ members are pooled into one density in
which each member counts equally:

```math
p(y \mid x) = \frac{1}{M}\sum_{m}\sum_k w_{mk}\ \mathcal{N}\big(y;\ \mu_{mk},\ \sigma_{mk}^2 + \sigma_{\mathrm{input},mk}^2\big)
```

**Input errors** widen each Gaussian by the scatter they cause in its own mean,
found with the Jacobian or Monte Carlo as in
[section 8](#8-propagating-input-errors). Here the propagation is done per
Gaussian and not on the committee average. The weights are not changed, so errors
large enough to move a galaxy between a one-answer and a two-answer region are
only partly described. As in [section 9](#9-total-uncertainty), the widening is
left out for models trained with input noise.

A worked example with a graph is in
[Reading and redrawing a PDF](#reading-and-redrawing-a-pdf).

**Peaks.** The pooled density is cut at the dips between its peaks. Each piece
gives a centre (its mean), a width (its standard deviation) and a probability
(its area). Two bumps count as one peak if the dip between them stays above 80%
of the lower bump. Peaks with less than 5% of the probability are not reported,
and at most three are written. The 80% and 5% limits are practical choices, not
derived ones.

| Quantity | Meaning for the mixture output |
|---|---|
| Prediction | centre of the **most probable** peak |
| Mean | mean of the whole density; can lie between peaks |
| 68% interval | 16th to 84th percentile of the density; with two peaks it includes the gap |
| $\sigma_{\mathrm{model}}$ | standard deviation of the members' means |
| $\sigma_{\mathrm{learned}}$ | root mean square of the members' widths, including the distance between a member's own peaks |
| $\sigma_{\mathrm{input}}$ | weighted root mean square of $\sigma_{\mathrm{input},mk}$ |
| $\sigma_{\mathrm{total}}$ | standard deviation of the whole density; for one peak use that peak's width |

The three terms still add in quadrature to $\sigma_{\mathrm{total}}$, exactly.
For a galaxy with two peaks, though, $\sigma_{\mathrm{total}}$ mostly measures the
distance between them and is not an error bar on the prediction.

**Extra scores on the test set:** the percentage of galaxies with more than one
peak, the RMSE of the mean, and the negative log-likelihood (NLL) of the whole
density, in original units and with the constant included. The NLL is also given
for a single Gaussian with the same mean and $\sigma_{\mathrm{total}}$. If the two
are close, the extra peaks add little.

**What the app shows.** The density can be seen in three places:

- **Evaluate** draws the predicted density as a curve for the first four test
  objects, in catalogue order, that have more than one peak. A dashed line marks
  the true value, and the position, width and probability of each peak are
  listed underneath. If no object has several peaks, no curve is drawn.
- **Predict** says how many objects have more than one peak and draws the first four
  of them, or the first four objects if none has several peaks. The density of any
  other object can be drawn by its catalogue row. The prediction file gives, for
  every galaxy, the mean, the number of peaks, and the position, probability and
  width of up to three peaks.
- **The PDF graph viewer**, a separate page, draws any galaxy from the saved file
  described next. It needs no trained model, can show the separate Gaussians, and
  can put up to 40 galaxies in one graph
  ([how to use it](../user-guide/web-app.md#pdf-graph-viewer)).

**The full density is saved too.** By default, Predict writes a second file,
`pdf_<time>.csv`, with the weight, mean and width of every pooled Gaussian of every
galaxy, to seven significant digits. With $J = M \times K$ Gaussians (15 with the
defaults) in the target's units, the PDF is

```math
p(y \mid x) = \sum_{j=1}^{J} w_j\ \mathcal{N}\big(y;\ \mu_j,\ \sigma_j^2\big)
```

The weights already include the $1/M$, and the widths already include the input
errors where they are counted.

### Reading and redrawing a PDF

PDF here means *probability density function*: a curve that is high where the true
value is likely. The area under it between two values is the probability that the
true value lies between them, and the whole area is 1. The height itself is not a
probability and can be larger than 1.

**One graph is one galaxy.** It is not one network. All the networks of the
committee look at the same galaxy, and their answers are added into a single curve.
A catalogue of 1,000 galaxies gives 1,000 PDFs, whatever the number of networks.

The figure shows one galaxy: the synthetic object at $x = 0.5$ from the
[two-answer example](#two-answers-per-galaxy), where the truth is 1.5 with
probability 0.7 or −1.5 with probability 0.3.

![Top: 15 Gaussians from five networks, grouped near -1.5 and 1.5. Bottom: their sum, one curve with two peaks](images/pooled-pdf.png)

*Top: every Gaussian on its own. Bottom: their sum, on a different vertical scale.*

**How 5 networks × 3 Gaussians become one curve:**

1. Each network predicts 3 Gaussians for this galaxy. Its 3 weights add up to 1.
2. Every weight is divided by 5, so that each network counts equally. The 15
   weights together now add up to 1.
3. At every value of $y$, the heights of the 15 weighted Gaussians are added.

The means are not averaged. An average would land between the two answers, at 0.56
here, where the true value is almost certainly not.

**Why 3 Gaussians do not mean 3 peaks.** Three is only the number of building
blocks each network may use. Gaussians that lie on top of each other merge into one
peak, and Gaussians with almost no weight cannot be seen. These are the three from
network 1, as saved in the file:

| | Weight | Mean | Sigma | What it does |
|---|---|---|---|---|
| Gaussian 1 | 0.064 | −1.499 | 0.085 | the peak near −1.5 |
| Gaussian 2 | 0.013 | 1.519 | 0.177 | a small, wider part of the peak near 1.5 |
| Gaussian 3 | 0.122 | 1.496 | 0.082 | most of the peak near 1.5 |

The other four networks do much the same, so 15 Gaussians make 2 peaks. A galaxy
with one clear answer has 15 Gaussians in the file too, usually forming one peak.
Networks that disagree strongly can also produce separate peaks, so check an
unexpected peak with **Show each Gaussian** in the viewer: a peak built by only one
network is weak evidence for a real second answer.

**Redrawing the curve from the file.** One row of `pdf_<time>.csv` is one galaxy,
and `source_row` is its row in the catalogue (an index column chosen in the Predict
step takes its place). The other columns come in threes:
`<target>_weight1`, `<target>_mean1`, `<target>_sigma1`, then the same for
Gaussian 2, and so on. With the defaults, Gaussians 1 to 3 belong to network 1,
4 to 6 to network 2, up to 13 to 15 for network 5.

1. Choose values of $y$ along the horizontal axis, closely spaced compared with the
   smallest sigma.
2. At each $y$, work out the height of every Gaussian:

```math
\text{height}_j(y) = \frac{w_j}{\sigma_j\sqrt{2\pi}}\ \exp\left[-\frac{(y-\mu_j)^2}{2\sigma_j^2}\right]
```

3. Add the heights of all the Gaussians. That sum is the curve.

For the galaxy above at $y = 1.5$, the three Gaussians of network 1 give 0.000,
0.030 and 0.593. All 15 together give 2.98, the height of the right-hand peak. In a
spreadsheet, one height is `=weight*NORM.DIST(y, mean, sigma, FALSE)`. In Python:

```python
import numpy as np
import pandas as pd

row = pd.read_csv("pdf_<time>.csv").set_index("source_row").loc[12]  # one target
w, mu, sigma = row.to_numpy().reshape(-1, 3).T
y = np.linspace((mu - 5 * sigma).min(), (mu + 5 * sigma).max(), 5000)
heights = w * np.exp(-0.5 * ((y[:, None] - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
pdf = heights.sum(axis=1)
```

The app's [`plot_pdf.py`](../user-guide/saved-files.md#full-pdfs-mixture-output)
does this for you, draws the graph, and handles files with several targets.

## 11. Evaluation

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

For the mixture output, MAE, RMSE and $R^2$ use the most probable peak, and
`coverage_68` is the fraction of galaxies between the 16th and 84th percentiles
of the density. Extra scores are listed in
[section 10](#10-mixture-output-several-peaks).

**Health check (optional).** A point and a Gaussian network of the same shape
are trained from the same seed and compared on the validation set. A warning
appears if the Gaussian RMSE is more than 10% worse, or if the fraction of
galaxies within $\pm\sigma_{\mathrm{learned}}$ is outside 0.60 to 0.76.

## 12. Worked examples

### One answer per galaxy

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

### Two answers per galaxy

This test has a known answer. For 3,000 synthetic objects with one input $x$,
uniform from 0 to 1, the target is $1+x$ with probability 0.7 and $-(1+x)$ with
probability 0.3, plus Gaussian scatter of 0.1. For $x = 0.5$ the truth is
therefore two peaks, at 1.5 and $-1.5$. With default settings:

| At $x = 0.5$ | Truth | Gaussian output | Mixture output |
|---|---|---|---|
| Prediction | 1.5 or −1.5 | 0.60 | 1.50 |
| Peak 1: centre, probability, width | 1.5, 0.70, 0.10 | none | 1.50, 0.69, 0.10 |
| Peak 2: centre, probability, width | −1.5, 0.30, 0.10 | none | −1.51, 0.31, 0.11 |
| $\sigma_{\mathrm{total}}$ | 1.38 | 1.44 | 1.40 |

| On the 460 test objects | Gaussian output | Mixture output |
|---|---|---|
| Best validation loss (mean of 5 members; lower is better) | 0.49 | −1.55 |
| RMSE | 1.43 | 1.73 |
| `coverage_68` | 0.676 | 0.670 |

The mixture recovers both peaks, and its validation loss is far better. Two
warnings follow from the same table:

- The Gaussian's `coverage_68` looks right although its prediction, 0.60, is a
  value that no object has.
- The mixture's RMSE is **worse**, because the most probable peak is the wrong one
  for about 30% of the objects. RMSE is not a fair way to compare the two outputs.

On the one-answer sample catalogue above, the mixture output finds no galaxy with
several peaks and gives the same RMSE as the Gaussian (0.0351 against 0.0352), so
the default is enough there.

<details>
<summary>Code that makes this catalogue</summary>

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(1)
x = rng.uniform(0, 1, 3000)
first = rng.random(3000) < 0.7
y = np.where(first, 1 + x, -1 - x) + rng.normal(0, 0.1, 3000)
pd.DataFrame({"x": x, "y": y}).to_csv("two_answers.csv", index=False)
```

</details>

## 13. Assumptions and limits

- **One peak per target by default.** If the same inputs are compatible with two
  different answers, as in a colour-redshift degeneracy, the Gaussian prediction
  falls between them with a large width. The
  [mixture output](#10-mixture-output-several-peaks) is meant for this case, but
  it has to be chosen: the app does not detect the problem by itself.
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
  and too large for others, or while the prediction itself is of no use (see the
  [two-answer example](#two-answers-per-galaxy)). Binned coverage, PIT and CRPS are not implemented.
- **One split.** There is no cross-validation. Repeat with other seeds to see
  how much a result depends on the split.
- **Not compared with C++.** Predictions have not been checked against the C++
  ANNzPlus on the same catalogue.

## 14. Reproducibility

- One seed (42) fixes the split, the shuffling and the starting weights. Member
  $m = 0, 1, \dots$ starts from seed $42 + 104729 \times m$.
- The split depends on the order of the rows, so keep the file unchanged. A
  project ZIP records the catalogue's SHA-256 fingerprint. The same file keeps
  the split and the trained model; for a different file, the app asks before it
  clears them.
- A training run that is paused and resumed on the same computer goes on from the
  saved weights, optimiser state and learning rate, as if it had not stopped.
- Results on a CPU and a GPU, or with different PyTorch versions, can differ
  slightly.

When reporting a result, give the app version, the inputs and target, any row
filters, the split and seed, the network layout and activations, the output (and
the number of Gaussians for a mixture), the committee size, the propagation method, whether input noise was used, and the test
metrics with the number of test galaxies.

## 15. Where each step is in the code

All files are in `src/annz_rebuilt/`. The web app adds no calculations of its
own to these steps. How the app itself is built is in
[Architecture](../development/architecture.md).

| Step | File | Function |
|---|---|---|
| Split and scaling | `data_preparation.py` | `fit_data_preparation`, `stratified_labels`, `iter_prepared_batches` |
| Network and output | `neural_network.py` | `build_network`, `split_output` |
| Loss and training | `neural_network.py` | `_gaussian_nll`, `train_model`, `_train_adam` |
| Candidate comparison | `optimisation.py` | `run_candidate_search` |
| Committee | `committee.py`, `group_training.py` | `train_committee`, `train_together`, `combine_modern_committee` |
| Mixture output | `neural_network.py`, `committee.py`, `mixture.py` | `split_mixture`, `_mixture_nll`; `_predict_mixture`; `find_peaks` |
| Saved PDFs and their curves | `committee.py`, `mixture.py` | `write_modern_predictions_csv`, `pdf_columns`, `pdf_row_curves`, `describe_density` |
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
