# Reading your results

How to tell whether a trained model is good, and what to change if it is not.

## The training history chart

The chart shows, for every epoch, the loss on the training rows and on the
validation rows (lower is better). Gaussian models use the NLL loss, which can
be negative; that is normal.

| What you see | What it means | What to try |
|---|---|---|
| Both curves fall, then flatten close together | Healthy | Nothing |
| Training keeps falling, validation turns upward | Overfitting: the network memorises training rows | Nothing needed: the best validation epoch is kept. Fewer neurons if it happens very early |
| Both curves still falling at the last epoch | Training stopped too soon | More max epochs, or a larger learning rate |
| Curves jump up and down a lot | Steps too large | Lower learning rate, or turn on the scheduler |
| Validation far above training from the start | The splits differ, or too few validation rows | Check the data; try another seed |

## The evaluation numbers

Evaluate on the **test** split once your choices are final. Using validation
numbers to pick settings is fine; using test numbers to pick settings makes
the test score too optimistic.

| Metric | Meaning | Good value |
|---|---|---|
| MAE | average size of the error, in target units | as small as the target's measurement error allows |
| RMSE | like MAE, but large errors count more | same; compare with the scatter you expect in the data |
| R2 | share of the target's variation the model explains | close to 1; 0 means no better than always guessing the mean |
| coverage_68 | share of objects whose true value is within prediction ± sigma_total | about 0.68 |

For redshift targets three ANNz+ metrics are added, all using
`delta_z = (z_phot - z_spec) / (1 + z_spec)`: `sigma_RMS`, `sigma_68` (half the
width of the central 68% of `delta_z`) and the outlier percentage
(`|delta_z| >= 0.15`).

## Are the error bars the right size?

`coverage_68` answers this for Gaussian models.

| coverage_68 | Meaning | What to try |
|---|---|---|
| 0.60 to 0.76 | About right | Nothing |
| below 0.60 | Error bars too small | Include `sigma_input` in `sigma_total`; more members; check the error columns are 1-sigma and in the right units |
| above 0.76 | Error bars too large | In a script, if the members were trained with input noise, leave `sigma_input` out of `sigma_total` (double counting); the app does this by itself |

This is one number for the whole split. Coverage can still be wrong for
particular kinds of galaxy (for example the faintest ones); that is not
checked yet.

## Mixture models: several peaks

- **RMSE uses the most probable peak.** When an object has two answers, the
  chosen one is sometimes the wrong one, so this RMSE can be larger than that
  of a Gaussian model or than `RMSE_of_mean`. That does not make the mixture
  worse: its answers are values the target can really have.
- **NLL** judges the whole density (lower is better). Compare it with
  `NLL_one_gaussian`, the score of a single Gaussian with the same mean and
  `sigma_total`. If the two are close, the peaks add little and the Gaussian
  output is enough.
- To choose between the Gaussian and mixture outputs, train both and compare
  their **validation loss** in the training history; it uses the same scale.
- In the prediction file, filter on `t_n_peaks` greater than 1 to find the
  objects with more than one answer.
- To look at them, open the PDF file in the
  [PDF graph viewer](web-app.md#pdf-graph-viewer). One graph is one object, with
  all the networks added together. Three Gaussians per network do not mean three
  peaks: see
  [reading and redrawing a PDF](../research/methodology.md#reading-and-redrawing-a-pdf).

## The health check

The **Health check** (under Advanced settings in the Evaluate step) trains a
point network and a Gaussian network the same way and compares them on the
validation split, so the test split stays unseen until you evaluate:

| Row | Healthy when |
|---|---|
| RMSE of both | similar; a warning appears if the Gaussian is more than 10% worse |
| Bias of both | close to zero |
| Gaussian mean `sigma_learned` vs point RMS residual | similar: both measure the scatter the network cannot explain |
| Gaussian `coverage_68` | between 0.60 and 0.76 (a warning appears outside) |

If the Gaussian is clearly worse, try in this order: more epochs, an MSE
warm-start (for example 20 epochs), beta-NLL 0.5, a different learning rate.
Run the health check again whenever the data or the network changes.

## How many members?

`sigma_model` (the disagreement between members) needs several members to be
meaningful. Five is a good default. Ten gives a steadier estimate and doubles
the time. One member gives `sigma_model = 0`.

## Comparing two settings fairly

Change one thing at a time and keep the catalogue, split seed, network and
other settings identical. Differences of a few per cent can come from the
random starting weights alone, so repeat both runs with two or three seeds
before trusting a small gap.
