# Quick start: your first model in about 10 minutes

This walk-through trains a small committee of networks on the synthetic
sample catalogue in `examples/`, checks it, and predicts for new galaxies. It
assumes the app is [installed](installation.md) and running.

The sample task: predict `logsigma` (log velocity dispersion) from the `g`,
`r` and `i` magnitudes. The data are made up; see
[examples/README.md](../../examples/README.md).

## 1. Start a new model

On the start screen choose **Train a new model**. The steps appear one at a
time. A banner at the top always says what to do next, and finished steps
fold up with a ✓.

## 2. Data and variables

1. Upload `examples/sample_catalogue.csv`.
2. Tick **Inputs** `g`, `r`, `i` and **Target** `logsigma`. Leave `galaxy_id`
   and the `_err` columns unticked: they are not inputs.
3. Click **Use these variables**.
4. Under **Measurement-error columns**, choose `g_err` for `g`, `r_err` for
   `r` and `i_err` for `i`. The app uses them to estimate how input errors
   affect each prediction.

## 3. Check the data (optional)

Click **Check data**. Every row of the sample is valid, so the report shows no
missing or infinite values. With your own data this is where problems show up.
You can also click **Skip this step**.

## 4. Split the data

Keep the defaults (70% training, 15% validation, the rest test, seed 42) and
click **Prepare data splits**. The network learns from the training rows,
the validation rows decide when to stop, and the test rows are kept for the
final score. The [ML guide](../learn/ml-guide.md#1-the-data-inputs-targets-and-three-splits)
explains why.

## 5. Describe the network

Keep the **Gaussian** tab open (each network predicts a value and its own error
bar). The diagram starts with one hidden layer of 10 neurons and `tanh` on
the arrow into it; keep that (click the number to change the size, or pick
another activation on the arrow), then click **Use this network**. Later you can add more candidates
(other layer sizes or activations) to let the app compare networks for you.

## 6. Train

Keep the defaults: **5 members**, **9999 max epochs**, **learning rate
0.001**. Click **Train**. Early stopping (patience 30) usually ends each
member well before 9999 epochs; on a normal laptop the whole committee takes
a few minutes.

Watch the training history chart. The training and validation loss should
both fall and then flatten. When training ends, a message says which epoch
was kept for each member.

## 7. Evaluate

Choose the **test** split and click **Evaluate model**. For this sample you
should see roughly:

| Metric | Expect about | Meaning |
|---|---|---|
| RMSE | 0.035 to 0.04 | typical prediction error, in dex of sigma |
| R2 | 0.9 or more | share of the variation the model explains |
| coverage_68 | 0.65 to 0.71 | share of galaxies inside prediction ± sigma_total |

If your numbers are far off, see [reading your results](../user-guide/reading-results.md).

## 8. Predict

Upload `examples/sample_new_galaxies.csv` and click **Write prediction file**.
Download the CSV from the list. Each row has `logsigma_prediction`, the four
uncertainty columns and the 68% bounds. What they mean is in the
[uncertainty guide](../user-guide/uncertainty.md).

## 9. Save

Click **Download trained model (.annzmodel)**. Next time, choose **Predict
with a trained model** on the start screen and load this file to predict
without retraining.

## Next

- [Using the web app](../user-guide/web-app.md): every step and option.
- [Settings reference](../user-guide/settings-reference.md): what to change and when.
- [ML guide](../learn/ml-guide.md): what is happening inside.
