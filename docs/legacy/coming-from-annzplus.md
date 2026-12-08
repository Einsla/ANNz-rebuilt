# Coming from ANNzPlus

If you have used the C++ ANNzPlus, this page maps what you know to the
Python app. Details of each difference are in
[differences from legacy ANNzPlus](differences.md).

| In legacy ANNzPlus you… | In ANNzPlus Python you… |
|---|---|
| pick the source folder of one activation function (`Tanh/`, `ReLU/`, …) and compile it | choose an activation per hidden layer in **Describe the network**; to compare activations, add candidates that differ only in them and click **Compare candidates**; no compiling |
| tune the training by hand | rely on Adam with the learning-rate scheduler (on by default) and early stopping; the starting learning rate is under Train > Advanced |
| write the network layout (inputs, hidden layers, outputs) in a parameter file | draw the hidden layers in **Describe the network**: each candidate is an editable diagram (neurons in each box, activation on each arrow); inputs and outputs follow from the columns you ticked |
| build and train several layouts (e.g. 5:10:5 and 5:10:10:5) and compare them by hand | add each layout as a candidate in **Describe the network** and click **Compare candidates**; results are saved and reused next time |
| prepare separate training and validation files | upload one catalogue; **Split the data** makes training, validation and test sets |
| put each input's measurement error right after the inputs in every record | keep errors in their own named columns and map them in **Data and variables** |
| train each committee member separately, with different seeds | set **Members** in **Train**; members get different seeds automatically |
| keep a weight file per network | download one `.annzmodel` file holding every member |
| check the network on your own validation file | read the **Evaluate** step, which always scores the held-back test split |
| run the test program on the committee's weight files | load the `.annzmodel` with **Predict with a trained model** and upload the catalogue |
| read the committee prediction, scatter and error columns | read `t`, `t_committee_std`, `t_input_error_std`, `t_total_std` (point committee) or the `t_prediction`, `t_sigma_*` columns (Gaussian committee); see [saved files](../user-guide/saved-files.md#prediction-csv) |

## Getting the closest match to legacy behaviour

Choose **Output: Point (baseline)** and **Members** of 3 or more. That trains a
legacy-style committee with the legacy committee and error-propagation rules.
It still uses Adam (with the scheduler and early stopping), training-only
scaling and the automatic split, so results will not be identical to C++. Fix
the activations in **Describe the network** if you want the same function as
your C++ build instead of a candidate comparison.

## Converting an old input file

The app reads CSV or TSV with a header row. A legacy record of three inputs,
their three errors and one target can be converted with pandas:

```python
import pandas as pd

names = ["g", "r", "i", "g_err", "r_err", "i_err", "z"]
data = pd.read_csv("legacy_train.dat", sep=r"\s+", header=None, names=names,
                   comment="#")
data.to_csv("legacy_train.csv", index=False)
```

Change `names` to match your file's layout and check the first rows before
using it. If your legacy training and validation rows are in separate files,
join them into one CSV; the app makes its own split.
