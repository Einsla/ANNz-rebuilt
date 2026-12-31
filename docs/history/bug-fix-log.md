# Bug fix log

One report per bug: when it was found, what went wrong, why, and how it was
fixed. Newest first. The [changelog](../../CHANGELOG.md) says in a line or two
what changed in each version; this page keeps the story behind each fix.

**Times** are Malaysia time (UTC+8), 24-hour clock. "Fixed" is the time of the
commit with the fix. A time or cause that is not known is written as "not
recorded" or "not known", never guessed.

## Overview

| No. | Reported | Fixed | Bug | Status |
|---|---|---|---|---|
| [9](#9-old-prediction-files-shown-with-another-model) | 2026-12-31 12:21 | 2026-12-31 12:24 | Old prediction files shown with another model | On `main`, not in a numbered version yet |
| [8](#8-learning-rate-stayed-high-with-a-negative-loss) | 2026-12-29 15:56 | 2026-12-29 16:01 | Learning rate stayed high with a negative loss | Fixed in 5.13.0 |
| [7](#7-blank-page-when-started-from-the-launcher) | 2026-12-28 18:57 | 2026-12-28 19:02 | Blank page when started from the launcher | Fixed in 5.12.0 |
| [6](#6-page-updates-did-not-show-without-ctrlf5) | 2026-12-28 17:55 | 2026-12-28 17:58 | Page updates did not show without Ctrl+F5 | Fixed in 5.12.0 |
| [5](#5-split-check-training-header-out-of-line) | 2026-12-28 16:58 | 2026-12-28 17:00 | Split check: "Training" header out of line | Fixed in 5.11.0 |
| [4](#4-train-step-showed-the-searchs-epochs-and-members) | not recorded | 2026-12-08 15:31 | Train step showed the search's epochs and members | Fixed in 5.6.0 |
| [3](#3-learning-rate-box-did-not-show-the-search-winner) | not recorded | 2026-12-08 15:13 | Learning rate box did not show the search winner | Fixed in 5.5.0 |
| [2](#2-old-search-result-kept-after-changing-the-layers) | not recorded | 2026-12-08 14:11 | Old search result kept after changing the layers | Fixed in 5.3.0 |
| [1](#1-trained-model-lost-when-the-catalogue-is-uploaded-after-opening-a-project) | 2026-12-08 13:50 | 2026-12-28 19:58 | Trained model lost when the catalogue is uploaded after opening a project | Fixed in 5.12.1 |

The log was started on 2026-12-28. Entries 1 to 4 were added afterwards from
the changelog and the commits. Bugs that were fixed before the version
containing them was released are not listed.

## Reports

### 9. Old prediction files shown with another model

- **Reported:** 2026-12-31 12:21
- **Fixed:** 2026-12-31 12:24
- **Status:** on `main`, not in a numbered version yet
- **What went wrong:** the Predict step still listed the prediction files of the
  earlier project after a new project was created. The same happened after
  another catalogue was uploaded or another model was trained or opened.
- **Cause:** prediction files are kept on purpose when a new project starts, and
  the page listed every file in the folder. Nothing recorded which model a file
  came from.
- **Fix:** the app records the fingerprint (SHA-256) of the model behind each
  prediction file and lists only the files of the current model. A model belongs
  to one catalogue, so another catalogue hides them too. No file is deleted, and
  opening the model or project again lists its files again. Files from older
  versions count as the current model's if they were written after it was saved.
- **Commit:** [bde98b4](https://github.com/Einsla/ANNz-rebuilt/commit/bde98b4)
  (with tests)

### 8. Learning rate stayed high with a negative loss

- **Reported:** 2026-12-29 15:56, found while adding the minimum improvement
- **Fixed:** 2026-12-29 16:01
- **Status:** fixed in 5.13.0
- **What went wrong:** with Gaussian or Mixture output, the learning rate could
  stay high long after the validation loss had gone flat. In a test, a flat loss
  of -0.885 never lowered the rate in 200 epochs; a flat loss of 0.885 lowered it
  after 11.
- **Cause:** PyTorch's scheduler compares each loss with 0.9999 times the best
  loss. For a negative loss that is a slightly higher value, so an unchanged or
  slightly worse loss counted as better.
- **Fix:** a loss now has to be lower than the best one by 0.01% of its size,
  whatever its sign. Positive losses behave as before.
- **In 5.12.1 and earlier:** models trained this way are valid, because the
  epoch with the lowest validation loss was always kept, but training may have
  taken longer or ended at a slightly higher loss.
- **Commit:** [ac6cb01](https://github.com/Einsla/ANNz-rebuilt/commit/ac6cb01)
  (with tests)

### 7. Blank page when started from the launcher

- **Reported:** 2026-12-28 18:57
- **Fixed:** 2026-12-28 19:01 to 19:02, tests added 19:16, on `main` since 19:49
- **Status:** fixed in 5.12.0. Confirmed working
  with the real launcher at 19:49
- **What went wrong:** after an update, starting the app from the launcher in
  Chrome left a page with only the header showing.
- **Cause:** Chrome still had an `index.html` saved from before fix 6 and used
  it without checking for a newer one. The new `app.js` looked for parts that
  the old page does not have, and stopped with an error.
- **Fix:**
  - The loading screen now opens the app at a new address each time
    (`/?v=...`), which no saved copy can match.
  - If an old page is still mixed with a newer `app.js`, the page reloads
    itself once.
  - The app serves the loading screen itself instead of opening it from the
    disk. Chrome can stop a page opened from the disk from checking whether
    the app is ready.
- **If an older version still shows it:** press Ctrl+F5 on the blank page.
- **Commits:** [a3be4af](https://github.com/Einsla/ANNz-rebuilt/commit/a3be4af),
  [f6d19c5](https://github.com/Einsla/ANNz-rebuilt/commit/f6d19c5),
  [95b0011](https://github.com/Einsla/ANNz-rebuilt/commit/95b0011) (tests)

### 6. Page updates did not show without Ctrl+F5

- **Reported:** 2026-12-28 17:55
- **Fixed:** 2026-12-28 17:58, on `main` since 18:06
- **Status:** fixed in 5.12.0
- **What went wrong:** after an update, the page could still look like the old
  version. Fix 5 was installed, but the header still looked out of line.
- **Cause:** the app sent its page files without telling the browser to check
  for newer ones, so the browser could keep using an old `style.css` or
  `app.js`.
- **Fix:** the page files are now sent with `Cache-Control: no-cache`. The
  browser asks whether a file has changed before using its saved copy. This
  cannot reach copies saved before the fix, which led to bug 7.
- **Commit:** [adedb1e](https://github.com/Einsla/ANNz-rebuilt/commit/adedb1e)
  (with a test)

### 5. Split check: "Training" header out of line

- **Reported:** 2026-12-28 16:58
- **Fixed:** 2026-12-28 17:00
- **Status:** fixed in 5.11.0
- **What went wrong:** in the split check table, the "Training ★" header under
  Mean sat on the left while its numbers were on the right.
- **Cause:** a general style rule aligns the first column of every table to
  the left. "Training ★" is the first cell of the second header row, so the
  rule applied to it by mistake.
- **Fix:** every header in that row is now right-aligned, like its numbers.
- **Commit:** [55c8676](https://github.com/Einsla/ANNz-rebuilt/commit/55c8676)

### 4. Train step showed the search's epochs and members

- **Reported:** not recorded
- **Fixed:** 2026-12-08 15:31
- **Status:** fixed in 5.6.0
- **What went wrong:** after the Optimise step, the Train step showed Max
  epochs 10 and Members 1 instead of the defaults, 2000 and 5.
- **Cause:** the search saved the settings of its own short run, and the Train
  form read them as if they were the user's.
- **Fix:** the search no longer saves its epochs as a Train setting, and the
  form keeps the defaults until you train.
- **Commit:** [167a5c5](https://github.com/Einsla/ANNz-rebuilt/commit/167a5c5)
  (with a test)

### 3. Learning rate box did not show the search winner

- **Reported:** not recorded
- **Fixed:** 2026-12-08 15:13
- **Status:** fixed in 5.5.0
- **What went wrong:** after a search that tried several learning rates, the
  Train step's box kept showing 0.001 until the page was reloaded.
- **Cause:** the page filled the box from the saved settings only once, when it
  first loaded.
- **Fix:** the box is updated whenever the saved learning rate changes.
- **Commit:** [a40bd96](https://github.com/Einsla/ANNz-rebuilt/commit/a40bd96)

### 2. Old search result kept after changing the layers

- **Reported:** not recorded
- **Fixed:** 2026-12-08 14:11
- **Status:** fixed in 5.3.0
- **What went wrong:** after changing the number or sizes of the hidden layers,
  the app still showed the activation search result for the old layers.
- **Cause:** saving a new network did not clear the saved search result.
- **Fix:** changing the layers now clears it.
- **Commit:** [d30262c](https://github.com/Einsla/ANNz-rebuilt/commit/d30262c)
  (with a test)

### 1. Trained model lost when the catalogue is uploaded after opening a project

- **Reported:** 2026-12-08 13:50, found while reviewing the documentation of 5.2.1
- **Fixed:** 2026-12-28 19:58
- **Status:** fixed in 5.12.1
- **What went wrong:** a project ZIP saved without its catalogue opened
  normally and asked for the same catalogue file. Uploading that file removed
  the split and the trained model.
- **Cause:** the app treated every upload as a new training catalogue. It did
  not check whether it was the file the project was made with.
- **Fix:**
  - The app now takes the catalogue's fingerprint (SHA-256) from the project
    and compares the uploaded file with it. The same file keeps the split and
    the trained model.
  - For a different file, the app asks before it clears them. Cancel leaves
    everything as it was.
- **In 5.12.0 and earlier:** save projects with "include the catalogue"
  ticked, or keep the `.annzmodel` file for prediction.
- **Commit:** [8307d67](https://github.com/Einsla/ANNz-rebuilt/commit/8307d67)
  (with tests)

## Adding a report

Copy this to the top of [Reports](#reports), give it the next number, and add
a row to the overview. Add it when the bug is reported, and fill in the rest
once it is fixed. Leave out private details such as folder paths and catalogue
values, because this repository is public.

```markdown
### N. Short name of the bug

- **Reported:** YYYY-MM-DD HH:MM
- **Fixed:** YYYY-MM-DD HH:MM
- **Status:** open / on branch `fix/...` / fixed in X.Y.Z
- **What went wrong:** what the user saw, and in which step.
- **Cause:** why it happened, or "not known".
- **Fix:** what changed.
- **Commit:** [abc1234](https://github.com/Einsla/ANNz-rebuilt/commit/abc1234)
```

To get a commit's time, on a PC set to Malaysia time:

```powershell
git log -1 --date=iso-local --format="%h %ad" abc1234
```
