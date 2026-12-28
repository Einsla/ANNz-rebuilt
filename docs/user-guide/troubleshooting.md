# Troubleshooting

## Installing

| Problem | What to do |
|---|---|
| "Python 3.9 or newer was not found" | Install Python 3.9 to 3.14 from [python.org](https://www.python.org/downloads/) and tick **Add python.exe to PATH** and the Python Launcher |
| Installation fails while downloading | Check the internet connection and run `Install_ANNzPlus.bat` again; it continues where it stopped |
| "shortcut creation failed" | Windows policy blocked the shortcut. The app is installed: use `Run_ANNzPlus.bat` |

## Starting the app

| Problem | What to do |
|---|---|
| "The app could not start" and no `.venv` | Run `Install_ANNzPlus.bat` first |
| Window closes or shows an error about port 8765 | Another copy is probably running. Close the other black window, or start with another port: `.venv\Scripts\python.exe -m annz_rebuilt.webapp --port 8766` (with `PYTHONPATH=src`) |
| Browser does not open | Open `http://127.0.0.1:8765/` yourself while the black window is open |
| Page shows "cannot be reached" | The black window was closed. Start the app again |

## While working

| Problem | What to do |
|---|---|
| "Another task is still running" | Only one slow task runs at a time. Wait, or press **Stop** |
| The computer shut down during training | Start the app and click **Resume training** on the start screen. At most about the last minute, or the last epoch if epochs are longer, is trained again |
| Pause takes a while | It finishes the current epoch first, which can take minutes with a large catalogue |
| "The progress could not be saved" | Usually a full disk. Training goes on and the app tries again; free some space before you pause or close it |
| A step stays grey | It needs an earlier step. The disabled **Next** button says which |
| Early stopping or the scheduler is "switched off" | The split has no validation rows. Set Validation % above 0 |
| Many rows skipped | Those rows have missing, non-numeric or infinite values in a selected column. Run **Check the data** to see which |
| Training is slow | Lower max epochs or members while experimenting; a GPU helps for large catalogues |
| GPU out of memory | Lower the mini-batch size (Split step, Advanced) |
| The GPU is not used | Check Train → Advanced settings → Compute on: the hint says what the app found. Only NVIDIA GPUs with the GPU (CUDA) build of PyTorch are used. Install the NVIDIA driver, then run `Install_ANNzPlus.bat` again and choose option 2 |

## Saved files

| Problem | What to do |
|---|---|
| "saved by an older version … retrain and save again" | Files from before 5.0.0 cannot be opened. Retrain and save |
| After opening a project without its catalogue and uploading the catalogue, the trained model is gone | This happens in 5.12.0 and earlier (see the [bug fix log](../history/bug-fix-log.md)). Update the app, or save projects with "include the catalogue" ticked, or keep the `.annzmodel` file for prediction |
| "… is not the same file as the catalogue this analysis was made with" | The app compares the exact file contents, so a file that was edited or saved again (for example by Excel) counts as different. Press Cancel and choose the original file to keep the model. Continue only if you want to start with the new data |
| Prediction says a column is missing | The new catalogue needs every input column (and mapped error column) with exactly the same name |

## Starting over

**Train a new model** on the start screen clears the workspace after asking.
To clear it by hand, close the app and delete
`Documents\Galaxy Neural Network Analysis\workspace`.
