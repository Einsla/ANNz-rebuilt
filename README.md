# ANNzPlus Python Rebuild

**Version 5.12.1.** See [CHANGELOG.md](CHANGELOG.md) for what changed in each release.

ANNzPlus Python predicts a quantity you cannot measure cheaply (for example a
galaxy's redshift or velocity dispersion) from quantities you can (for
example magnitudes in a few photometric bands). It trains small neural
networks on a catalogue where both are known, then applies them to new
galaxies and reports how uncertain each prediction is.

It is a Python rebuild of the C++ [ANNzPlus](https://github.com/imdadmpt/ANNzPlus)
software. It keeps the same kind of network and the legacy committee
rules, and adds a modern way of estimating uncertainty. It is not meant to
reproduce the C++ results exactly; the differences are listed in
[docs/legacy/differences.md](docs/legacy/differences.md).

Everything runs on your own computer. The app is a web page served by a small
Python program on `127.0.0.1`, so no data leaves the machine.

## Install and run (Windows)

You need Windows 10 or 11 (64-bit), Python 3.9 to 3.14 and an internet
connection for the first install. The standard installation needs about 1 GB
of disk space. If you have an NVIDIA GPU, the installer offers an optional GPU
build of PyTorch instead (about 3 GB download, 7.5 GB on disk); the app is
usually just as fast without it.

1. Download the repository (**Code → Download ZIP**) and extract it.
2. Double-click `Install_ANNzPlus.bat`.
3. Start **ANNzPlus Python** from the Desktop shortcut, or double-click
   `Run_ANNzPlus.bat`. Your browser shows a loading screen at once and
   switches to the app at `http://127.0.0.1:8765/` when it is ready.

To update later, close the app and double-click `Update_ANNzPlus.bat`; it
keeps the installed packages, so there is no need to delete the folder.

Manual installation, GPU notes and other options are in the
[installation guide](docs/getting-started/installation.md).

## First steps

- Try it with the included sample data: [quick start](docs/getting-started/quick-start.md).
- Learn the app step by step: [using the web app](docs/user-guide/web-app.md).
- New to machine learning? Read the [ML guide](docs/learn/ml-guide.md).
- Researcher? The full method, with equations and references, is in the
  [methodology](docs/research/methodology.md).
- All documentation: [docs/README.md](docs/README.md).

## What the app does

The app is a step-by-step wizard. To train a model you:

1. load a CSV/TSV catalogue, choose inputs, targets and (optionally) each
   input's measurement-error column;
2. optionally check the data for missing or invalid values;
3. split the rows into training, validation and test sets;
4. describe the network by editing a diagram (neurons in each hidden layer,
   activation on each arrow): one layout, or several candidate layouts and
   activations that the app compares on the validation set (each result is
   saved and reused when the same comparison runs again);
5. train one network or a committee of networks with Adam;
6. evaluate on the test set, with an optional health check;
7. predict for new galaxies and download a CSV; with mixture output, also draw
   each galaxy's PDF in the PDF graph viewer;
8. save the trained model (`.annzmodel`) or the whole project (ZIP).

By default each network predicts one value and its width. For galaxies that fit
more than one answer, a **mixture** output predicts several peaks, each with its
own probability. See the
[methodology](docs/research/methodology.md#10-mixture-output-several-peaks).

Each prediction can come with separate uncertainty terms: from the input
measurement errors (`sigma_input`), from disagreement between networks
(`sigma_model`), from the scatter the network learned (`sigma_learned`), and
their total. See the [uncertainty guide](docs/user-guide/uncertainty.md).

The older Streamlit interface (`Run_ANNzPlus_Streamlit.bat`, `app.py`) is
**deprecated** and will be removed in a future release. Use the web app.
Streamlit is no longer installed by default; the launcher offers to install it
(about 190 MB) the first time you start it.

## Repository layout

| Path | Contents |
|---|---|
| `src/annz_rebuilt/` | The Python package: data preparation, networks, committees, saving |
| `src/annz_rebuilt/webapp/` | The local web app (FastAPI server and HTML/JavaScript page) |
| `app.py` | Older Streamlit interface (deprecated) |
| `tests/` | Automated tests (`python -m pytest`) |
| `docs/` | Documentation, starting at [docs/README.md](docs/README.md) |
| `examples/` | Small synthetic catalogues for trying the app |
| `installation/` | Installer scripts used by `Install_ANNzPlus.bat` |
| `Install_ANNzPlus.bat`, `Run_ANNzPlus.bat`, `Update_ANNzPlus.bat` | Windows install, launch and update (`Run_ANNzPlus_Streamlit.bat` is deprecated) |

## For developers

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m ruff check .
```

See [contributing](docs/development/contributing.md) and
[how the code is organised](docs/development/architecture.md).

## References

- Legacy software: [imdadmpt/ANNzPlus](https://github.com/imdadmpt/ANNzPlus)
- Collister & Lahav (2004), [PASP 116, 345](https://iopscience.iop.org/article/10.1086/383254)
- Mahmud Pathi et al. (2025), [JCAP](https://iopscience.iop.org/article/10.1088/1475-7516/2025/01/097/meta)
