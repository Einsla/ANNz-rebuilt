# Installation (Windows)

## Requirements

- Windows 10 or 11, 64-bit.
- Python 3.9 to 3.14, ideally with the Python Launcher (`py`), from
  [python.org](https://www.python.org/downloads/).
- Internet access for the first installation (PyTorch is downloaded then).
- An NVIDIA GPU is optional. Without one, everything runs on the CPU.

## One-click installation

1. Download the repository from GitHub (**Code → Download ZIP**) and extract
   the whole folder. Keep its structure as it is.
2. Double-click `Install_ANNzPlus.bat`. It:
   - finds Python 3.9 or newer (first `py -3`, then `python`);
   - creates a private Python environment in `.venv` inside the folder;
   - installs PyTorch, choosing the CUDA 12.8 build if `nvidia-smi` finds an
     NVIDIA GPU and the CPU build otherwise;
   - installs this project and its other dependencies;
   - creates **ANNzPlus Python** shortcuts on the Desktop and in the Start Menu.
3. Start **ANNzPlus Python** from a shortcut, or double-click `Run_ANNzPlus.bat`.

A black window opens: that is the local server. Your browser then opens
`http://127.0.0.1:8765/`. Keep the window open while you work and close it to
stop the app. The server only listens on this computer.

AMD and Intel GPUs are not used; those computers run on the CPU, which works
fine for catalogue-sized data.

## Manual installation

In PowerShell, from the repository folder:

```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe installation\windows\install.py
```

Start the web app:

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m annz_rebuilt.webapp
```

(In the older `cmd` window use `set PYTHONPATH=src` instead.) Options:

| Option | Default | Meaning |
|---|---|---|
| `--port` | 8765 | port the server listens on |
| `--workspace` | `Documents\Galaxy Neural Network Analysis\workspace` | folder where your work is kept |
| `--no-browser` | off | do not open the browser automatically |

The older Streamlit interface (`app.py`, `Run_ANNzPlus_Streamlit.bat`) is
deprecated and will be removed in a future release.

## Updating

Download or pull the new version into the same folder and run
`Install_ANNzPlus.bat` again so new dependencies are installed. Your workspace
folder is outside the repository and is kept. Back up saved models and project
ZIPs you care about, and check the [changelog](../../CHANGELOG.md): a new
major version (for example 5 → 6) may not open files saved by an older one.

## What gets installed where

| Item | Location |
|---|---|
| Python environment | `.venv\` in the repository folder |
| Your work (catalogue, model, reports, predictions) | `Documents\Galaxy Neural Network Analysis\workspace\` |
| Shortcuts | Desktop and Start Menu, created by `installation\windows\Create_ANNzPlus_Shortcut.ps1` |

Dependencies are declared in `pyproject.toml`; see
[installation/dependencies/README.md](../../installation/dependencies/README.md).

If something goes wrong, see [troubleshooting](../user-guide/troubleshooting.md).
