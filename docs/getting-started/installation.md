# Installation (Windows)

## Requirements

- Windows 10 or 11, 64-bit.
- Python 3.9 to 3.14, ideally with the Python Launcher (`py`), from
  [python.org](https://www.python.org/downloads/).
- Internet access for the first installation (PyTorch is downloaded then).
- An NVIDIA GPU is optional. Without one, everything runs on the CPU.
- Free disk space: about 2 GB for the standard (CPU) installation, or about
  11 GB if you choose the NVIDIA GPU build (see below).

## How big is the installation?

Almost all of the size is PyTorch, the machine-learning library. There are two
builds, and the installer lets you choose:

| PyTorch build | Download | On disk (whole installation) | When to choose it |
|---|---|---|---|
| CPU only (default) | about 0.1-0.6 GB | about 1 GB | almost always: the networks in this app are small, so the CPU is usually just as fast |
| NVIDIA GPU (CUDA 12.8) | about 3-3.5 GB | about 7.5 GB | only with an NVIDIA graphics card and very large catalogues |

The GPU build is large because it carries NVIDIA's own libraries (cuBLAS,
cuDNN, cuFFT and others). The download is smaller than the disk size because
the file is compressed. The older Python 3.9 builds are at the top of each
range. The app itself is about 1 MB.

When the GPU build is installed and an NVIDIA GPU is available, the app uses
the GPU automatically; otherwise it runs on the CPU. The Train step's message
says which one was used ("Device: cuda" or "Device: cpu").

## One-click installation

1. Download the repository from GitHub (**Code → Download ZIP**) and extract
   the whole folder. Keep its structure as it is.
2. Double-click `Install_ANNzPlus.bat`. It:
   - finds Python 3.9 or newer (first `py -3`, then `python`);
   - creates a private Python environment in `.venv` inside the folder;
   - installs PyTorch. If `nvidia-smi` finds an NVIDIA GPU, it asks whether
     you want the CPU-only build (press Enter, the default) or the NVIDIA GPU
     build, showing the size of each. Without an NVIDIA GPU it installs the
     CPU build without asking;
   - warns you if the drive does not have enough free space;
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

`install.py` asks which PyTorch build to install. To choose without being
asked, add `--cpu` or `--gpu`; add `--yes` to continue even when free disk
space looks low. Running it again with the other option swaps the build (it
removes the installed PyTorch first).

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
deprecated and will be removed in a future release. Streamlit is not installed
by default. `Run_ANNzPlus_Streamlit.bat` offers to install it (about 190 MB)
the first time; by hand it is
`.venv\Scripts\python.exe -m pip install -e ".[streamlit]"`. Installations
made before 5.8.0 already have it, and keep it until the `.venv` folder is
recreated.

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
