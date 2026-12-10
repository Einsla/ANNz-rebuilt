# Installation resources

Scripts used by the Windows installer. **How to install** is described in the
[installation guide](../docs/getting-started/installation.md).

| File | Purpose |
|---|---|
| `windows/install.py` | asks for the CPU (default) or NVIDIA GPU (CUDA 12.8) PyTorch build, checks free disk space, then installs this project |
| `windows/update.ps1` | downloads the newest release (or runs `git pull`) and copies it over the folder, keeping `.venv` |
| `windows/Create_ANNzPlus_Shortcut.ps1` | creates the Desktop and Start Menu shortcuts |
| `dependencies/README.md` | where dependencies are declared and why PyTorch is installed separately |
| `../Install_ANNzPlus.bat` | the one-click installer (repository root) |
| `../Run_ANNzPlus.bat` | starts the web app |
| `../Update_ANNzPlus.bat` | the one-click updater: `windows/update.ps1`, then `windows/install.py --keep` |
| `../Run_ANNzPlus_Streamlit.bat` | starts the older Streamlit interface (deprecated) |

Large PyTorch wheels and virtual environments are deliberately not committed;
the installer downloads the right wheel for each computer.
