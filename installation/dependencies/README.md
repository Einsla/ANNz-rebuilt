# Dependency management

The canonical runtime dependency list is maintained in the repository-root
`pyproject.toml` under `[project].dependencies`. Development-only tools are
listed in `[project.optional-dependencies].dev`.

The root `requirements.txt` delegates to the local project metadata with
`-e .`, avoiding a second dependency list that could drift out of sync.

PyTorch is installed separately by `installation/windows/install.py` because
the correct wheel depends on the target computer and the user's choice:

- No NVIDIA GPU detected: CPU wheel index, without asking.
- NVIDIA GPU detected: the user chooses the CPU wheel index (default, about
  1 GB installed) or the CUDA 12.8 wheel index (about 7.5 GB installed).
  `--cpu` / `--gpu` choose without asking.

Do not commit virtual environments, downloaded wheels, CUDA runtimes, or
machine-specific binaries. They are large and are selected at installation
time. For a reproducible research environment, record the Python version,
PyTorch version, CUDA availability, and the output of `python -m pip freeze`
alongside each experiment rather than treating a machine-specific freeze as
the universal installation specification.
