# Contributing

How to set up a development copy, run the checks, and make a release.

## Setup

```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe installation\windows\install.py
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

`[dev]` adds `pytest`, `ruff` and `httpx` (used by the web API tests).

## Checks

```powershell
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m ruff check .
```

The test suite needs PyTorch. Tests live in `tests/`:

| File | Covers |
|---|---|
| `test_workflow.py` | architecture validation, splits, training, prediction, bundles and project ZIPs |
| `test_committee.py` | legacy committee maths and saving |
| `test_uncertainty.py` | modern committee, Jacobian and Monte Carlo sigma_input, coverage |
| `test_gaussian_default.py` | Gaussian output, safeguards, health check |
| `test_mixture.py` | mixture output: density maths, peaks, committee, web app, PDF files and `plot_pdf.py` |
| `test_lr_scheduler.py` | the learning-rate scheduler |
| `test_webapp.py` | the web API end to end |
| `test_installer.py` | the Windows installer script |

GitHub Actions (`.github/workflows/tests.yml`) runs ruff and pytest on
Windows with Python 3.9, 3.11 and 3.14 for every push and pull request to
`main`. Before merging, also run the tests locally on the oldest and newest
supported Python (3.9 and 3.14).

## Working on a change

1. Create a branch from `main`, named after the work (`feature/...`,
   `fix/...`, `docs/...`).
2. Make the change with tests. Keep the library free of web-app code.
3. Update the docs that describe the change (see the map in
   [docs/README.md](../README.md)) and add a CHANGELOG entry.
   For a bug fix, also add a report to the
   [bug fix log](../history/bug-fix-log.md).
4. Run the checks, then merge into `main`.

Write docs for a reader who knows Python but not machine learning: plain
words first, the ML term in brackets, and one short example per idea.

## Versioning and releases

The project uses semantic versioning (MAJOR.MINOR.PATCH) since 3.0.0:

- **PATCH** (5.2.1): bug fixes and documentation that do not change
  behaviour users rely on.
- **MINOR** (5.3.0): new features that keep existing models, bundles and
  project ZIPs working.
- **MAJOR** (6.0.0): changes that break compatibility, for example a saved
  format that older files can no longer use.

Release checklist:

1. Set `version` in `pyproject.toml` and `__version__` in
   `src/annz_rebuilt/__init__.py`.
2. Update the version line in `README.md` and in
   `docs/user-guide/web-app.md`.
3. Add an entry at the top of `CHANGELOG.md` with Added / Changed / Removed /
   Compatibility sections as needed.
4. Run the checks, merge to `main`, and tag the release with an annotated tag
   `vX.Y.Z`.

## Where things are documented

| Topic | Document |
|---|---|
| user-facing behaviour of each step | `docs/user-guide/web-app.md` |
| defaults and limits | `docs/user-guide/settings-reference.md` and the pydantic bodies in `server.py` |
| saved formats | `docs/user-guide/saved-files.md` |
| uncertainty maths | `docs/user-guide/uncertainty.md` |
| differences from C++ | `docs/legacy/differences.md` |
| module and API layout | `docs/development/architecture.md` |
