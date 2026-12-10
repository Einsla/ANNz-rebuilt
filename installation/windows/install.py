"""Install ANNz-rebuilt with the PyTorch build the user chooses.

Run this script from the repository checkout, preferably inside its virtual
environment. It asks whether to install the CPU-only PyTorch build (small,
the default) or the NVIDIA GPU (CUDA 12.8) build (several gigabytes), shows
the download and disk sizes of each, and warns when the drive is short of
free space.

PyTorch is kept within the tested version range below. An installed PyTorch
inside that range is reused rather than upgraded, so running the installer
again (or Update_ANNzPlus.bat) does not download PyTorch again.

Options for unattended use:
  --cpu            install the CPU-only build without asking
  --gpu            install the NVIDIA GPU (CUDA 12.8) build without asking
  --keep           keep the build that is already installed (used by the
                   updater); asks only when PyTorch is not installed yet
  --yes            continue without asking even if free disk space looks low
  --upgrade-torch  move PyTorch to the newest version in the tested range
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PYTORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu128"
PYTORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"

# Tested PyTorch versions; keep in step with pyproject.toml.
TORCH_REQUIREMENT = "torch>=2.8,<2.16"

GB = 1024**3

# Measured on Windows (December 2026). The download is the PyTorch wheel;
# "on disk" is PyTorch plus the app's other packages once installed.
BUILDS = {
    "cpu": {
        "name": "CPU only",
        "index": PYTORCH_CPU_INDEX,
        "download": "about 0.1-0.6 GB",
        "disk": "about 1 GB",
        # Free space to ask for: install plus room for the download.
        "needed_bytes": 2 * GB,
    },
    "gpu": {
        "name": "NVIDIA GPU (CUDA 12.8)",
        "index": PYTORCH_CUDA_INDEX,
        "download": "about 3-3.5 GB",
        "disk": "about 7.5 GB",
        "needed_bytes": 11 * GB,
    },
}


def _run(command: list[str]) -> None:
    subprocess.check_call(command)


def _has_nvidia_gpu() -> bool:
    """Return True only when the NVIDIA management utility detects a GPU."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return result.returncode == 0 and "GPU" in result.stdout
    except OSError:
        return False


def _installed_build(python: str) -> str | None:
    """Return "gpu" or "cpu" for the PyTorch already installed, or None."""
    try:
        result = subprocess.run(
            [
                python,
                "-c",
                "import torch; print('gpu' if torch.version.cuda else 'cpu')",
            ],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except OSError:
        return None
    answer = result.stdout.strip()
    return answer if result.returncode == 0 and answer in BUILDS else None


def torch_command(python: str, key: str, upgrade: bool = False) -> list[str]:
    """The pip command that installs PyTorch in the tested range.

    Without ``upgrade`` pip keeps a PyTorch that already fits the range, so a
    repeated install or an update does not download it again.
    """
    command = [python, "-m", "pip", "install"]
    if upgrade:
        command.append("--upgrade")
    return command + [TORCH_REQUIREMENT, "--index-url", BUILDS[key]["index"]]


def _describe(key: str) -> str:
    build = BUILDS[key]
    return (
        f"{build['name']}: download {build['download']}, "
        f"{build['disk']} on disk"
    )


def _ask(prompt: str) -> str:
    try:
        return input(prompt).strip().lower()
    except EOFError:
        return ""


def choose_build(
    requested: str | None,
    has_nvidia: bool,
    interactive: bool,
    existing: str | None = None,
) -> str:
    """Pick "cpu" or "gpu" from the command line, the user or the default.

    ``requested`` is "cpu", "gpu", "keep" or None (ask). With "keep", the
    build already installed (``existing``) is used without asking.
    """
    if requested in BUILDS:
        return requested
    if requested == "keep" and existing in BUILDS:
        print(f"Keeping the installed {BUILDS[existing]['name']} PyTorch build.")
        return existing
    if not has_nvidia:
        print("No NVIDIA GPU was found, so the CPU-only PyTorch build is used.")
        print(f"  {_describe('cpu')}")
        return "cpu"
    print("An NVIDIA GPU was found. Which PyTorch build should be installed?")
    print(f"  [1] {_describe('cpu')}  (recommended)")
    print(f"  [2] {_describe('gpu')}")
    print(
        "The networks in this app are small, so the CPU build is usually just"
        " as fast. The GPU build mainly helps with very large catalogues."
    )
    if not interactive:
        print("No answer possible here, so the CPU build is used.")
        return "cpu"
    while True:
        answer = _ask("Type 1 or 2 and press Enter [1]: ")
        if answer in ("", "1", "cpu"):
            return "cpu"
        if answer in ("2", "gpu"):
            return "gpu"
        print("Please type 1 or 2.")


def enough_space(
    key: str, folder: Path, interactive: bool, assume_yes: bool
) -> bool:
    """Warn when the drive looks too full; return False if the user stops."""
    try:
        free = shutil.disk_usage(folder).free
    except OSError:
        return True
    needed = BUILDS[key]["needed_bytes"]
    if free >= needed:
        print(f"Free disk space: {free / GB:.1f} GB (enough).")
        return True
    print(
        f"WARNING: only {free / GB:.1f} GB is free on the drive of {folder}, "
        f"and the {BUILDS[key]['name']} installation needs about "
        f"{needed / GB:.0f} GB free while it installs."
    )
    if assume_yes:
        print("Continuing because --yes was given.")
        return True
    if not interactive:
        return False
    return _ask("Continue anyway? Type y to continue [n]: ") in ("y", "yes")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cpu", action="store_const", const="cpu", dest="build")
    group.add_argument("--gpu", action="store_const", const="gpu", dest="build")
    group.add_argument("--keep", action="store_const", const="keep", dest="build")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--upgrade-torch", action="store_true")
    args = parser.parse_args(argv)

    repository_root = Path(__file__).resolve().parents[2]
    if sys.version_info < (3, 9):
        print("ANNz-rebuilt requires Python 3.9 or newer.")
        return 1

    python = sys.executable
    interactive = sys.stdin is not None and sys.stdin.isatty()
    existing = _installed_build(python)
    key = choose_build(args.build, _has_nvidia_gpu(), interactive, existing)
    if existing != key and not enough_space(
        key, Path(sys.prefix), interactive, args.yes
    ):
        print("Installation stopped. Free some disk space and run it again.")
        return 1

    try:
        if existing is not None and existing != key:
            print(
                f"Removing the installed {BUILDS[existing]['name']} PyTorch"
                f" build before installing the {BUILDS[key]['name']} build..."
            )
            _run([python, "-m", "pip", "uninstall", "-y", "torch"])
        print(
            f"Installing PyTorch ({BUILDS[key]['name']}, {TORCH_REQUIREMENT});"
            " a version already installed in this range is kept..."
        )
        _run(torch_command(python, key, args.upgrade_torch))
        print("Installing ANNz-rebuilt and its declared runtime dependencies...")
        _run([python, "-m", "pip", "install", "--upgrade", str(repository_root)])
    except subprocess.CalledProcessError as exc:
        print("\nInstallation failed. Check Python compatibility and network access.")
        return int(exc.returncode or 1)

    print("\nInstallation completed.")
    print("Launch the application with:")
    print(f'  "{repository_root / "Run_ANNzPlus.bat"}"  (web app)')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
