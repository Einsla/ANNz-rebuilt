from __future__ import annotations

import importlib.util
import subprocess
from collections import namedtuple
from pathlib import Path
from unittest.mock import patch

INSTALLER_PATH = (
    Path(__file__).resolve().parents[1] / "installation" / "windows" / "install.py"
)
SPEC = importlib.util.spec_from_file_location("annz_windows_installer", INSTALLER_PATH)
assert SPEC is not None and SPEC.loader is not None
INSTALLER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INSTALLER)


def test_installer_selects_nvidia_when_nvidia_smi_finds_gpu():
    result = subprocess.CompletedProcess(
        args=["nvidia-smi", "-L"], returncode=0, stdout="GPU 0: NVIDIA RTX", stderr=""
    )
    with patch.object(INSTALLER.subprocess, "run", return_value=result):
        assert INSTALLER._has_nvidia_gpu() is True


def test_installer_falls_back_when_nvidia_smi_fails():
    result = subprocess.CompletedProcess(
        args=["nvidia-smi", "-L"], returncode=1, stdout="", stderr="not found"
    )
    with patch.object(INSTALLER.subprocess, "run", return_value=result):
        assert INSTALLER._has_nvidia_gpu() is False


def test_installer_falls_back_when_nvidia_smi_is_missing():
    with patch.object(INSTALLER.subprocess, "run", side_effect=OSError):
        assert INSTALLER._has_nvidia_gpu() is False


def test_installer_uses_cpu_without_asking_when_no_nvidia_gpu():
    with patch.object(INSTALLER, "_ask", side_effect=AssertionError("asked")):
        assert INSTALLER.choose_build(None, False, True) == "cpu"


def test_installer_command_line_choice_wins():
    assert INSTALLER.choose_build("gpu", False, False) == "gpu"
    assert INSTALLER.choose_build("cpu", True, True) == "cpu"


def test_installer_defaults_to_cpu_when_user_presses_enter():
    with patch.object(INSTALLER, "_ask", return_value=""):
        assert INSTALLER.choose_build(None, True, True) == "cpu"


def test_installer_installs_gpu_when_user_types_2():
    with patch.object(INSTALLER, "_ask", return_value="2"):
        assert INSTALLER.choose_build(None, True, True) == "gpu"


def test_installer_uses_cpu_when_it_cannot_ask():
    assert INSTALLER.choose_build(None, True, False) == "cpu"


def _usage(free_gb):
    usage = namedtuple("usage", "total used free")
    return usage(100 * INSTALLER.GB, 0, free_gb * INSTALLER.GB)


def test_installer_space_check_passes_with_enough_space(tmp_path):
    with patch.object(INSTALLER.shutil, "disk_usage", return_value=_usage(50)):
        assert INSTALLER.enough_space("gpu", tmp_path, True, False) is True


def test_installer_space_check_asks_when_low(tmp_path):
    with patch.object(INSTALLER.shutil, "disk_usage", return_value=_usage(5)):
        with patch.object(INSTALLER, "_ask", return_value=""):
            assert INSTALLER.enough_space("gpu", tmp_path, True, False) is False
        with patch.object(INSTALLER, "_ask", return_value="y"):
            assert INSTALLER.enough_space("gpu", tmp_path, True, False) is True
        assert INSTALLER.enough_space("cpu", tmp_path, False, False) is True
        assert INSTALLER.enough_space("gpu", tmp_path, False, True) is True
