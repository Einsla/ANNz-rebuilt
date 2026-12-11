"""The compute-device setting (Auto / CPU / GPU) in the web app."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from annz_rebuilt.webapp import create_app, server  # noqa: E402

CPU_ONLY = {"gpu_build": False, "gpu_available": False, "gpu_name": None}
WITH_GPU = {"gpu_build": True, "gpu_available": True, "gpu_name": "NVIDIA RTX"}


def _client(tmp_path, monkeypatch, info):
    monkeypatch.setattr(server, "device_info", lambda: dict(info))
    monkeypatch.setattr(server, "device_info_if_ready", lambda: dict(info))
    return TestClient(create_app(tmp_path))


def test_default_is_auto_and_cpu_only_install_uses_cpu(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch, CPU_ONLY)
    device = client.get("/api/state").json()["device"]
    assert device["setting"] == "auto"
    assert device["uses"] == "cpu"
    assert device["gpu_build"] is False


def test_gpu_cannot_be_chosen_without_a_gpu(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch, CPU_ONLY)
    response = client.post("/api/device", json={"device": "cuda"})
    assert response.status_code == 400
    assert "GPU" in response.json()["detail"]
    assert client.post("/api/device", json={"device": "tpu"}).status_code == 400
    assert client.post("/api/device", json={"device": "cpu"}).status_code == 200


def test_choice_is_saved_and_survives_reset(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch, WITH_GPU)
    assert client.get("/api/state").json()["device"]["uses"] == "cuda"
    assert client.post("/api/device", json={"device": "cpu"}).status_code == 200
    assert client.get("/api/state").json()["device"]["uses"] == "cpu"
    client.post("/api/reset")
    again = TestClient(create_app(tmp_path)).get("/api/state").json()["device"]
    assert again["setting"] == "cpu"


def test_saved_gpu_choice_falls_back_when_gpu_is_gone(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch, WITH_GPU)
    assert client.post("/api/device", json={"device": "cuda"}).status_code == 200
    client = _client(tmp_path, monkeypatch, CPU_ONLY)
    device = client.get("/api/state").json()["device"]
    assert device["setting"] == "auto"
    assert device["saved_setting"] == "cuda"
    assert device["uses"] == "cpu"


def test_page_does_not_wait_for_pytorch(tmp_path, monkeypatch):
    """While PyTorch is still loading, /api/state answers at once with
    "checking" and GET /api/device gives the full answer."""
    monkeypatch.setattr(server, "device_info", lambda: dict(WITH_GPU))
    monkeypatch.setattr(server, "device_info_if_ready", lambda: None)
    client = TestClient(create_app(tmp_path))
    device = client.get("/api/state").json()["device"]
    assert device["checking"] is True
    assert device["setting"] == "auto"
    answer = client.get("/api/device").json()
    assert answer["uses"] == "cuda"
    assert answer["gpu_name"] == "NVIDIA RTX"


def test_ready_image_for_the_loading_screen(tmp_path):
    response = TestClient(create_app(tmp_path)).get("/api/ready")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/gif"
    assert response.content.startswith(b"GIF89a")
    assert response.headers["cache-control"] == "no-store"
