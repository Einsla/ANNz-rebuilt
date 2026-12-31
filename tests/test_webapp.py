"""End-to-end tests of the local web app through its HTTP API."""

from __future__ import annotations

import io
import json
import os
import time
import zipfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("torch")

from fastapi.testclient import TestClient  # noqa: E402

from annz_rebuilt.webapp import create_app  # noqa: E402


def _catalogue(rows=300, seed=0) -> bytes:
    rng = np.random.default_rng(seed)
    g, r = rng.uniform(-1, 1, rows), rng.uniform(-1, 1, rows)
    return (
        pd.DataFrame(
            {
                "g": g,
                "r": r,
                "g_err": 0.02,
                "r_err": 0.03,
                "logsigma": 0.5 * g - 0.3 * r + rng.normal(0, 0.1, rows),
            }
        )
        .to_csv(index=False)
        .encode()
    )


def _wait(client, timeout=300):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get("/api/job").json()
        if job["status"] != "running":
            assert job["status"] == "done", job
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def _run(client, url, payload=None, files=None):
    response = client.post(url, json=payload, files=files)
    assert response.status_code == 200, response.text
    if response.json().get("status") == "running":
        return _wait(client)
    return response.json()


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "workspace")) as test_client:
        yield test_client


def _prepare(client):
    data = _catalogue()
    _run(client, "/api/catalogue", files={"file": ("galaxies.csv", data, "text/csv")})
    _run(client, "/api/selection", {"inputs": ["g", "r"], "targets": ["logsigma"]})
    _run(client, "/api/prepare", {"train_percent": 70, "validation_percent": 15})
    _run(client, "/api/network", {"hidden_layers": [6], "hidden_activations": ["tanh"]})
    return data


def test_page_and_empty_state_are_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "Galaxy Neural Network Analysis" in page.text
    assert client.get("/app.js").status_code == 200
    state = client.get("/api/state").json()
    assert state["has_catalogue"] is False and state["has_model"] is False
    # Gaussian output is the default; the safeguards have their defaults.
    assert state["state"]["output_mode"] == "gaussian"
    assert state["state"]["safeguards"] == {
        "sigma_floor": 0.001,
        "mse_warmup_epochs": 0,
        "beta_nll": 0.0,
        "gradient_clip_norm": 5.0,
    }
    assert "vmmin" not in page.text.lower()
    # The step-by-step page: a start screen with three paths, and every step.
    for marker in ("start-train", "open-model", "open-project"):
        assert f'id="{marker}"' in page.text
    for step in (
        "model",
        "data",
        "check",
        "split",
        "network",
        "train",
        "evaluate",
        "predict",
        "save",
    ):
        assert f'id="step-{step}"' in page.text
    # Better committee defaults than 1 member / 10 epochs, with early stopping.
    assert state["training_defaults"] == {
        "members": 5,
        "epochs": 9999,
        "learning_rate": 0.001,
        "early_stopping_patience": 30,
        "early_stopping_min_improvement": 1e-8,
    }
    error = client.post("/api/prepare", json={})
    assert error.status_code == 400 and "Upload" in error.json()["detail"]


def test_modern_committee_flow_through_the_api(client, tmp_path):
    data = _prepare(client)
    state = client.get("/api/state").json()
    assert state["preview"]["columns"][:2] == ["g", "r"]
    assert state["preparation"]["rows_by_split"]["train"] > 150

    _run(client, "/api/analyse", {"rows_per_batch": 1000})
    assert client.get("/api/state").json()["tables"]["correlations"] is not None

    _run(
        client,
        "/api/settings",
        {
            "output_mode": "gaussian",
            "mse_warmup_epochs": 1,
            "error_columns": {"g": "g_err", "r": "r_err"},
            "sigma_input_method": "monte_carlo",
            "mc_draws": 30,
        },
    )
    job = _run(
        client,
        "/api/train",
        {"epochs": 3, "learning_rate": 0.01, "members": 2, "input_noise": True},
    )
    assert job["result"]["completed_epoch"] == 3
    state = client.get("/api/state").json()
    assert state["trained_mode"] == "modern"
    assert state["architecture"]["output_mode"] == "gaussian"
    assert state["state"]["training_config"]["input_noise_columns"] == {
        "g": "g_err",
        "r": "r_err",
    }
    # Trained with input noise: sigma_input is left out of sigma_total.
    assert "include_sigma_input" not in state["state"]["uncertainty"]
    assert state["sigma_input_in_total"]["include"] is False

    _run(client, "/api/evaluate", {"split": "test"})
    report = client.get("/api/state").json()["tables"]["evaluation"]
    assert "coverage_68" in report["columns"]

    job = _run(
        client,
        "/api/predict",
        files={"file": ("new.csv", data, "text/csv")},
    )
    name = job["result"]["file"]
    predictions = pd.read_csv(
        io.BytesIO(client.get(f"/api/download/predictions/{name}").content)
    )
    assert "logsigma_sigma_total" in predictions and len(predictions) == 300
    without_input = np.sqrt(
        predictions["logsigma_sigma_model"] ** 2
        + predictions["logsigma_sigma_learned"] ** 2
    )
    assert np.allclose(predictions["logsigma_sigma_total"], without_input)

    # It is not a setting: an old request field is ignored.
    _run(client, "/api/settings", {"include_sigma_input": True})
    assert client.get("/api/state").json()["sigma_input_in_total"]["include"] is False

    model = client.get("/api/download/model")
    assert model.status_code == 200
    project = client.get("/api/download/project?include_data=true")
    assert project.status_code == 200

    # A fresh server can load the saved model and predict without training.
    with TestClient(create_app(tmp_path / "second")) as other:
        message = _run(
            other,
            "/api/open/model",
            files={"file": ("m.annzmodel", model.content, "application/zip")},
        )
        assert "loaded" in message["message"]
        loaded = other.get("/api/state").json()
        assert loaded["state"]["model_loaded"] is True
        assert loaded["state"]["error_columns"] == {"g": "g_err", "r": "r_err"}
        assert loaded["state"]["uncertainty"]["sigma_input_method"] == "monte_carlo"
        assert loaded["sigma_input_in_total"]["include"] is False
        assert other.post("/api/train", json={}).status_code == 400
        job = _run(other, "/api/predict", files={"file": ("p.csv", data, "text/csv")})
        assert job["result"]["predicted_rows"] == 300

    # And it can reopen the full project, including the catalogue.
    with TestClient(create_app(tmp_path / "third")) as other:
        _run(
            other,
            "/api/open/project",
            files={"file": ("p.zip", project.content, "application/zip")},
        )
        reopened = other.get("/api/state").json()
        assert reopened["has_catalogue"] and reopened["has_model"]
        assert reopened["state"]["output_mode"] == "gaussian"
        assert reopened["state"]["safeguards"]["mse_warmup_epochs"] == 1
        _run(other, "/api/evaluate", {"split": "validation"})


def _open_project_without_its_catalogue(client, app_folder, change=None):
    """Train, save a project ZIP without the catalogue and open it elsewhere."""
    data = _prepare(client)
    _run(client, "/api/train", {"epochs": 2, "learning_rate": 0.01, "members": 1})
    blob = client.get("/api/download/project?include_data=false").content
    if change:
        blob = change(blob)
    other = TestClient(create_app(app_folder))
    files = {"file": ("p.zip", blob, "application/zip")}
    message = _run(other, "/api/open/project", files=files)["message"]
    assert "galaxies.csv" in message
    state = other.get("/api/state").json()
    assert state["has_model"] and not state["has_catalogue"]
    return other, data, state


def test_same_catalogue_keeps_the_model_of_a_reopened_project(client, tmp_path):
    other, data, before = _open_project_without_its_catalogue(client, tmp_path / "b")
    assert before["state"]["missing_catalogue_name"] == "galaxies.csv"

    # Saving it again before the upload still says which catalogue it needs.
    again = other.get("/api/download/project?include_data=false").content
    with zipfile.ZipFile(io.BytesIO(again)) as archive:
        manifest = json.loads(archive.read("project.json"))
    assert manifest["data_source_name"] == "galaxies.csv"
    assert manifest["data_source_sha256"] == before["state"]["catalogue_sha256"]

    # The name does not matter, only the contents.
    files = {"file": ("renamed.csv", data, "text/csv")}
    _run(other, "/api/catalogue", files=files)
    after = other.get("/api/state").json()
    assert after["has_catalogue"] and after["has_model"]
    assert after["state"]["missing_catalogue_name"] is None
    for key in ("preparation", "inputs", "targets", "training_config"):
        assert after["state"][key] == before["state"][key]
    assert after["tables"]["history"] == before["tables"]["history"]
    _run(other, "/api/evaluate", {"split": "test"})


def test_different_catalogue_is_refused_until_confirmed(client, tmp_path):
    other, data, before = _open_project_without_its_catalogue(client, tmp_path / "b")
    different = {"file": ("new.csv", _catalogue(seed=1), "text/csv")}
    response = other.post("/api/catalogue", files=different)
    assert response.status_code == 428
    assert "the data split and the trained model" in response.json()["detail"]
    # Nothing has changed, and the right file is still recognised.
    assert other.get("/api/state").json() == before
    _run(other, "/api/catalogue", files={"file": ("galaxies.csv", data, "text/csv")})
    assert other.get("/api/state").json()["has_model"]

    # The same bytes under the wrong extension would be read as one column.
    wrong = {"file": ("galaxies.tsv", data, "text/csv")}
    assert other.post("/api/catalogue", files=wrong).status_code == 428

    # Confirmed: a new analysis starts, as before.
    _run(other, "/api/catalogue?replace=true", files=different)
    state = other.get("/api/state").json()
    assert state["state"]["catalogue_name"] == "new.csv"
    assert not state["has_model"] and state["preparation"] is None
    # With nothing left to lose there is no question.
    _run(other, "/api/catalogue", files={"file": ("galaxies.csv", data, "text/csv")})


def test_project_without_a_fingerprint_asks_before_clearing(client, tmp_path):
    def forget_fingerprint(blob):
        out = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(blob)) as old, zipfile.ZipFile(out, "w") as new:
            for name in old.namelist():
                content = old.read(name)
                if name == "project.json":
                    manifest = json.loads(content)
                    manifest["data_source_sha256"] = None
                    content = json.dumps(manifest).encode()
                new.writestr(name, content)
        return out.getvalue()

    other, data, _ = _open_project_without_its_catalogue(
        client, tmp_path / "b", forget_fingerprint
    )
    files = {"file": ("galaxies.csv", data, "text/csv")}
    response = other.post("/api/catalogue", files=files)
    assert response.status_code == 428
    assert "cannot be checked" in response.json()["detail"]
    assert other.get("/api/state").json()["has_model"]


def test_point_baseline_continues_and_settings_changes_clear_the_model(client):
    _prepare(client)
    _run(client, "/api/settings", {"output_mode": "point"})
    once = {"epochs": 2, "learning_rate": 0.01, "members": 1}
    first = _run(client, "/api/train", once)
    second = _run(client, "/api/train", once)
    assert first["result"]["completed_epoch"] == 2
    assert second["result"]["completed_epoch"] == 4
    _run(client, "/api/evaluate", {"split": "test"})
    assert client.get("/api/state").json()["has_model"]

    # Changing the network shape makes the trained weights unusable.
    _run(client, "/api/network", {"hidden_layers": [4, 4]})
    state = client.get("/api/state").json()
    assert not state["has_model"] and state["tables"]["evaluation"] is None
    assert state["architecture"]["hidden_activations"] == ["tanh", "tanh"]


def test_optimisation_and_legacy_committee(client):
    _prepare(client)
    job = _run(
        client,
        "/api/optimise",
        {
            "activation_choices": [["tanh", "relu"]],
            "learning_rates": [0.01],
            "max_epochs": 2,
            "patience": 2,
        },
    )
    assert job["result"]["activations"][0] in {"tanh", "relu"}
    state = client.get("/api/state").json()
    assert len(state["tables"]["optimisation"]["rows"]) == 2
    # The comparison picks the network; Train then trains it fully.
    assert not state["has_model"]
    _run(client, "/api/train", {"epochs": 2, "members": 1})
    assert client.get("/api/state").json()["trained_mode"] == "modern"
    _run(client, "/api/evaluate", {"split": "test"})
    assert (
        "coverage_68"
        in client.get("/api/state").json()["tables"]["evaluation"]["columns"]
    )

    # Switching to the point baseline clears the Gaussian model.
    _run(client, "/api/settings", {"output_mode": "point"})
    assert not client.get("/api/state").json()["has_model"]
    _run(client, "/api/train", {"epochs": 1, "members": 3})
    _run(client, "/api/evaluate", {"split": "test"})
    report = client.get("/api/state").json()["tables"]["evaluation"]
    assert "mean_committee_std" in report["columns"]


def test_jobs_can_be_stopped(client):
    _prepare(client)
    response = client.post(
        "/api/train",
        json={"epochs": 2000, "learning_rate": 0.01, "early_stopping_patience": 0},
    )
    assert response.json()["status"] == "running"
    assert client.post("/api/prepare", json={}).status_code == 409
    client.post("/api/job/cancel")
    deadline = time.time() + 60
    while client.get("/api/job").json()["status"] == "running":
        assert time.time() < deadline
        time.sleep(0.05)
    assert client.get("/api/job").json()["status"] == "cancelled"
    assert not client.get("/api/state").json()["has_model"]


def test_health_check_compares_point_and_gaussian(client):
    _prepare(client)
    job = _run(client, "/api/compare", {"epochs": 3, "learning_rate": 0.01})
    assert "warnings" in job["result"]
    state = client.get("/api/state").json()
    table = state["tables"]["comparison"]
    assert table["columns"][:2] == ["target", "model"]
    assert [row[1] for row in table["rows"]] == ["point (baseline)", "gaussian"]
    assert isinstance(state["state"]["comparison_warnings"], list)
    # The health check never replaces the trained model.
    assert not state["has_model"]


def test_settings_validate_output_and_safeguards(client):
    assert (
        client.post("/api/settings", json={"output_mode": "vmmin"}).status_code == 400
    )
    assert client.post("/api/settings", json={"beta_nll": 2}).status_code == 422
    _run(client, "/api/settings", {"beta_nll": 0.5, "gradient_clip_norm": 0})
    safeguards = client.get("/api/state").json()["state"]["safeguards"]
    assert safeguards["beta_nll"] == 0.5 and safeguards["gradient_clip_norm"] == 0


def test_lr_scheduler_settings_training_and_saving(client):
    _prepare(client)
    state = client.get("/api/state").json()["state"]
    assert state["lr_scheduler"] == {
        "enabled": True,
        "factor": 0.5,
        "patience": 10,
        "min_lr": 1e-6,
        "use_in_search": False,
    }
    assert (
        client.post("/api/settings", json={"lr_scheduler": {"factor": 1.5}}).status_code
        == 422
    )
    # min_lr above the learning rate is refused before a job starts.
    _run(client, "/api/settings", {"lr_scheduler": {"enabled": True, "min_lr": 0.1}})
    response = client.post(
        "/api/train", json={"epochs": 1, "learning_rate": 0.01, "members": 1}
    )
    assert response.status_code == 400
    assert "minimum learning rate" in response.json()["detail"]

    _run(
        client,
        "/api/settings",
        {"lr_scheduler": {"min_lr": 1e-5, "patience": 1, "factor": 0.2}},
    )
    _run(client, "/api/train", {"epochs": 4, "learning_rate": 0.01, "members": 1})
    state = client.get("/api/state").json()
    history = state["tables"]["history"]
    assert "learning_rate" in history["columns"]
    assert state["state"]["training_config"]["lr_scheduler"] == {
        "factor": 0.2,
        "patience": 1,
        "min_lr": 1e-5,
        "min_improvement": 1e-8,
    }
    assert state["state"]["training_notes"] == []

    # The settings travel with a saved project and come back on opening it.
    project = client.get("/api/download/project?settings_only=true").content
    _run(client, "/api/settings", {"lr_scheduler": {"enabled": False}})
    _run(
        client,
        "/api/open/project",
        files={"file": ("p.zip", project, "application/zip")},
    )
    restored = client.get("/api/state").json()["state"]["lr_scheduler"]
    assert restored["enabled"] is True and restored["patience"] == 1

    # And with a model bundle.
    bundle = client.get("/api/download/model").content
    _run(client, "/api/settings", {"lr_scheduler": {"enabled": False}})
    _run(
        client,
        "/api/open/model",
        files={"file": ("m.annzmodel", bundle, "application/zip")},
    )
    state = client.get("/api/state").json()["state"]
    assert state["lr_scheduler"]["enabled"] is True
    assert state["training_config"]["lr_scheduler"]["factor"] == 0.2


def test_older_workspaces_get_the_scheduler_switched_on(tmp_path):
    import json

    from annz_rebuilt.webapp.workspace import Workspace

    folder = tmp_path / "old"
    folder.mkdir()
    # A workspace saved before 5.5.0: no state_version, scheduler off.
    (folder / "state.json").write_text(
        json.dumps(
            {
                "lr_scheduler": {"enabled": False, "patience": 7},
                "uncertainty": {"include_sigma_input": False},
            }
        ),
        encoding="utf-8",
    )
    workspace = Workspace(folder)
    assert workspace.state["lr_scheduler"]["enabled"] is True
    assert workspace.state["lr_scheduler"]["patience"] == 7
    assert workspace.state["state_version"] == 4
    # sigma_input in sigma_total is no longer a saved choice.
    assert "include_sigma_input" not in workspace.state["uncertainty"]

    # Once saved by 5.5.0, switching it off is remembered.
    workspace.state["lr_scheduler"]["enabled"] = False
    workspace.save()
    assert Workspace(folder).state["lr_scheduler"]["enabled"] is False


def test_search_uses_scheduler_only_when_asked(client):
    _prepare(client)
    search = {
        "activation_choices": [["tanh"]],
        "learning_rates": [0.01],
        "max_epochs": 3,
        "patience": 2,
    }
    _run(client, "/api/settings", {"lr_scheduler": {"enabled": True, "patience": 1}})
    job = _run(client, "/api/optimise", search)
    state = client.get("/api/state").json()["state"]
    assert state["training_config"]["lr_scheduler"] is None
    # The search's short run is not a Train setting (the form keeps its defaults).
    assert "additional_epochs" not in state["training_config"]
    # Each epoch's progress message shows the learning rate in use.
    assert any(
        "epoch 1" in line and "learning rate 0.01" in line for line in job["log"]
    )

    _run(client, "/api/settings", {"lr_scheduler": {"use_in_search": True}})
    _run(client, "/api/optimise", search)
    state = client.get("/api/state").json()["state"]
    assert state["training_config"]["lr_scheduler"]["patience"] == 1


def test_training_stops_early_and_reports_best_epochs(client):
    _prepare(client)
    job = _run(
        client,
        "/api/train",
        {
            "epochs": 400,
            "learning_rate": 0.05,
            "members": 2,
            "early_stopping_patience": 3,
        },
    )
    result = job["result"]
    assert result["stopped_early"] is True
    assert result["completed_epoch"] < 400
    assert len(result["best_epochs"]) == 2
    state = client.get("/api/state").json()["state"]
    assert state["training_config"]["early_stopping_patience"] == 3
    for member in state["training_config"]["committee_members"]:
        assert member["completed_epoch"] < 400
        assert member["best_epoch"] <= member["completed_epoch"]

    # 0 switches early stopping off: every epoch is run.
    job = _run(
        client,
        "/api/train",
        {"epochs": 5, "members": 1, "early_stopping_patience": 0},
    )
    assert job["result"]["completed_epoch"] == 5
    assert job["result"]["stopped_early"] is False
    assert any(
        "epoch 1:" in line and "; learning rate 0.001" in line for line in job["log"]
    )
    state = client.get("/api/state").json()["state"]
    assert state["training_config"]["early_stopping_patience"] is None


def test_early_stopping_is_switched_off_without_a_validation_split(client):
    data = _catalogue()
    _run(client, "/api/catalogue", files={"file": ("galaxies.csv", data, "text/csv")})
    _run(client, "/api/selection", {"inputs": ["g", "r"], "targets": ["logsigma"]})
    _run(client, "/api/prepare", {"train_percent": 80, "validation_percent": 0})
    _run(client, "/api/network", {"hidden_layers": [4], "hidden_activations": ["tanh"]})
    job = _run(client, "/api/train", {"epochs": 3, "members": 1})
    assert job["result"]["completed_epoch"] == 3
    state = client.get("/api/state").json()["state"]
    assert state["training_config"]["early_stopping_patience"] is None
    assert any("Early stopping switched off" in n for n in state["training_notes"])


def test_evaluate_needs_test_rows(client):
    data = _catalogue()
    _run(client, "/api/catalogue", files={"file": ("galaxies.csv", data, "text/csv")})
    _run(client, "/api/selection", {"inputs": ["g", "r"], "targets": ["logsigma"]})
    _run(client, "/api/prepare", {"train_percent": 85, "validation_percent": 15})
    _run(client, "/api/network", {"hidden_layers": [4], "hidden_activations": ["tanh"]})
    _run(client, "/api/train", {"epochs": 2, "members": 1})
    response = client.post("/api/evaluate", json={"split": "test"})
    assert response.status_code == 400
    assert "test split has no rows" in response.json()["detail"]


def test_auto_activation_layers_and_stale_search_results(client):
    _prepare(client)
    state = client.get("/api/state").json()["state"]
    assert state["auto_activations"] is None
    bad = {"hidden_layers": [6], "auto_activations": [True, False]}
    assert client.post("/api/network", json=bad).status_code == 400

    # Layer 1 is Auto (its activation is a placeholder), layer 2 is fixed.
    _run(
        client,
        "/api/network",
        {
            "hidden_layers": [6, 3],
            "hidden_activations": ["tanh", "relu"],
            "auto_activations": [True, False],
        },
    )
    assert client.get("/api/state").json()["state"]["auto_activations"] == [
        True,
        False,
    ]
    search = {
        "activation_choices": [["tanh", "leaky_relu"], ["relu"]],
        "learning_rates": [0.01],
        "max_epochs": 2,
        "patience": 2,
    }
    _run(client, "/api/optimise", search)
    state = client.get("/api/state").json()
    assert state["tables"]["optimisation"] is not None
    assert state["state"]["hidden_activations"][1] == "relu"
    # The comparison resolved the Auto layer.
    assert state["state"]["auto_activations"] is None

    # Same network: the comparison result still applies.
    same = {
        "hidden_layers": [6, 3],
        "hidden_activations": state["state"]["hidden_activations"],
    }
    _run(client, "/api/network", same)
    assert client.get("/api/state").json()["tables"]["optimisation"] is not None
    # Marking a layer Auto again: the old result no longer applies.
    _run(client, "/api/network", {**same, "auto_activations": [True, False]})
    state = client.get("/api/state").json()
    assert state["tables"]["optimisation"] is None
    assert state["state"]["auto_activations"] == [True, False]
    # New layer sizes also clear Auto flags and activations.
    _run(client, "/api/network", {"hidden_layers": [4]})
    state = client.get("/api/state").json()["state"]
    assert state["hidden_activations"] is None and state["auto_activations"] is None


def test_candidate_comparison_saves_and_reuses_results(client, tmp_path):
    _prepare(client)
    candidates = [
        {"hidden_layers": [4], "activations": [["tanh", "relu"]]},
        {"hidden_layers": [4, 3], "activations": [["tanh"], ["tanh"]]},
    ]
    rows = [
        {"hidden_layers": [4], "activations": ["auto"]},
        {"hidden_layers": [4, 3], "activations": ["tanh", "tanh"]},
    ]
    search = {
        "candidates": candidates,
        "network_candidates": rows,
        "learning_rates": [0.01],
        "max_epochs": 2,
        "patience": 2,
    }
    job = _run(client, "/api/optimise", search)
    assert job["result"]["trained"] == 3 and job["result"]["reused"] == 0
    state = client.get("/api/state").json()
    assert state["saved_candidate_results"] == 3
    # Every candidate has its own live curve and figures.
    networks = job["live"]["networks"]
    assert [n["name"] for n in networks] == [
        "4 (tanh), learning rate 0.01",
        "4 (relu), learning rate 0.01",
        "4-3 (tanh / tanh), learning rate 0.01",
    ]
    assert {n["status"] for n in networks} <= {"finished", "stopped_early"}
    assert sorted(p[:2] for p in job["live"]["points"]) == [
        [n["member"], e] for n in networks for e in range(1, n["epoch"] + 1)
    ]
    assert state["state"]["network_candidates"] == rows
    table = state["tables"]["optimisation"]
    result = table["columns"].index("result")
    assert {row[result] for row in table["rows"]} == {"trained"}
    # The winner becomes the network, with no model until Train.
    winner = job["result"]
    assert state["state"]["hidden_layers"] == winner["hidden_layers"]
    assert not state["has_model"]
    folder = tmp_path / "workspace" / "candidates"
    files = sorted(p.name for p in folder.glob("*.json"))
    assert len(files) == 3 and any(
        name.startswith("4-3_tanh-tanh_lr0.01_") for name in files
    )
    record = json.loads((folder / files[0]).read_text())
    assert record["identity"]["catalogue_sha256"] == state["state"]["catalogue_sha256"]

    # Same comparison plus one new candidate: only the new one is trained.
    more = {
        **search,
        "candidates": candidates + [{"hidden_layers": [2], "activations": [["tanh"]]}],
    }
    job = _run(client, "/api/optimise", more)
    networks = job["live"]["networks"]
    assert [n["status"] == "saved" for n in networks] == [True, True, True, False]
    assert {p[0] for p in job["live"]["points"]} == {4}
    assert job["result"]["trained"] == 1 and job["result"]["reused"] == 3
    assert any("using the saved result" in line for line in job["log"])
    table = client.get("/api/state").json()["tables"]["optimisation"]
    assert sorted(row[result] for row in table["rows"]) == [
        "saved",
        "saved",
        "saved",
        "trained",
    ]

    # Other search settings: nothing is reused.
    job = _run(client, "/api/optimise", {**search, "max_epochs": 3})
    assert job["result"]["reused"] == 0

    # The project ZIP carries the saved results; opening it restores them,
    # and a reset keeps the folder.
    blob = client.get("/api/download/project").content
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        saved = [n for n in archive.namelist() if n.startswith("candidates/")]
    assert len(saved) == 7
    for item in folder.glob("*.json"):
        item.unlink()
    _run(
        client, "/api/open/project", files={"file": ("p.zip", blob, "application/zip")}
    )
    assert len(list(folder.glob("*.json"))) == 7
    _run(client, "/api/reset")
    assert len(list(folder.glob("*.json"))) == 7


def test_candidate_comparison_rejects_bad_candidates(client):
    _prepare(client)
    base = {"learning_rates": [0.01], "max_epochs": 1, "patience": 1}
    bad = [
        [{"hidden_layers": [4], "activations": [["nope"]]}],
        [{"hidden_layers": [4, 2], "activations": [["tanh"]]}],
        [{"hidden_layers": [0], "activations": [["tanh"]]}],
        [{"hidden_layers": [4], "activations": [[]]}],
    ]
    for candidates in bad:
        response = client.post("/api/optimise", json={**base, "candidates": candidates})
        assert response.status_code == 400, candidates
    many = [{"hidden_layers": [n], "activations": [["tanh"]]} for n in range(1, 26)]
    response = client.post("/api/optimise", json={**base, "candidates": many})
    assert response.status_code == 400
    assert "maximum" in response.json()["detail"]


def test_auto_layers_from_older_versions_are_migrated(tmp_path):
    from annz_rebuilt.webapp.workspace import Workspace

    def load(name, state, files=()):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "state.json").write_text(
            json.dumps({"state_version": 3, **state}), encoding="utf-8"
        )
        for file in files:
            (folder / file).write_text("x", encoding="utf-8")
        return Workspace(folder).state

    old = {
        "hidden_layers": [6, 3],
        "hidden_activations": ["tanh", "relu"],
        "auto_activations": [True, False],
        "network_candidates": [
            {"hidden_layers": [6, 3], "activations": ["auto", "relu"]}
        ],
    }
    # Never searched: the Auto layer was only a placeholder, so the network
    # must be confirmed again.
    state = load("placeholder", old)
    assert state["auto_activations"] is None
    assert state["hidden_activations"] is None
    assert state["network_candidates"][0]["activations"] == ["tanh", "relu"]
    assert state["state_version"] == 4
    # Already searched (or trained): the chosen activations are kept.
    state = load("searched", old, files=["optimisation.csv"])
    assert state["auto_activations"] is None
    assert state["hidden_activations"] == ["tanh", "relu"]


def test_row_filters_preview_apply_export_and_project(client):
    data = _catalogue(rows=400, seed=4)
    _run(client, "/api/catalogue", files={"file": ("galaxies.csv", data, "text/csv")})
    _run(client, "/api/selection", {"inputs": ["g", "r"], "targets": ["logsigma"]})
    frame = pd.read_csv(io.BytesIO(data))
    filters = [{"column": "g", "min": -0.5, "max": 0.5}, {"column": "r", "min": 0}]
    preview = client.post("/api/filters/preview", json={"filters": filters}).json()
    inside_g = frame["g"].between(-0.5, 0.5)
    inside_r = frame["r"] >= 0
    assert preview["removed"] == [int((~inside_g).sum()), int((~inside_r).sum())]
    assert preview["kept_rows"] == int((inside_g & inside_r).sum())
    assert preview["applied"] is False
    _run(client, "/api/filters", {"filters": filters})
    assert client.post("/api/filters/preview", json={"filters": filters}).json()["applied"]

    exported = client.get("/api/download/catalogue")
    assert "galaxies_filtered.csv" in exported.headers["content-disposition"]
    assert len(pd.read_csv(io.BytesIO(exported.content))) == preview["kept_rows"]

    _run(
        client,
        "/api/prepare",
        {"train_percent": 33, "validation_percent": 33, "stratify_column": "logsigma"},
    )
    prep = client.get("/api/state").json()["preparation"]
    assert prep["kept_rows"] == preview["kept_rows"]
    assert prep["split_method"] == "stratified"
    counts = prep["rows_by_split"]
    assert max(counts.values()) - min(counts.values()) <= 1
    assert prep["split_check"][-1]["role"] == "target, stratify"

    # Changing the filters clears the split; the project ZIP keeps them.
    _run(client, "/api/filters", {"filters": filters[:1]})
    assert client.get("/api/state").json()["preparation"] is None
    _run(client, "/api/network", {"hidden_layers": [4], "hidden_activations": ["tanh"]})
    blob = client.get("/api/download/project?include_data=true").content
    _run(client, "/api/reset")
    _run(client, "/api/open/project", files={"file": ("p.zip", blob, "application/zip")})
    restored = client.get("/api/state").json()["state"]["row_filters"]
    assert restored == [{"column": "g", "min": -0.5, "max": 0.5}]


def test_split_percentages_below_fifty_are_allowed(client):
    data = _catalogue()
    _run(client, "/api/catalogue", files={"file": ("galaxies.csv", data, "text/csv")})
    _run(client, "/api/selection", {"inputs": ["g", "r"], "targets": ["logsigma"]})
    response = client.post("/api/prepare", json={"train_percent": 60, "validation_percent": 50})
    assert response.status_code == 400
    _run(client, "/api/prepare", {"train_percent": 34, "validation_percent": 33})
    prep = client.get("/api/state").json()["preparation"]
    assert prep["split_method"] == "exact" and prep["usable_rows"] == 300


def test_data_check_records_the_filters_it_used(client):
    data = _catalogue(rows=200, seed=5)
    _run(client, "/api/catalogue", files={"file": ("galaxies.csv", data, "text/csv")})
    _run(client, "/api/selection", {"inputs": ["g", "r"], "targets": ["logsigma"]})
    filters = [{"column": "g", "min": 0.0, "max": 0.5}]
    _run(client, "/api/filters", {"filters": filters})
    _run(client, "/api/analyse", {"rows_per_batch": 1000})
    state = client.get("/api/state").json()
    assert state["state"]["quality_row_filters"] == filters
    quality = state["tables"]["quality"]
    row = next(r for r in quality["rows"] if r[0] == "g")
    minimum = row[quality["columns"].index("minimum")]
    maximum = row[quality["columns"].index("maximum")]
    assert 0.0 <= minimum and maximum <= 0.5


def test_changing_filters_keeps_the_check_until_it_runs_again(client):
    # The page keeps the quality table (with its filter funnels) on screen
    # while it checks the newly kept rows; the recorded filters show it is
    # out of date until then.
    data = _catalogue(rows=200, seed=6)
    _run(client, "/api/catalogue", files={"file": ("galaxies.csv", data, "text/csv")})
    _run(client, "/api/selection", {"inputs": ["g", "r"], "targets": ["logsigma"]})
    _run(client, "/api/analyse", {"rows_per_batch": 1000})
    filters = [{"column": "g", "min": 0.0, "max": None}]
    _run(client, "/api/filters", {"filters": filters})
    state = client.get("/api/state").json()
    assert state["tables"]["quality"] is not None
    assert state["state"]["quality_row_filters"] == []
    assert state["state"]["row_filters"] == filters
    _run(client, "/api/analyse", {"rows_per_batch": 1000})
    assert client.get("/api/state").json()["state"]["quality_row_filters"] == filters


def test_error_status_is_saved_checked_and_trimmed(client):
    data = _catalogue(rows=50, seed=7)
    _run(client, "/api/catalogue", files={"file": ("galaxies.csv", data, "text/csv")})
    _run(client, "/api/selection", {"inputs": ["g", "r"], "targets": ["logsigma"]})
    columns = client.get("/api/state").json()["state"]["columns"]
    spare = [c for c in columns if c not in ("g", "r", "logsigma")][0]
    status = {"g": "suggested", "r": "confirmed"}
    _run(client, "/api/settings", {"error_columns": {"g": spare}, "error_status": status})
    state = client.get("/api/state").json()["state"]
    assert state["error_status"] == status and state["error_columns"] == {"g": spare}
    assert client.post("/api/settings", json={"error_status": {"g": "maybe"}}).status_code >= 400
    assert client.post("/api/settings", json={"error_status": {"logsigma": "confirmed"}}).status_code >= 400
    # Dropping an input drops its status too.
    _run(client, "/api/selection", {"inputs": ["g"], "targets": ["logsigma"]})
    assert client.get("/api/state").json()["state"]["error_status"] == {"g": "suggested"}


def test_training_job_reports_a_live_loss_curve(client):
    _prepare(client)
    assert "live" not in client.get("/api/job").json()  # the split job has none
    job = _run(client, "/api/train", {"epochs": 3, "members": 2})
    live = job["live"]
    points = [dict(zip(live["columns"], row)) for row in live["points"]]
    assert live["together"] and live["finished"] == 2
    assert [(p["member"], p["epoch"]) for p in points] == [
        (m, e) for e in (1, 2, 3) for m in (1, 2)
    ]
    points.sort(key=lambda p: p["member"])  # the history lists network 1 first
    # The live curve is the history that is kept afterwards.
    history = client.get("/api/state").json()["tables"]["history"]
    column = history["columns"].index("validation_loss")
    assert [p["validation_loss"] for p in points] == pytest.approx(
        [row[column] for row in history["rows"]]
    )
    assert len(client.get("/api/job?since=5").json()["live"]["points"]) == 1
    _run(client, "/api/evaluate", {"split": "test"})
    assert "live" not in client.get("/api/job").json()


def test_compare_candidates_default_epochs_agree(client):
    # The page always sends its own box, so its default must match the server's.
    from annz_rebuilt.webapp.server import OptimiseBody

    assert OptimiseBody().max_epochs == 2000
    assert 'id="search-epochs" value="2000"' in client.get("/").text
    assert OptimiseBody().min_improvement == 1e-8
    assert OptimiseBody().patience == 30
    assert 'id="search-patience" value="30"' in client.get("/").text
    assert 'id="search-min-improvement" value="0.00000001"' in client.get("/").text


def test_the_page_knows_the_safeguard_defaults(client):
    import re

    from annz_rebuilt.webapp.workspace import DEFAULT_STATE

    text = re.search(r"SAFEGUARD_DEFAULTS = {(.*?)}", client.get("/app.js").text)[1]
    pairs = (pair.split(":") for pair in text.split(","))
    defaults = {name.strip(): float(value) for name, value in pairs}
    assert defaults == DEFAULT_STATE["safeguards"]


def test_page_files_are_always_rechecked(client):
    # After an update the browser must not keep an old style.css or app.js.
    # "no-cache" makes it ask first; an unchanged file comes back as a 304.
    for name in ("/", "/style.css", "/app.js"):
        response = client.get(name)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-cache"
        again = client.get(name, headers={"If-None-Match": response.headers["etag"]})
        assert again.status_code == 304


def test_predictions_are_listed_only_with_their_model(client, tmp_path):
    def predict():
        files = {"file": ("new.csv", data, "text/csv")}
        return _run(client, "/api/predict", files=files)["result"]["file"]

    def listed():
        state = client.get("/api/state").json()
        return state["predictions"], state["other_predictions"]

    data = _prepare(client)
    _run(client, "/api/train", {"epochs": 2, "members": 1})
    first = predict()
    assert listed() == ([first], 0)
    model = client.get("/api/download/model").content
    project = client.get("/api/download/project").content

    # Another model on the same catalogue, then another catalogue.
    _run(client, "/api/train", {"epochs": 3, "members": 1})
    assert listed() == ([], 1)
    second = predict()
    assert listed() == ([second], 1)
    other = {"file": ("other.csv", _catalogue(seed=1), "text/csv")}
    _run(client, "/api/catalogue?replace=true", files=other)
    assert listed() == ([], 2)

    # A new project starts empty; the files themselves are kept.
    _run(client, "/api/reset")
    assert listed() == ([], 2)
    assert (tmp_path / "workspace" / "predictions" / first).exists()

    # Opening the model or the project brings its own predictions back.
    for url, blob in (("model", model), ("project", project)):
        _run(client, "/api/reset")
        files = {"file": ("saved.zip", blob, "application/zip")}
        _run(client, f"/api/open/{url}", files=files)
        assert listed() == ([first], 1)


def test_predictions_from_older_versions_are_matched_by_time(tmp_path):
    from annz_rebuilt.webapp.workspace import Workspace

    folder = tmp_path / "predictions"
    folder.mkdir()
    (tmp_path / "checkpoint.bin").write_bytes(b"model")
    os.utime(tmp_path / "checkpoint.bin", (1000, 1000))
    for name, when in (("1", 900), ("2", 1100)):
        for kind in ("predictions", "pdf"):
            (folder / f"{kind}_{name}.csv").write_text("x")
            os.utime(folder / f"{kind}_{name}.csv", (when, when))
    expected = (["predictions_2.csv"], ["pdf_2.csv"], 1)
    assert Workspace(tmp_path).prediction_files() == expected
    assert Workspace(tmp_path).prediction_files() == expected  # and remembered
