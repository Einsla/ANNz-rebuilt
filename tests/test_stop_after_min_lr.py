"""Early stopping that starts counting at the minimum learning rate."""

from __future__ import annotations

import io
import json
import time
import warnings
import zipfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from annz_rebuilt import (  # noqa: E402
    NetworkStructure,
    fit_data_preparation,
    train_model,
)
from annz_rebuilt.committee import train_committee  # noqa: E402
from annz_rebuilt.optimisation import run_candidate_search  # noqa: E402

# From 0.008 the rate reaches its minimum of 0.001 after three halvings.
SCHEDULER = {"factor": 0.5, "patience": 1, "min_lr": 0.001}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    g, r = rng.uniform(-1, 1, 300), rng.uniform(-1, 1, 300)
    target = 0.5 * g - 0.3 * r + rng.normal(0, 0.2, 300)
    source = pd.DataFrame({"g": g, "r": r, "y": target}).to_csv(index=False).encode()
    preparation = fit_data_preparation(
        io.BytesIO(source), ["g", "r"], ["y"], batch_size=32, random_seed=3
    )
    return source, preparation


def _train(data, train=train_model, **more):
    source, preparation = data
    network = NetworkStructure(("g", "r"), ("y",), (5,)).with_activations(
        ("tanh",), "gaussian"
    )
    options = {
        "epochs": 300,
        "learning_rate": 0.008,
        "early_stopping_patience": 3,
        "early_stopping_min_improvement": 0.01,
        "early_stopping_after_min_lr": True,
        "lr_scheduler": SCHEDULER,
    }
    return train(
        io.BytesIO(source), network, preparation, device="cpu", **{**options, **more}
    )


def _check_events(events, patience=3, minimum=0.001):
    waiting = [e["epochs_without_improvement"] is None for e in events]
    assert waiting == [e["learning_rate"] > minimum for e in events]
    counts = [e["epochs_without_improvement"] for e in events if e["learning_rate"] <= minimum]
    assert counts[0] in (0, 1)
    assert counts[-1] == patience and max(counts[:-1]) < patience


def test_counts_only_at_the_minimum_rate(data):
    events, states = [], []
    whole = _train(data, on_epoch=events.append, on_run_state=states.append)
    assert whole["stopped_early"]
    _check_events(events)

    # Up to where it stops, the usual rule trains exactly the same epochs.
    usual = _train(data, early_stopping_after_min_lr=False)
    epochs = usual["completed_epoch"]
    assert epochs < whole["completed_epoch"]
    pd.testing.assert_frame_equal(usual["history"], whole["history"].head(epochs))
    assert whole["best_validation_loss"] <= usual["best_validation_loss"]

    # A run paused before, at and after the start of the count.
    start = next(i for i, e in enumerate(events) if e["learning_rate"] <= 0.001)
    for state in (states[start - 3], states[start - 1], states[start], states[-2]):
        resumed = _train(data, resume_state=state)
        pd.testing.assert_frame_equal(resumed["history"], whole["history"])
        assert resumed["best_epoch"] == whole["best_epoch"]


def test_every_network_of_a_committee_waits_for_its_own_rate(data):
    events = []
    _train(data, train_committee, committee_size=3, on_epoch=events.append)
    for member in (1, 2, 3):
        _check_events([e for e in events if e["member"] == member])


def test_the_epoch_limit_still_holds(data):
    result = _train(data, epochs=4)
    assert result["completed_epoch"] == 4 and not result["stopped_early"]


def test_a_constant_rate_counts_from_the_start(data):
    usual = _train(data, lr_scheduler=None, early_stopping_after_min_lr=False)
    result = _train(data, lr_scheduler=None)
    pd.testing.assert_frame_equal(result["history"], usual["history"])


@pytest.mark.parametrize(
    "rate, minimum", [(0.001, 1e-6), (0.0003, 1e-6), (0.001, 0.0), (0.01, 0.01), (0.001, 9.95e-4)]
)
def test_the_minimum_is_always_recognised(rate, minimum):
    import torch

    from annz_rebuilt.neural_network import _at_minimum_lr

    optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=1, min_lr=minimum
    )
    reached = False
    for _ in range(100):
        before = optimizer.param_groups[0]["lr"]
        if _at_minimum_lr(scheduler):
            reached = True
        scheduler.step(1.0)
        if reached:
            assert optimizer.param_groups[0]["lr"] == before
    assert reached
    assert optimizer.param_groups[0]["lr"] <= minimum + 2e-8


def test_no_warning_about_the_scheduler_patience(data):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _train(data, lr_scheduler={**SCHEDULER, "patience": 3}, epochs=2)


def test_training_in_the_web_app_follows_the_scheduler(data, tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from annz_rebuilt.webapp.autosave import AUTOSAVE_FILE
    from annz_rebuilt.webapp.server import create_app

    client = TestClient(create_app(tmp_path))

    def post(url, **more):
        response = client.post(url, **more)
        assert response.status_code == 200, response.text

    def finish(status="done"):
        deadline = time.time() + 60
        while (job := client.get("/api/job").json())["status"] == "running":
            assert time.time() < deadline
            time.sleep(0.02)
        assert job["status"] == status, job
        config = client.get("/api/state").json()["state"]["training_config"]
        return job.get("live"), config.get("early_stopping_after_min_lr")

    def train_and_pause():
        post("/api/train", json=options)
        post("/api/job/pause")
        finish("paused")

    post("/api/catalogue", files={"file": ("c.csv", data[0], "text/csv")})
    post("/api/selection", json={"inputs": ["g", "r"], "targets": ["y"]})
    post("/api/prepare", json={"batch_size": 32})
    finish()
    post("/api/network", json={"hidden_layers": [5], "hidden_activations": ["tanh"]})
    post("/api/settings", json={"lr_scheduler": {**SCHEDULER, "enabled": True}})
    options = {"members": 2, "epochs": 300, "learning_rate": 0.008}
    options |= {"early_stopping_patience": 3, "early_stopping_min_improvement": 0.01}

    train_and_pause()
    post("/api/train/resume")
    live, waits = finish()
    assert live["after_min_lr"] and waits
    assert all(n["waited"] == 3 and n["learning_rate"] == 0.001 for n in live["networks"])

    # A run paused by an older version goes on counting from the start.
    train_and_pause()
    path = tmp_path / AUTOSAVE_FILE
    with zipfile.ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    run = json.loads(files["run.json"])
    del run["settings"]["after_min_lr"]
    del run["settings"]["scheduler"]["min_improvement"]
    files["run.json"] = json.dumps(run).encode()
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    post("/api/train/resume")
    old, waits = finish()
    assert not old["after_min_lr"] and not waits
    config = client.get("/api/state").json()["state"]["training_config"]
    assert "min_improvement" not in config["lr_scheduler"]
    assert old["epoch"] < live["epoch"]
    assert any(n["learning_rate"] > 0.001 for n in old["networks"])

    # Without the scheduler the count runs from the start too.
    post("/api/settings", json={"lr_scheduler": {"enabled": False}})
    post("/api/train", json=options)
    live, waits = finish()
    assert not live["after_min_lr"] and not waits


def test_a_comparison_with_the_scheduler_waits_too(data, tmp_path):
    source, preparation = data

    def compare(**more):
        events = []
        search = run_candidate_search(
            io.BytesIO(source),
            ("g", "r"),
            ("y",),
            preparation,
            candidates=[
                {"hidden_layers": [n], "activations": [["tanh"]]} for n in (4, 5)
            ],
            learning_rates=[0.008],
            max_epochs=300,
            patience=3,
            device="cpu",
            lr_scheduler=SCHEDULER,
            results_folder=tmp_path,
            on_epoch=events.append,
            **more,
        )
        return search, events

    scheduled, events = compare(use_lr_scheduler=True)
    for number in (1, 2):
        _check_events([e for e in events if e["candidate"] == number])
    assert compare(use_lr_scheduler=True)[0]["reused"] == 2

    constant, events = compare()  # as before: the count runs from the start
    assert constant["trained"] == 2
    assert all(e["epochs_without_improvement"] is not None for e in events)

    # A result saved with the scheduler under the earlier rule is not reused.
    for path in tmp_path.glob("*.json"):
        record = json.loads(path.read_text())
        rule = record["identity"].pop("early_stopping_rule", None)
        assert (rule is None) == (record["identity"]["lr_scheduler"] is None)
        path.write_text(json.dumps(record))
    assert compare(use_lr_scheduler=True)[0]["trained"] == 2
    assert compare()[0]["reused"] == 2
