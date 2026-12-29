"""Pausing a training run and going on later, as if it had never stopped."""

from __future__ import annotations

import io
import json
import time

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
torch = pytest.importorskip("torch")

from fastapi.testclient import TestClient  # noqa: E402

from annz_rebuilt import (  # noqa: E402
    NetworkStructure,
    fit_data_preparation,
    train_model,
)
from annz_rebuilt import committee as committee_module  # noqa: E402
from annz_rebuilt.committee import train_committee, unpack_committee  # noqa: E402
from annz_rebuilt.webapp import autosave as autosave_module  # noqa: E402
from annz_rebuilt.webapp import create_app  # noqa: E402
from annz_rebuilt.webapp.autosave import AUTOSAVE_FILE, TrainingAutosave  # noqa: E402
from annz_rebuilt.webapp.live import TrainingProgress  # noqa: E402


def _catalogue(rows=300, seed=0) -> bytes:
    rng = np.random.default_rng(seed)
    g, r = rng.uniform(-1, 1, rows), rng.uniform(-1, 1, rows)
    target = 0.5 * g - 0.3 * r + rng.normal(0, 0.2, rows)
    frame = pd.DataFrame({"g": g, "r": r, "g_err": 0.05, "logsigma": target})
    return frame.to_csv(index=False).encode()


def _weights(blob):
    state = torch.load(io.BytesIO(blob), weights_only=True)
    return state["model_state"]


def _assert_same_weights(first, second):
    a, b = _weights(first), _weights(second)
    assert a.keys() == b.keys()
    for name in a:
        assert torch.equal(a[name], b[name]), name


# ---------------------------------------------------------------------------
# The library: a resumed run gives exactly the same networks
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def data():
    source = _catalogue()
    preparation = fit_data_preparation(
        io.BytesIO(source), ["g", "r"], ["logsigma"], batch_size=32, random_seed=3
    )
    return source, preparation


def _options(mode):
    options = {
        "epochs": 14,
        "learning_rate": 0.05,  # high, so the scheduler and early stopping act
        "early_stopping_patience": 5,
        "lr_scheduler": {"factor": 0.5, "patience": 1, "min_lr": 1e-5},
        "device": "cpu",
    }
    if mode != "point":
        options.update(mse_warmup_epochs=2, input_noise_columns={"g": "g_err"})
    return options


def _train(data, mode, **more):
    source, preparation = data
    network = NetworkStructure(("g", "r"), ("logsigma",), (5,)).with_activations(
        ("tanh",), mode
    )
    options = {**_options(mode), **more}
    return train_model(io.BytesIO(source), network, preparation, **options)


def _states(data, mode, **more):
    states = []
    result = _train(data, mode, on_run_state=states.append, **more)
    return result, states


@pytest.mark.parametrize("mode", ["point", "gaussian", "mixture"])
def test_resuming_after_any_epoch_changes_nothing(data, mode):
    whole, states = _states(data, mode)
    assert whole["history"]["learning_rate"].nunique() > 1  # the rate dropped
    # The last state is the epoch that ended the run: nothing is left to train.
    for state in states:
        resumed = _train(data, mode, resume_state=state)
        pd.testing.assert_frame_equal(resumed["history"], whole["history"])
        _assert_same_weights(resumed["checkpoint_bytes"], whole["checkpoint_bytes"])
        for key in ("best_epoch", "best_validation_loss", "stopped_early"):
            assert resumed[key] == whole[key], key


def test_a_run_that_continues_a_model_resumes_to_its_own_last_epoch(data):
    first = _train(data, "point", epochs=3)
    more = {"epochs": 4, "checkpoint_bytes": first["checkpoint_bytes"]}
    whole, states = _states(data, "point", **more)
    resumed = _train(data, "point", resume_state=states[1])
    assert whole["completed_epoch"] == resumed["completed_epoch"] == 7
    _assert_same_weights(resumed["checkpoint_bytes"], whole["checkpoint_bytes"])


def test_a_run_of_an_older_version_still_trains_in_turn(data, monkeypatch):
    """Up to 5.13.0 a committee was trained one member after another."""
    source, preparation = data
    network = NetworkStructure(("g", "r"), ("logsigma",), (5,)).with_activations(
        ("tanh",), "gaussian"
    )

    def train(**more):
        return train_committee(
            io.BytesIO(source),
            network,
            preparation,
            committee_size=3,
            **{**_options("gaussian"), "epochs": 4},
            **more,
        )

    states = []
    with monkeypatch.context() as older:
        older.setattr(committee_module, "trains_together", lambda *_: False)
        whole = train(on_run_state=states.append)
    assert [len(s["finished"]) for s in states] == [0] * 4 + [1] * 5 + [2] * 5 + [3]
    for index in (1, 4, 7, len(states) - 1):
        events = []
        resumed = train(resume_state=states[index], on_epoch=events.append)
        # Finished members are not trained again, nor are finished epochs.
        assert len(events) == 12 - len([s for s in states[: index + 1] if s["current"]])
        pd.testing.assert_frame_equal(resumed["history"], whole["history"])
        pd.testing.assert_frame_equal(resumed["members"], whole["members"])
        first, second = (
            unpack_committee(r["checkpoint_bytes"])[0] for r in (whole, resumed)
        )
        for a, b in zip(first, second):
            _assert_same_weights(a, b)


# ---------------------------------------------------------------------------
# The saved file
# ---------------------------------------------------------------------------

DETAILS = {"identity": {}, "settings": {}, "progress": {}}


def _state(latest=b"latest"):
    current = {"latest": latest, "best": b"best", "best_score": 0.1 + 0.2}
    member = {"checkpoint_bytes": b"first", "summary": {"member": 1}, "notes": ["n"]}
    return {"finished": [member], "current": current}


def test_the_file_gives_back_what_was_saved(tmp_path):
    TrainingAutosave(tmp_path).save(DETAILS, _state(), {"points": [[1, 0.1]]})
    details, state, live = TrainingAutosave(tmp_path).load()
    assert state == _state() and live == {"points": [[1, 0.1]]}
    assert details["saved_at"] <= time.time()
    assert [p.name for p in tmp_path.iterdir()] == [AUTOSAVE_FILE]


def test_the_file_keeps_networks_trained_at_the_same_time(tmp_path):
    network = {"latest": b"latest", "best": b"best", "best_score": 0.3}
    state = {
        **_state(),
        "current": None,
        "together": [{**network, "member": 2}, {**network, "member": 3, "best": b"b3"}],
    }
    TrainingAutosave(tmp_path).save(DETAILS, state, {})
    assert TrainingAutosave(tmp_path).load()[1] == state


def test_a_save_that_is_cut_off_leaves_the_one_before(tmp_path, monkeypatch):
    saved = TrainingAutosave(tmp_path)
    saved.save(DETAILS, _state(b"good"), {})

    def power_cut(_descriptor):
        raise OSError("disk full")

    monkeypatch.setattr(autosave_module.os, "fsync", power_cut)
    with pytest.raises(OSError, match="disk full"):
        saved.save(DETAILS, _state(b"half"), {})
    assert not saved.due  # it is tried again later, not after every epoch
    assert TrainingAutosave(tmp_path).load()[1]["current"]["latest"] == b"good"


def test_a_file_in_use_is_tried_again(tmp_path, monkeypatch):
    replace, calls = autosave_module.os.replace, []

    def busy_twice(source, target):
        calls.append(target)
        if len(calls) < 3:
            raise PermissionError("in use")
        replace(source, target)

    monkeypatch.setattr(autosave_module.os, "replace", busy_twice)
    saved = TrainingAutosave(tmp_path)
    saved.save(DETAILS, _state(), {})
    assert len(calls) == 3 and saved.load()[1] == _state()


def test_a_damaged_file_is_reported(tmp_path):
    saved = TrainingAutosave(tmp_path)
    saved.save(DETAILS, _state(), {})
    whole = saved.path.read_bytes()
    saved.path.write_bytes(whole[: len(whole) // 2])
    with pytest.raises(ValueError, match="damaged"):
        saved.read_details()
    # One wrong byte inside the weights is noticed too.
    saved.path.write_bytes(whole.replace(b"latest", b"lates!", 1))
    with pytest.raises(ValueError, match="damaged"):
        saved.load()


def test_live_figures_go_on_after_a_restart():
    now = [100.0]
    progress = TrainingProgress(2, 10, clock=lambda: now[0])
    event = {"training_loss": 1.0, "validation_loss": 1.0}
    for member, epoch in ((1, 1), (1, 2), (2, 1)):
        now[0] += 5
        progress.add_epoch({**event, "member": member, "epoch": epoch})
    saved = json.loads(json.dumps(progress.export()))

    now[0] = 3.0  # another start of the computer
    resumed = TrainingProgress(2, 10, clock=lambda: now[0])
    resumed.restore(saved)
    assert resumed.fraction == progress.fraction
    shown = resumed.snapshot()
    assert (shown["member"], shown["epoch"], shown["elapsed"]) == (2, 1, 15.0)
    assert len(shown["points"]) == 3 and shown["seconds_left"] is None


# ---------------------------------------------------------------------------
# The web app
# ---------------------------------------------------------------------------


def _post(client, url, payload=None, **more):
    response = client.post(url, json=payload, **more)
    assert response.status_code == 200, response.text
    return response.json()


def _finish(client, status="done"):
    deadline = time.time() + 120
    while time.time() < deadline:
        job = client.get("/api/job").json()
        if job["status"] != "running":
            assert job["status"] == status, job
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def _wait_for(client, condition):
    deadline = time.time() + 60
    while time.time() < deadline:
        job = client.get("/api/job").json()
        assert job["status"] == "running", job
        if job.get("live") and condition(job["live"]):
            return job
        time.sleep(0.005)
    raise AssertionError("the run never got there")


def _prepared_app(folder):
    client = TestClient(create_app(folder))
    files = {"file": ("galaxies.csv", _catalogue(), "text/csv")}
    _post(client, "/api/catalogue", files=files)
    _post(client, "/api/selection", {"inputs": ["g", "r"], "targets": ["logsigma"]})
    _post(client, "/api/prepare", {"batch_size": 32})
    _finish(client)
    _post(client, "/api/network", {"hidden_layers": [5], "hidden_activations": ["tanh"]})
    return client


TRAINING = {
    "members": 2,
    "epochs": 40,
    "learning_rate": 0.01,
    "early_stopping_patience": 0,
}


def _pause(client, epoch=3):
    _post(client, "/api/train", TRAINING)
    _wait_for(client, lambda live: live["epoch"] >= epoch)
    _post(client, "/api/job/pause")
    return _finish(client, "paused")


def _unfinished(client):
    return client.get("/api/state").json()["unfinished_training"]


def test_pause_close_the_app_and_resume(tmp_path):
    whole = _prepared_app(tmp_path / "whole")
    _post(whole, "/api/train", TRAINING)
    _finish(whole)
    assert _unfinished(whole) is None

    client = _prepared_app(tmp_path / "paused")
    _pause(client)
    # The app starts again and finds the run in its workspace.
    client = TestClient(create_app(tmp_path / "paused"))
    state = client.get("/api/state").json()
    run = state["unfinished_training"]
    assert not state["has_model"] and run["problem"] is None
    assert run["together"] and 3 <= run["epoch"] < 40
    assert (run["finished"], run["members"], run["epochs"]) == (0, 2, 40)
    assert run["training_config"]["learning_rate"] == 0.01
    # Settings of the Train step may change meanwhile; the run keeps its own.
    _post(client, "/api/settings", {"gradient_clip_norm": 1.0})

    _post(client, "/api/train/resume")
    job = _finish(client)
    points = [p[:2] for p in job["live"]["points"]]
    assert points == [[m, e] for e in range(1, 41) for m in (1, 2)]
    assert [n["epoch"] for n in job["live"]["networks"]] == [40, 40]
    assert _unfinished(client) is None
    assert not (tmp_path / "paused" / AUTOSAVE_FILE).exists()
    histories = [
        (tmp_path / name / "history.csv").read_text() for name in ("whole", "paused")
    ]
    assert histories[0] == histories[1]


def test_a_sudden_end_loses_only_what_came_after_the_last_save(tmp_path):
    client = _prepared_app(tmp_path / "workspace")
    _post(client, "/api/train", TRAINING)
    # The first epoch is saved at once, then a minute passes until the next.
    _wait_for(client, lambda live: live["saved_ago"] is not None)
    saved = (tmp_path / "workspace" / AUTOSAVE_FILE).read_bytes()
    _post(client, "/api/job/cancel")
    _finish(client, "cancelled")
    assert _unfinished(client) is None  # Stop keeps nothing

    (tmp_path / "workspace" / AUTOSAVE_FILE).write_bytes(saved)
    client = TestClient(create_app(tmp_path / "workspace"))
    assert _unfinished(client)["epoch"] >= 1
    _post(client, "/api/train/resume")
    assert _finish(client)["result"]["completed_epoch"] == 40


def test_resume_refuses_another_network_until_it_is_changed_back(tmp_path):
    client = _prepared_app(tmp_path / "workspace")
    _pause(client)
    _post(client, "/api/network", {"hidden_layers": [6], "hidden_activations": ["tanh"]})
    assert "The network changed" in _unfinished(client)["problem"]
    refused = client.post("/api/train/resume")
    assert refused.status_code == 400 and "network" in refused.json()["detail"]
    _post(client, "/api/network", {"hidden_layers": [5], "hidden_activations": ["tanh"]})
    assert _unfinished(client)["problem"] is None

    _post(client, "/api/prepare", {"batch_size": 32, "random_seed": 7})
    _finish(client)
    assert "The data split changed" in _unfinished(client)["problem"]
    _post(client, "/api/train/discard")
    assert _unfinished(client) is None
    assert client.post("/api/train/resume").status_code == 400


def test_a_new_analysis_forgets_the_unfinished_run(tmp_path):
    client = _prepared_app(tmp_path / "workspace")
    _pause(client, epoch=1)
    _post(client, "/api/reset")
    assert _unfinished(client) is None


def test_a_damaged_file_can_only_be_discarded(tmp_path):
    client = _prepared_app(tmp_path / "workspace")
    (tmp_path / "workspace" / AUTOSAVE_FILE).write_bytes(b"not a zip")
    assert "damaged" in _unfinished(client)["problem"]
    assert client.post("/api/train/resume").status_code == 400
    _post(client, "/api/train/discard")
    assert _unfinished(client) is None


def test_pausing_without_room_to_save_keeps_training(tmp_path, monkeypatch):
    client = _prepared_app(tmp_path / "workspace")

    def disk_full(*_):
        raise OSError("disk full")

    monkeypatch.setattr(TrainingAutosave, "save", disk_full)
    _post(client, "/api/train", {**TRAINING, "epochs": 300})
    _wait_for(client, lambda live: live["save_error"] == "disk full")
    _post(client, "/api/job/pause")
    job = _finish(client)  # done, not paused: nothing is lost
    assert job["result"]["completed_epoch"] == 300


def test_only_a_running_training_can_be_paused(tmp_path):
    client = _prepared_app(tmp_path / "workspace")
    assert client.post("/api/job/pause").status_code == 409


def test_a_single_point_network_can_pause_too(tmp_path):
    client = _prepared_app(tmp_path / "workspace")
    _post(client, "/api/settings", {"output_mode": "point"})
    _post(client, "/api/train", {**TRAINING, "members": 1, "epochs": 200})
    _wait_for(client, lambda live: live["epoch"] >= 2)
    _post(client, "/api/job/pause")
    _finish(client, "paused")
    _post(client, "/api/train/resume")
    assert _finish(client)["result"]["completed_epoch"] == 200
