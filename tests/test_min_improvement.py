"""The minimum improvement of early stopping and the count shown while training."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("torch")

from annz_rebuilt import (  # noqa: E402
    NetworkStructure,
    fit_data_preparation,
    train_model,
)
from annz_rebuilt.neural_network import _PatienceCounter  # noqa: E402
from annz_rebuilt.webapp.live import TrainingProgress  # noqa: E402
from annz_rebuilt.webapp.server import TrainBody  # noqa: E402


def _counts(min_improvement, scores, reference=1.0):
    counter = _PatienceCounter(min_improvement, reference)
    counts = []
    for score in scores:
        counter.add(score)
        counts.append(counter.count)
    return counts


def test_without_a_minimum_any_drop_restarts_the_count():
    assert _counts(0.0, [1.0, 0.99999, 0.99999, 1.2, 0.9]) == [1, 0, 1, 2, 0]


def test_small_drops_count_only_once_they_add_up():
    assert _counts(0.1, [0.96, 0.93, 0.89, 0.85, 0.7]) == [1, 2, 0, 1, 0]
    assert _counts(0.1, [-0.05, -0.2], reference=0.0) == [1, 0]  # NLL below 0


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


def _train(data, **more):
    source, preparation = data
    network = NetworkStructure(("g", "r"), ("y",), (5,)).with_activations(
        ("tanh",), "gaussian"
    )
    options = {"epochs": 40, "learning_rate": 0.002, "early_stopping_patience": 4}
    return train_model(
        io.BytesIO(source), network, preparation, device="cpu", **{**options, **more}
    )


def test_stops_sooner_and_keeps_the_lowest_loss(data):
    plain = _train(data)
    events, states = [], []
    strict = _train(
        data,
        early_stopping_min_improvement=0.3,
        on_epoch=events.append,
        on_run_state=states.append,
    )
    assert strict["stopped_early"]
    assert strict["completed_epoch"] < plain["completed_epoch"]
    assert events[-1]["epochs_without_improvement"] == 4
    losses = strict["history"]["validation_loss"]
    assert strict["best_validation_loss"] == losses.min()
    # The kept epoch lies inside the wait: its gain was too small to count.
    assert strict["best_epoch"] > strict["completed_epoch"] - 4
    # Pausing keeps the reference of the count.
    for state in states:
        resumed = _train(data, early_stopping_min_improvement=0.3, resume_state=state)
        pd.testing.assert_frame_equal(resumed["history"], strict["history"])
        assert resumed["best_epoch"] == strict["best_epoch"]


def test_a_run_paused_by_an_older_version_resumes(data):
    states = []
    whole = _train(data, on_run_state=states.append)
    old = {k: v for k, v in states[2].items() if k != "improvement_reference"}
    resumed = _train(data, resume_state=old)
    pd.testing.assert_frame_equal(resumed["history"], whole["history"])


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf")])
def test_invalid_minimum(data, value):
    with pytest.raises(ValueError, match="minimum improvement"):
        _train(data, early_stopping_min_improvement=value)


def test_the_page_gets_the_count():
    live = TrainingProgress(1, 9, can_stop_early=True, patience=30, min_improvement=1e-4)
    assert live.snapshot()["epochs_without_improvement"] is None
    event = {"epoch": 1, "training_loss": 1.0, "validation_loss": 1.0}
    live.add_epoch({**event, "epochs_without_improvement": 12})
    now = live.snapshot()
    assert (now["epochs_without_improvement"], now["patience"]) == (12, 30)
    saved = live.export()
    again = TrainingProgress(1, 9, patience=30)
    again.restore(saved)
    assert again.snapshot()["epochs_without_improvement"] == 12
    del saved["waited"]  # saved by an older version
    again.restore(saved)
    assert again.snapshot()["epochs_without_improvement"] is None


def test_web_default():
    assert TrainBody().early_stopping_min_improvement == 0.0001
