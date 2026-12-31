"""Optional ReduceLROnPlateau learning-rate scheduler (off by default)."""

from __future__ import annotations

import io
import warnings

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from annz_rebuilt.architecture import NetworkStructure  # noqa: E402
from annz_rebuilt.committee import train_committee, unpack_committee  # noqa: E402
from annz_rebuilt.data_preparation import fit_data_preparation  # noqa: E402
from annz_rebuilt.neural_network import (  # noqa: E402
    DEFAULT_LR_SCHEDULER,
    LR_SCHEDULER_STATE_KEY,
    STANDARD_CHECKPOINT_KEYS,
    _make_lr_scheduler,
    _step_lr_scheduler,
    normalise_lr_scheduler,
    train_model,
)
from annz_rebuilt.optimisation import run_activation_search  # noqa: E402

LOSS_COLUMNS = ["epoch", "training_loss", "validation_loss"]


def _catalogue(rows=400, noise=0.2, seed=0) -> bytes:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.uniform(-1, 1, rows), rng.uniform(-1, 1, rows)
    y = 0.5 * x1 - 0.3 * x2 + rng.normal(0, noise, rows)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y}).to_csv(index=False).encode()


def _prepare(source, validation_fraction=0.15):
    return fit_data_preparation(
        io.BytesIO(source),
        ["x1", "x2"],
        ["y"],
        rows_per_batch=200,
        batch_size=32,
        train_fraction=0.7,
        validation_fraction=validation_fraction,
        random_seed=3,
    )


@pytest.fixture
def data():
    source = _catalogue()
    return source, _prepare(source), NetworkStructure(("x1", "x2"), ("y",), (8,))


def _train(data, output_mode="point", **options):
    source, preparation, structure = data
    architecture = structure.with_activations(("tanh",), output_mode)
    options.setdefault("epochs", 6)
    options.setdefault("device", "cpu")
    options.setdefault("initialization_seed", 11)
    return train_model(io.BytesIO(source), architecture, preparation, **options)


def _checkpoint_state(result):
    return torch.load(io.BytesIO(result["checkpoint_bytes"]), weights_only=True)


# ---------------------------------------------------------------------------
# Off by default: nothing changes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("output_mode", ["point", "gaussian"])
def test_scheduler_off_gives_identical_history(data, output_mode):
    default = _train(data, output_mode)
    explicit_off = _train(data, output_mode, lr_scheduler=None)
    pd.testing.assert_frame_equal(default["history"], explicit_off["history"])
    assert (default["history"]["learning_rate"] == 0.001).all()
    assert default["training_settings"]["lr_scheduler"] is None
    assert default["training_notes"] == []
    assert LR_SCHEDULER_STATE_KEY not in _checkpoint_state(default)


def test_scheduler_that_never_fires_does_not_change_training(data):
    """Stepping the scheduler must not disturb weights or random numbers."""
    off = _train(data, epochs=8)
    idle = _train(data, epochs=8, lr_scheduler={"patience": 1000, "min_lr": 0.0})
    pd.testing.assert_frame_equal(
        off["history"][LOSS_COLUMNS], idle["history"][LOSS_COLUMNS]
    )
    assert (idle["history"]["learning_rate"] == 0.001).all()
    assert off["best_epoch"] == idle["best_epoch"]


def test_defaults_and_validation_of_settings():
    assert (
        normalise_lr_scheduler({}, 0.001)
        == DEFAULT_LR_SCHEDULER
        == {
            "factor": 0.5,
            "patience": 10,
            "min_lr": 1e-6,
        }
    )
    assert normalise_lr_scheduler(None, 0.001) is None
    with pytest.raises(ValueError, match="Unknown"):
        normalise_lr_scheduler({"gamma": 0.1}, 0.001)
    with pytest.raises(ValueError, match="factor"):
        normalise_lr_scheduler({"factor": 1.0}, 0.001)
    with pytest.raises(ValueError, match="patience"):
        normalise_lr_scheduler({"patience": 0}, 0.001)
    with pytest.raises(ValueError, match="minimum learning rate cannot be larger"):
        normalise_lr_scheduler({"min_lr": 0.01}, 0.001)


# ---------------------------------------------------------------------------
# Scheduler on
# ---------------------------------------------------------------------------


def test_lr_drops_after_plateau_and_respects_min_lr(data):
    min_lr = 1e-3
    result = _train(
        data,
        epochs=40,
        learning_rate=0.03,
        lr_scheduler={"factor": 0.3, "patience": 1, "min_lr": min_lr},
    )
    history = result["history"]
    rates = history["learning_rate"].to_numpy()
    losses = history["validation_loss"].to_numpy()
    assert rates[0] == pytest.approx(0.03)
    assert rates[-1] < rates[0]  # the learning rate did drop
    assert np.all(np.diff(rates) <= 0)  # and never went back up
    assert rates.min() >= min_lr * (1 - 1e-12)  # and never below min_lr
    for epoch in np.flatnonzero(np.diff(rates) < 0):
        # A drop only follows an epoch that did not beat the best loss so far.
        assert losses[epoch] >= losses[:epoch].min() * (1 - 1e-4)
    assert result["training_settings"]["lr_scheduler"] == {
        "factor": 0.3,
        "patience": 1,
        "min_lr": min_lr,
    }
    assert LR_SCHEDULER_STATE_KEY in _checkpoint_state(result)
    assert LR_SCHEDULER_STATE_KEY not in STANDARD_CHECKPOINT_KEYS


def test_scheduler_is_not_stepped_during_warm_start(data):
    warmup_only = _train(
        data,
        "gaussian",
        epochs=4,
        mse_warmup_epochs=4,
        learning_rate=0.03,
        lr_scheduler={"factor": 0.1, "patience": 1, "min_lr": 0.0},
    )
    state = _checkpoint_state(warmup_only)[LR_SCHEDULER_STATE_KEY]
    assert state["best"] == float("inf")  # never saw a validation loss
    assert state["num_bad_epochs"] == 0
    assert (warmup_only["history"]["learning_rate"] == 0.03).all()

    longer = _train(
        data,
        "gaussian",
        epochs=12,
        mse_warmup_epochs=4,
        learning_rate=0.03,
        lr_scheduler={"factor": 0.1, "patience": 1, "min_lr": 0.0},
    )
    rates = longer["history"]["learning_rate"].to_numpy()
    # Epochs 1-4 are warm-up and epoch 5 is the scheduler's first look. With
    # patience 1 it needs two non-improving epochs (6 and 7), so epoch 8 is
    # the earliest that can run at a lower rate.
    assert (rates[:7] == 0.03).all()


def _drops(losses, saved=None):
    """The epochs after which the rate is lowered, with patience 10."""
    optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    scheduler, _ = _make_lr_scheduler(
        torch,
        optimizer,
        {"factor": 0.5, "patience": 10, "min_lr": 1e-6},
        saved,
        has_validation=True,
        early_stopping_patience=None,
    )
    rates = []
    for loss in losses:
        _step_lr_scheduler(scheduler, loss)
        rates.append(optimizer.param_groups[0]["lr"])
    return [i for i in range(1, len(rates)) if rates[i] < rates[i - 1]]


@pytest.mark.parametrize("sign", [1, -1])
def test_a_flat_loss_lowers_the_rate_whatever_its_sign(sign):
    assert _drops([sign * 0.885] * 30) == [11, 22]
    # Slightly worse than the best is not an improvement either.
    assert _drops([sign * 0.885] + [sign * 0.885 + 0.00005] * 12) == [11]
    # Real progress keeps the rate.
    assert _drops([sign * 0.885 - 0.001 * i for i in range(40)]) == []


def test_a_scheduler_saved_by_an_older_version_gets_the_fix():
    optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    old = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10)
    old.step(-0.885)
    assert old.state_dict()["threshold_mode"] == "rel"
    assert _drops([-0.885] * 15, saved=old.state_dict()) == [10]


def test_resume_keeps_scheduler_state_and_new_lr_wins(data):
    settings = {"factor": 0.5, "patience": 2, "min_lr": 1e-5}
    first = _train(data, epochs=6, learning_rate=0.01, lr_scheduler=settings)
    saved = _checkpoint_state(first)[LR_SCHEDULER_STATE_KEY]
    assert saved["last_epoch"] >= 1

    # Rebuilding from the saved state restores the plateau memory, while the
    # settings chosen now replace the saved factor, patience and min_lr.
    optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=0.002)
    scheduler, notes = _make_lr_scheduler(
        torch,
        optimizer,
        {"factor": 0.25, "patience": 3, "min_lr": 1e-6},
        saved,
        has_validation=True,
        early_stopping_patience=None,
    )
    assert notes == []
    assert scheduler.best == saved["best"]
    assert scheduler.num_bad_epochs == saved["num_bad_epochs"]
    assert scheduler.last_epoch == saved["last_epoch"]
    assert (scheduler.factor, scheduler.patience) == (0.25, 3)
    assert scheduler.min_lrs == [1e-6]

    # End to end: continue training with a different learning rate.
    resumed = _train(
        data,
        epochs=1,
        learning_rate=0.002,
        lr_scheduler=settings,
        checkpoint_bytes=first["checkpoint_bytes"],
    )
    assert len(resumed["history"]) == 7
    assert resumed["history"]["learning_rate"].iloc[-1] == pytest.approx(0.002)
    latest = _checkpoint_state(resumed)[LR_SCHEDULER_STATE_KEY]
    assert latest["last_epoch"] >= saved["last_epoch"]


def test_resume_with_scheduler_off_drops_saved_state(data):
    first = _train(data, epochs=4, lr_scheduler={"patience": 2})
    resumed = _train(data, epochs=1, checkpoint_bytes=first["checkpoint_bytes"])
    assert LR_SCHEDULER_STATE_KEY not in _checkpoint_state(resumed)
    assert resumed["training_settings"]["lr_scheduler"] is None


# ---------------------------------------------------------------------------
# Notes and warnings
# ---------------------------------------------------------------------------


def test_warning_when_scheduler_patience_reaches_early_stopping_patience(data):
    with pytest.warns(UserWarning, match="Scheduler patience"):
        result = _train(
            data,
            epochs=3,
            early_stopping_patience=5,
            lr_scheduler={"patience": 5},
        )
    assert any("Scheduler patience (5)" in note for note in result["training_notes"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fine = _train(
            data, epochs=3, early_stopping_patience=5, lr_scheduler={"patience": 2}
        )
    assert not any("Scheduler patience" in str(item.message) for item in caught)
    assert fine["training_notes"] == []


def test_scheduler_is_disabled_without_validation_split():
    source = _catalogue()
    data = (
        source,
        _prepare(source, validation_fraction=0.0),
        NetworkStructure(("x1", "x2"), ("y",), (8,)),
    )
    result = _train(data, epochs=3, lr_scheduler={})
    assert result["training_settings"]["lr_scheduler"] is None
    assert len(result["training_notes"]) == 1
    assert "validation split" in result["training_notes"][0]
    assert (result["history"]["learning_rate"] == 0.001).all()
    assert LR_SCHEDULER_STATE_KEY not in _checkpoint_state(result)


# ---------------------------------------------------------------------------
# Committees and the optimisation search
# ---------------------------------------------------------------------------


def test_every_committee_member_has_its_own_scheduler(data):
    source, preparation, structure = data
    with pytest.warns(UserWarning, match="Scheduler patience"):
        committee = train_committee(
            io.BytesIO(source),
            structure.with_activations(("tanh",)),
            preparation,
            committee_size=2,
            epochs=12,
            learning_rate=0.03,
            early_stopping_patience=2,
            device="cpu",
            lr_scheduler={"factor": 0.2, "patience": 2, "min_lr": 1e-4},
        )
    history = committee["history"]
    assert "learning_rate" in history
    members, _ = unpack_committee(committee["checkpoint_bytes"])
    for blob in members:
        state = torch.load(io.BytesIO(blob), weights_only=True)
        assert LR_SCHEDULER_STATE_KEY in state
    # Both members warn once each; the committee reports the note once.
    assert len(committee["training_notes"]) == 1
    assert "Scheduler patience (2)" in committee["training_notes"][0]


def test_search_is_constant_lr_unless_asked(data):
    source, preparation, structure = data
    options = {
        "activation_choices": [["tanh"]],
        "learning_rates": [0.03],
        "output_mode": "point",
        "max_epochs": 8,
        "patience": None,
        "device": "cpu",
        "lr_scheduler": {"factor": 0.1, "patience": 1},
    }
    constant = run_activation_search(
        io.BytesIO(source), structure, preparation, **options
    )
    assert (constant["training"]["history"]["learning_rate"] == 0.03).all()
    assert constant["config"]["lr_scheduler"] is None

    scheduled = run_activation_search(
        io.BytesIO(source), structure, preparation, use_lr_scheduler=True, **options
    )
    assert scheduled["config"]["lr_scheduler"] == {
        "factor": 0.1,
        "patience": 1,
        "min_lr": 1e-6,
    }
    assert LR_SCHEDULER_STATE_KEY in _checkpoint_state(scheduled["training"])


@pytest.mark.parametrize("best", [1.0, -4.0])
def test_a_minimum_improvement_replaces_the_relative_one(best):
    import torch

    from annz_rebuilt.neural_network import _step_lr_scheduler

    def bad_epochs(drop, minimum):
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, threshold_mode="abs"
        )
        for loss in (best, best - drop):
            _step_lr_scheduler(scheduler, loss, minimum)
        return scheduler.num_bad_epochs

    assert bad_epochs(1e-6, None) == 1  # less than 0.01%
    assert bad_epochs(1e-6, 1e-8) == 0
    assert bad_epochs(1e-9, 1e-8) == 1
    settings = normalise_lr_scheduler({"min_improvement": 1e-8}, 0.001)
    assert settings == {**DEFAULT_LR_SCHEDULER, "min_improvement": 1e-8}
    with pytest.raises(ValueError, match="minimum improvement"):
        normalise_lr_scheduler({"min_improvement": -1}, 0.001)
