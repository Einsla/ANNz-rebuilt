"""The live training panel: loss points, finished share and time left."""

from __future__ import annotations

import pytest

from annz_rebuilt.webapp.live import TrainingProgress


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def _train(progress, clock, member, epochs, seconds=2.0):
    for epoch in range(1, epochs + 1):
        clock.now += seconds
        progress.add_epoch(
            {
                "member": member,
                "epoch": epoch,
                "training_loss": 1.0 / epoch,
                "validation_loss": 1.1 / epoch,
                "learning_rate": 0.001,
                "loss_type": "mse_warmup" if epoch == 1 else "gaussian_nll",
            }
        )


def test_time_left_without_early_stopping_counts_every_epoch():
    clock = Clock()
    progress = TrainingProgress(2, 10, clock=clock)
    _train(progress, clock, 1, 1)
    assert progress.snapshot()["seconds_left"] is None  # no speed known yet
    _train(progress, clock, 1, 3)
    now = progress.snapshot()
    assert now["seconds_left"] == pytest.approx((6 + 10) * 2)
    assert not now["is_limit"]
    clock.now += 1.5  # counts down between two epochs
    assert progress.snapshot()["seconds_left"] == pytest.approx(32 - 1.5)


def test_time_left_with_early_stopping_learns_from_finished_networks():
    clock = Clock()
    progress = TrainingProgress(3, 100, can_stop_early=True, clock=clock)
    _train(progress, clock, 1, 20)
    first = progress.snapshot()
    assert first["is_limit"]
    assert first["seconds_left"] == pytest.approx((80 + 200) * 2)
    # Network 1 stopped after 20 epochs, so 2 and 3 are expected to as well.
    _train(progress, clock, 2, 5)
    second = progress.snapshot()
    assert not second["is_limit"]
    assert second["seconds_left"] == pytest.approx((15 + 20) * 2)
    # Network 2 runs past that: only the limit is certain for it.
    _train(progress, clock, 2, 20)
    third = progress.snapshot()
    assert third["is_limit"]
    assert third["seconds_left"] == pytest.approx((75 + 20) * 2)


def test_a_network_that_stopped_early_counts_as_finished():
    clock = Clock()
    progress = TrainingProgress(2, 100, can_stop_early=True, clock=clock)
    _train(progress, clock, 1, 20)
    assert progress.fraction == pytest.approx(0.1)
    _train(progress, clock, 2, 1)
    assert progress.fraction == pytest.approx(0.505)


def test_only_new_points_are_sent():
    clock = Clock()
    progress = TrainingProgress(1, 10, clock=clock)
    _train(progress, clock, 1, 4)
    everything = progress.snapshot()
    assert [p[1] for p in everything["points"]] == [1, 2, 3, 4]
    assert [p[-1] for p in everything["points"]] == [True, False, False, False]
    assert [p[1] for p in progress.snapshot(since=3)["points"]] == [4]


def _round(progress, epoch, members, last=()):
    for member in members:
        progress.add_epoch(
            {
                "member": member,
                "epoch": epoch,
                "training_loss": 1.0,
                "validation_loss": member + 1.0 / epoch,
                "learning_rate": 0.001 / epoch,
                "epochs_without_improvement": member,
                "last": member in last,
            }
        )


def test_networks_trained_at_the_same_time():
    clock = Clock()
    progress = TrainingProgress(
        3, 10, can_stop_early=True, patience=5, together=True, clock=clock
    )
    for epoch in (1, 2, 3, 4):
        clock.now += 2.0
        running = (1, 2, 3) if epoch < 4 else (1, 3)
        _round(progress, epoch, running, last=(2,) if epoch == 3 else ())
    now = progress.snapshot()
    assert (now["epoch"], now["finished"]) == (4, 1)
    assert now["seconds_left"] == pytest.approx(6 * 2) and now["is_limit"]
    assert progress.fraction == pytest.approx(0.4)
    assert [n["epoch"] for n in now["networks"]] == [4, 3, 4]
    assert [n["running"] for n in now["networks"]] == [True, False, True]
    first = now["networks"][0]
    assert (first["lowest"], first["lowest_epoch"], first["waited"]) == (1.25, 4, 1)
    assert (first["first_rate"], first["learning_rate"]) == (0.001, 0.00025)

    resumed = TrainingProgress(3, 10, can_stop_early=True, together=True, clock=clock)
    resumed.restore(progress.export())
    assert resumed.snapshot()["networks"] == now["networks"]
    # The last networks stop before the limit: the job is over.
    _round(resumed, 5, (1, 3), last=(1, 3))
    assert resumed.fraction == 1.0
