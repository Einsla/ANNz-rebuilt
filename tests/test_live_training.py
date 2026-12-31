"""The live training panel: loss points, finished share and time left."""

from __future__ import annotations

import pytest

from annz_rebuilt.webapp.live import CandidateProgress, TrainingProgress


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


def test_networks_of_an_older_saved_run_come_from_its_points():
    clock = Clock()
    progress = TrainingProgress(3, 100, can_stop_early=True, clock=clock)
    _train(progress, clock, 1, 20)
    _train(progress, clock, 2, 5)
    saved = progress.export()
    del saved["networks"]
    resumed = TrainingProgress(3, 100, can_stop_early=True, clock=clock)
    resumed.restore(saved)
    networks = resumed.snapshot()["networks"]
    assert [n["status"] for n in networks] == ["stopped_early", "training", "waiting"]
    assert [n["epoch"] for n in networks] == [20, 5, 0]
    assert networks[0]["lowest"] == pytest.approx(1.1 / 20)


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


def _candidate_round(progress, epoch, numbers, last=()):
    for number in numbers:
        progress.add_epoch(
            {
                "candidate": number,
                "epoch": epoch,
                "training_loss": 1.0,
                "validation_loss": number + 1.0 / epoch,
                "learning_rate": 0.001,
                "epochs_without_improvement": 0,
                "last": number in last,
            }
        )


def test_candidates_wait_for_their_group_and_saved_results_count_as_done():
    clock = Clock()
    saved = {"validation_loss": 0.5, "best_epoch": 7, "epochs_run": 9}
    progress = CandidateProgress(
        ["a", "b", "c", "d"],
        10,
        groups=[[1, 4], [3]],
        saved={2: saved},
        can_stop_early=True,
        patience=5,
        clock=clock,
    )

    def statuses():
        return [n["status"] for n in progress.snapshot()["networks"]]

    assert statuses() == ["training", "saved", "waiting", "training"]
    assert progress.fraction == pytest.approx(1 / 4)
    for epoch in (1, 2):
        clock.now += 2.0
        _candidate_round(progress, epoch, (1, 4), last=(4,) if epoch == 2 else ())
    now = progress.snapshot()
    assert statuses() == ["training", "saved", "waiting", "stopped_early"]
    assert progress.fraction == pytest.approx((1 + 2 * 0.5) / 4)
    # 8 epochs of this group and 10 of the next one, at most.
    assert now["seconds_left"] == pytest.approx(18 * 2) and now["is_limit"]
    assert (now["networks"][1]["lowest"], now["networks"][1]["lowest_epoch"]) == (
        0.5,
        7,
    )
    assert [n["name"] for n in now["networks"]] == ["a", "b", "c", "d"]

    _candidate_round(progress, 3, (1,), last=(1,))
    _candidate_round(progress, 1, (3,))
    now = progress.snapshot()
    assert statuses() == ["stopped_early", "saved", "training", "stopped_early"]
    assert (now["epoch"], now["finished"]) == (1, 3)
    assert now["seconds_left"] is None  # the new group has its own speed
    _candidate_round(progress, 2, (3,), last=(3,))
    assert progress.fraction == 1.0
