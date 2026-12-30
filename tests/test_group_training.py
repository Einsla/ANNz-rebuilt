"""Networks trained at the same time are the ones trained one after another."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from annz_rebuilt import NetworkStructure, fit_data_preparation  # noqa: E402
from annz_rebuilt import committee as committee_module  # noqa: E402
from annz_rebuilt import group_training as group_module  # noqa: E402
from annz_rebuilt import training_data as data_module  # noqa: E402
from annz_rebuilt.committee import train_committee, unpack_committee  # noqa: E402
from annz_rebuilt.group_training import train_together  # noqa: E402
from annz_rebuilt.neural_network import build_network, train_model  # noqa: E402
from annz_rebuilt.optimisation import run_candidate_search  # noqa: E402

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    ),
]
MEMBERS = 4


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    rows = 600
    g, r = rng.uniform(-1, 1, rows), rng.uniform(-1, 1, rows)
    target = 0.5 * g - 0.3 * r + rng.normal(0, 0.2, rows)
    frame = pd.DataFrame({"g": g, "r": r, "g_err": 0.05, "logsigma": target})
    source = frame.to_csv(index=False).encode()
    preparation = fit_data_preparation(
        io.BytesIO(source),
        ["g", "r"],
        ["logsigma"],
        rows_per_batch=200,
        batch_size=32,
        random_seed=3,
    )
    return source, preparation


def _train(data, mode="gaussian", activations=("tanh", "leaky_relu"), **more):
    source, preparation = data
    network = NetworkStructure(("g", "r"), ("logsigma",), (5, 4)).with_activations(
        activations, mode
    )
    options = {
        "epochs": 30,
        "learning_rate": 0.02,
        "early_stopping_patience": 4,
        "lr_scheduler": {"factor": 0.5, "patience": 1, "min_lr": 1e-5},
        "device": "cpu",
        "committee_size": MEMBERS,
    }
    if mode != "point":
        options.update(mse_warmup_epochs=2, input_noise_columns={"g": "g_err"})
    if mode == "gaussian":
        options.update(beta_nll=0.5)
    options.update(more)
    return train_committee(io.BytesIO(source), network, preparation, **options)


def _weights(result):
    members, _ = unpack_committee(result["checkpoint_bytes"])
    return [
        torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)[
            "model_state"
        ]
        for blob in members
    ]


def _same(first, second):
    return all(torch.equal(first[name], second[name]) for name in first)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["point", "gaussian", "mixture"])
def test_same_networks_as_one_after_another(data, mode, device, monkeypatch):
    together = _train(data, mode, device=device)
    with monkeypatch.context() as patch:
        patch.setattr(committee_module, "trains_together", lambda *_: False)
        in_turn = _train(data, mode, device=device)
    # The networks stopped at epochs of their own, with rates of their own.
    assert together["members"]["completed_epoch"].nunique() > 1
    for column in ("completed_epoch", "best_epoch", "seed"):
        assert list(together["members"][column]) == list(in_turn["members"][column])
    pd.testing.assert_frame_equal(
        together["history"], in_turn["history"], check_exact=False, rtol=1e-3, atol=1e-4
    )
    for a, b in zip(_weights(together), _weights(in_turn)):
        for name in a:
            assert torch.allclose(a[name], b[name], atol=2e-3), name


@pytest.mark.parametrize("device", DEVICES)
def test_networks_do_not_affect_each_other(data, device, monkeypatch):
    """Spoiling one network leaves the others the same to the last bit."""
    options = {"early_stopping_patience": None, "epochs": 6, "device": device}
    normal = _weights(_train(data, "mixture", **options))
    original = group_module._AdamRun

    class Spoiled(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if kwargs["seed"] == 3 + 104729:  # member 2
                self.optimizer.param_groups[0]["lr"] = 5.0

    monkeypatch.setattr(group_module, "_AdamRun", Spoiled)
    spoiled = _weights(_train(data, "mixture", **options))
    changed = [not _same(a, b) for a, b in zip(normal, spoiled)]
    assert changed == [False, True, False, False]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["point", "mixture"])
def test_resuming_after_any_epoch_changes_nothing(data, mode, device):
    states = []
    whole = _train(data, mode, on_run_state=states.append, device=device)
    finished = [len(state["finished"]) for state in states]
    assert finished[0] == 0 and finished[-1] == MEMBERS and len(set(finished)) > 2
    for state in states[:: 4 if device == "cpu" else 9] + states[-1:]:
        events = []
        resumed = _train(
            data, mode, resume_state=state, on_epoch=events.append, device=device
        )
        done = {event["member"] for event in events}
        assert done == {network["member"] for network in state["together"]}
        pd.testing.assert_frame_equal(
            resumed["history"], whole["history"], check_exact=True
        )
        pd.testing.assert_frame_equal(resumed["members"], whole["members"])
        assert all(_same(a, b) for a, b in zip(_weights(resumed), _weights(whole)))


def test_noise_in_blocks_and_from_the_file_is_the_same(data, monkeypatch):
    options = {"epochs": 3, "early_stopping_patience": None}
    whole = _train(data, **options)["history"]
    with monkeypatch.context() as patch:
        patch.setattr(data_module, "NOISE_VALUES", 1)
        blocks = _train(data, **options)["history"]
    monkeypatch.setattr(data_module, "_free_ram", lambda: 1000)
    from_file = _train(data, **options)
    assert from_file["data_location"] == "file"
    pd.testing.assert_frame_equal(blocks, whole, check_exact=True)
    pd.testing.assert_frame_equal(from_file["history"], whole, check_exact=True)


def test_a_split_without_validation_rows(data):
    source, _ = data
    preparation = fit_data_preparation(
        io.BytesIO(source),
        ["g", "r"],
        ["logsigma"],
        train_fraction=0.8,
        validation_fraction=0.0,
    )
    result = _train((source, preparation), epochs=3, early_stopping_patience=None)
    assert list(result["members"]["completed_epoch"]) == [3] * MEMBERS
    assert result["history"]["validation_loss"].isna().all()


@pytest.fixture
def double_precision(monkeypatch):
    """Rounding errors, which grow while training, stay far below 1e-9."""
    monkeypatch.setattr(torch, "float32", torch.float64)
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float)


CANDIDATES = [
    {"hidden_layers": [6], "activations": [["tanh", "relu"]]},
    {"hidden_layers": [3], "activations": [["sigmoid"]]},
    {"hidden_layers": [5, 4], "activations": [["tanh", "softplus"], ["silu"]]},
    {"hidden_layers": [3, 6], "activations": [["mish"], ["leaky_relu"]]},
    {"hidden_layers": [60], "activations": [["tanh"]]},
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["point", "gaussian", "mixture"])
def test_candidates_score_the_same_as_on_their_own(
    data, mode, device, tmp_path, double_precision
):
    """Other sizes, activations and learning rates in the group change nothing."""
    source, preparation = data
    more = {} if mode == "point" else {"input_noise_columns": {"g": "g_err"}}
    groups = {}
    search = run_candidate_search(
        io.BytesIO(source),
        ["g", "r"],
        ["logsigma"],
        preparation,
        candidates=CANDIDATES,
        learning_rates=[0.02, 0.005],
        output_mode=mode,
        max_epochs=25,
        patience=4,
        device=device,
        results_folder=tmp_path,
        on_epoch=lambda event: groups.setdefault(event["candidate"], event["group"]),
        **more,
    )
    assert len(search["results"]) == 14 == len(list(tmp_path.glob("*.json")))
    # One hidden layer, the much larger network, and two hidden layers.
    assert {len(group) for group in groups.values()} == {2, 6}
    assert len({tuple(group) for group in groups.values()}) == 3
    assert search["results"]["epochs_run"].nunique() > 1
    for row in search["results"].itertuples():
        layers = tuple(int(n) for n in row.hidden_layers.split("-"))
        alone = train_model(
            io.BytesIO(source),
            NetworkStructure(("g", "r"), ("logsigma",), layers).with_activations(
                tuple(row.activations.split(" / ")), mode
            ),
            preparation,
            epochs=25,
            learning_rate=row.learning_rate,
            early_stopping_patience=4,
            device=device,
            **more,
        )
        assert alone["best_validation_loss"] == pytest.approx(
            row.validation_loss, rel=0, abs=1e-9
        )
        assert (row.best_epoch, row.epochs_run) == (
            alone["best_epoch"],
            alone["completed_epoch"],
        )


def test_extra_weights_of_smaller_networks_stay_out_of_the_result(data):
    source, preparation = data
    networks = [
        NetworkStructure(("g", "r"), ("logsigma",), layers).with_activations(
            ("tanh", "relu"), "mixture"
        )
        for layers in ((3, 6), (6, 2))
    ]
    results = train_together(
        io.BytesIO(source),
        networks,
        preparation,
        [3, 3],
        learning_rate=[0.01, 0.02],
        epochs=2,
        device="cpu",
    )
    for network, result in zip(networks, results):
        saved = torch.load(io.BytesIO(result["checkpoint_bytes"]), weights_only=True)
        shapes = [tuple(value.shape) for value in saved["model_state"].values()]
        expected = build_network(network).state_dict().values()
        assert shapes == [tuple(value.shape) for value in expected]


def test_networks_with_different_outputs_are_refused(data):
    source, preparation = data
    structure = NetworkStructure(("g", "r"), ("logsigma",), (3,))
    networks = [structure.with_activations(("tanh",), m) for m in ("point", "mixture")]
    with pytest.raises(ValueError, match="same variables, output"):
        train_together(
            io.BytesIO(source),
            networks,
            preparation,
            [1, 2],
            learning_rate=0.01,
            epochs=1,
        )
