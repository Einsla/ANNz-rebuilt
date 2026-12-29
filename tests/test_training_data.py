"""Rows kept in GPU memory or RAM must train the same networks as the file."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from annz_rebuilt import (  # noqa: E402
    NetworkStructure,
    fit_data_preparation,
    train_model,
)
from annz_rebuilt import data_preparation as preparation_module  # noqa: E402
from annz_rebuilt import training_data as data_module  # noqa: E402
from annz_rebuilt.committee import train_committee, unpack_committee  # noqa: E402
from annz_rebuilt.optimisation import run_candidate_search  # noqa: E402
from annz_rebuilt.training_data import load_training_data  # noqa: E402

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    ),
]
NOISE = {"g": "g_err"}


@pytest.fixture(scope="module")
def data():
    """Several chunks, bad cells, bad errors and a row filter."""
    rng = np.random.default_rng(0)
    rows = 700
    g, r = rng.uniform(-1, 1, rows), rng.uniform(-1, 1, rows)
    target = 0.5 * g - 0.3 * r + rng.normal(0, 0.2, rows)
    error = np.full(rows, 0.05)
    error[::50] = -1.0
    error[1::50] = np.nan
    g[::33] = np.nan
    frame = pd.DataFrame({"g": g, "r": r, "g_err": error, "logsigma": target})
    source = frame.to_csv(index=False).encode()
    preparation = fit_data_preparation(
        io.BytesIO(source),
        ["g", "r"],
        ["logsigma"],
        rows_per_batch=150,
        batch_size=32,
        random_seed=3,
        row_filters=[{"column": "r", "min": -0.9, "max": None}],
    )
    return source, preparation


def _load(data, keep, device="cpu", noise=NOISE):
    source, preparation = data
    return load_training_data(
        io.BytesIO(source), preparation, device=device, noise_columns=noise, keep=keep
    )


def _network(mode="gaussian"):
    structure = NetworkStructure(("g", "r"), ("logsigma",), (5,))
    return structure.with_activations(("tanh",), mode)


def _places(device):
    return ["ram", "gpu"] if device == "cuda" else ["ram"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("noise", [None, NOISE])
def test_kept_rows_give_the_same_batches_as_the_file(data, device, noise):
    file = _load(data, "file", device, noise)
    for place in _places(device):
        kept = _load(data, place, device, noise)
        assert kept.location == place
        for epoch in (1, 2):
            seeds = {"shuffle_seed": 3 + epoch, "noise_seed": [7, epoch]}
            expected = list(file.train_batches(**seeds))
            actual = list(kept.train_batches(**seeds))
            assert len(actual) == len(expected) > 4
            for new, old in zip(actual, expected):
                assert new[0].device.type == device
                assert torch.equal(new[0], old[0]) and torch.equal(new[1], old[1])
        pairs = list(zip(kept.validation_batches(), file.validation_batches()))
        assert len(pairs) > 1
        for new, old in pairs:
            assert torch.equal(new[0], old[0]) and torch.equal(new[1], old[1])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["point", "gaussian", "mixture"])
def test_training_gives_the_same_network(data, device, mode):
    source, preparation = data
    noise = None if mode == "point" else NOISE
    results = [
        train_model(
            io.BytesIO(source),
            _network(mode),
            preparation,
            epochs=4,
            device=device,
            input_noise_columns=noise,
            training_data=_load(data, place, device, noise),
        )
        for place in ["file", *_places(device)]
    ]
    for result in results[1:]:
        pd.testing.assert_frame_equal(
            result["history"], results[0]["history"], check_exact=True
        )


def test_a_committee_reads_the_catalogue_once(data, monkeypatch):
    source, preparation = data
    reads = []
    original = preparation_module._read_chunks

    def counted(*args, **kwargs):
        reads.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(preparation_module, "_read_chunks", counted)
    result = train_committee(
        io.BytesIO(source),
        _network(),
        preparation,
        committee_size=3,
        epochs=4,
        device="cpu",
    )
    assert len(unpack_committee(result["checkpoint_bytes"])[0]) == 3
    assert result["data_location"] == "ram"
    # Once for the split and once for the rows, not twice per epoch.
    assert len(reads) == 2

    reads.clear()
    run_candidate_search(
        io.BytesIO(source),
        ["g", "r"],
        ["logsigma"],
        preparation,
        candidates=[
            {"hidden_layers": [3], "activations": [["tanh"]]},
            {"hidden_layers": [4], "activations": [["tanh"]]},
        ],
        learning_rates=[0.01],
        max_epochs=3,
        device="cpu",
    )
    assert len(reads) == 2


def test_too_little_memory_goes_back_to_the_file(data, monkeypatch):
    assert _load(data, "auto").location == "ram"
    monkeypatch.setattr(data_module, "_free_ram", lambda: 1000)
    assert _load(data, "auto").location == "file"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_full_gpu_leaves_the_rows_in_ram(data, monkeypatch):
    assert _load(data, "auto", "cuda").location == "gpu"
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1000, 1000))
    assert _load(data, "auto", "cuda").location == "ram"


def test_rows_loaded_for_other_settings_are_refused(data):
    source, preparation = data
    with pytest.raises(ValueError, match="other settings"):
        train_model(
            io.BytesIO(source),
            _network(),
            preparation,
            epochs=1,
            device="cpu",
            training_data=_load(data, "ram"),
        )
    with pytest.raises(ValueError, match="Only training on a GPU"):
        _load(data, "gpu")


def test_free_memory_is_found():
    assert data_module._free_ram() > 0
