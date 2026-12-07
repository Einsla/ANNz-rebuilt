"""Gaussian is the default output, point is the baseline, Adam is the only optimiser."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from annz_rebuilt import compare_point_and_gaussian  # noqa: E402
from annz_rebuilt.architecture import (  # noqa: E402
    DEFAULT_SIGMA_FLOOR,
    Architecture,
    NetworkStructure,
    architecture_from_selections,
)
from annz_rebuilt.committee import (  # noqa: E402
    evaluate_committee,
    predict_committee,
    train_committee,
    unpack_committee,
)
from annz_rebuilt.data_preparation import fit_data_preparation  # noqa: E402
from annz_rebuilt.neural_network import (  # noqa: E402
    STANDARD_CHECKPOINT_KEYS,
    _gaussian_nll,
    _pack_checkpoint,
    _read_checkpoint,
    _signature,
    build_network,
    evaluate_model,
    predict_single,
    split_output,
    train_model,
)


def _catalogue(rows=400, noise=0.1, seed=0) -> bytes:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.uniform(-1, 1, rows), rng.uniform(-1, 1, rows)
    y = 0.5 * x1 - 0.3 * x2 + rng.normal(0, noise, rows)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y}).to_csv(index=False).encode()


@pytest.fixture
def data():
    source = _catalogue()
    preparation = fit_data_preparation(
        io.BytesIO(source),
        ["x1", "x2"],
        ["y"],
        rows_per_batch=200,
        batch_size=32,
        train_fraction=0.7,
        validation_fraction=0.15,
        random_seed=3,
    )
    return source, preparation, NetworkStructure(("x1", "x2"), ("y",), (8,))


def test_gaussian_is_the_default_output_everywhere():
    assert Architecture(("a",), ("b",), (4,), ("tanh",)).output_mode == "gaussian"
    structure = NetworkStructure(("a",), ("b",), (4,))
    assert structure.with_activations(("tanh",)).is_probabilistic
    assert architecture_from_selections(["a"], ["b"], [4], ["tanh"]).is_probabilistic
    gaussian = structure.with_activations(("tanh",))
    assert gaussian.sigma_floor == DEFAULT_SIGMA_FLOOR == 1e-3
    assert gaussian.to_config_dict()["sigma_floor"] == 1e-3
    assert (
        "sigma_floor"
        not in structure.with_activations(("tanh",), "point").to_config_dict()
    )


def test_adam_is_the_only_optimiser(data):
    source, preparation, structure = data
    with pytest.raises(TypeError):
        train_model(
            io.BytesIO(source),
            structure.with_activations(("tanh",)),
            preparation,
            optimizer_name="vmmin",
        )
    with pytest.raises(ImportError):
        import annz_rebuilt.legacy_vmmin  # noqa: F401


def test_point_baseline_trains_continues_evaluates_and_predicts(data):
    source, preparation, structure = data
    point = structure.with_activations(("tanh",), "point")
    first = train_model(io.BytesIO(source), point, preparation, epochs=2, device="cpu")
    second = train_model(
        io.BytesIO(source),
        point,
        preparation,
        epochs=2,
        checkpoint_bytes=first["checkpoint_bytes"],
        device="cpu",
    )
    assert second["completed_epoch"] == 4
    assert "loss_type" not in second["history"]  # plain MSE history
    assert second["training_settings"]["gradient_clip_norm"] is None
    report = evaluate_model(
        io.BytesIO(source), point, preparation, second["checkpoint_bytes"], device="cpu"
    )
    assert set(report.columns) >= {"MAE", "RMSE", "R2"}
    assert "Q2" not in report.columns
    result = predict_single(
        np.array([[0.2, -0.4]]),
        point,
        preparation,
        second["checkpoint_bytes"],
        device="cpu",
    )
    assert result["prediction"].shape == (1, 1)

    committee = train_committee(
        io.BytesIO(source), point, preparation, committee_size=3, epochs=1, device="cpu"
    )
    _, metadata = unpack_committee(committee["checkpoint_bytes"])
    assert metadata["committee_type"] == "legacy" and "optimizer" not in metadata
    legacy_report = evaluate_committee(
        io.BytesIO(source),
        point,
        preparation,
        committee["checkpoint_bytes"],
        device="cpu",
    )
    assert "mean_committee_std" in legacy_report and "Q2" not in legacy_report
    assert "mean_committee_std" in evaluate_committee(
        io.BytesIO(source),
        point,
        preparation,
        committee["checkpoint_bytes"],
        device="cpu",
    )
    assert predict_committee(
        np.array([[0.1, 0.1]]), point, preparation, committee["checkpoint_bytes"]
    )["prediction"].shape == (1, 1)


def test_gaussian_committee_is_modern_by_default(data):
    source, preparation, structure = data
    committee = train_committee(
        io.BytesIO(source),
        structure.with_activations(("tanh",)),
        preparation,
        committee_size=2,
        epochs=1,
        device="cpu",
    )
    _, metadata = unpack_committee(committee["checkpoint_bytes"])
    assert metadata["committee_type"] == "modern"


def test_old_checkpoints_are_rejected_clearly(data):
    source, preparation, structure = data
    architecture = structure.with_activations(("tanh",))
    model = build_network(architecture)
    optimizer = torch.optim.Adam(model.parameters())
    blob = _pack_checkpoint(
        torch, model, optimizer, 0, _signature(architecture, preparation), []
    )
    state = torch.load(io.BytesIO(blob), weights_only=True)
    state["format_version"] = 1  # as written before 5.0.0 (could be vmmin)
    buffer = io.BytesIO()
    torch.save(state, buffer)
    with pytest.raises(ValueError, match="before version 5.0.0"):
        train_model(
            io.BytesIO(source),
            architecture,
            preparation,
            epochs=1,
            checkpoint_bytes=buffer.getvalue(),
            device="cpu",
        )


def _fresh_checkpoint_parts(data):
    _, preparation, structure = data
    architecture = structure.with_activations(("tanh",))
    model = build_network(architecture)
    optimizer = torch.optim.Adam(model.parameters())
    return model, optimizer, _signature(architecture, preparation)


def test_extra_state_is_saved_and_read_back(data):
    model, optimizer, signature = _fresh_checkpoint_parts(data)
    blob = _pack_checkpoint(
        torch, model, optimizer, 7, signature, [], {"best_epoch": 4}
    )
    state = _read_checkpoint(blob, torch, torch.device("cpu"), signature)
    assert state["best_epoch"] == 4
    assert state["epoch"] == 7  # the standard value is untouched
    assert STANDARD_CHECKPOINT_KEYS <= set(state)


@pytest.mark.parametrize(
    "extra, clashes",
    [
        ({"epoch": 99}, "epoch"),
        ({"best_epoch": 3, "signature": "x", "history": []}, "history, signature"),
    ],
)
def test_extra_state_cannot_replace_standard_keys(data, extra, clashes):
    model, optimizer, signature = _fresh_checkpoint_parts(data)
    with pytest.raises(ValueError, match=clashes):
        _pack_checkpoint(torch, model, optimizer, 7, signature, [], extra)


# ---------------------------------------------------------------------------
# Gaussian-training safeguards
# ---------------------------------------------------------------------------


def test_sigma_floor_is_respected():
    architecture = Architecture(("a",), ("b",), (3,), ("tanh",), sigma_floor=0.05)
    raw = torch.tensor([[0.0, -1000.0], [1.0, 3.0]])
    _, sigma = split_output(raw, architecture)
    assert float(sigma.min()) == pytest.approx(0.05)
    with pytest.raises(ValueError, match="sigma floor"):
        Architecture(("a",), ("b",), (3,), ("tanh",), sigma_floor=0)


def test_beta_zero_is_the_ordinary_gaussian_nll():
    generator = torch.Generator().manual_seed(1)
    mu = torch.randn(50, 2, generator=generator)
    target = torch.randn(50, 2, generator=generator)
    sigma = torch.rand(50, 2, generator=generator) + 0.1
    expected = torch.nn.functional.gaussian_nll_loss(mu, target, sigma.square())
    assert float(_gaussian_nll(mu, target, sigma)) == pytest.approx(float(expected))
    assert float(_gaussian_nll(mu, target, sigma, beta=0.5)) != pytest.approx(
        float(expected)
    )


def test_mse_warm_start_epochs_are_never_selected(data):
    source, preparation, structure = data
    result = train_model(
        io.BytesIO(source),
        structure.with_activations(("tanh",)),
        preparation,
        epochs=5,
        learning_rate=0.01,
        mse_warmup_epochs=3,
        early_stopping_patience=1,
        device="cpu",
    )
    loss_types = result["history"]["loss_type"].tolist()
    assert loss_types[:3] == ["mse_warmup"] * 3
    assert loss_types[3] == "gaussian_nll"
    assert result["best_epoch"] > 3
    assert result["training_settings"]["mse_warmup_epochs"] == 3


def test_gradient_clipping_limits_the_update(data, monkeypatch):
    source, preparation, structure = data
    norms = []
    original = torch.nn.utils.clip_grad_norm_

    def recording_clip(parameters, max_norm, *args, **kwargs):
        norms.append(max_norm)
        return original(parameters, max_norm, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", recording_clip)
    gaussian = train_model(
        io.BytesIO(source),
        structure.with_activations(("tanh",)),
        preparation,
        epochs=1,
        device="cpu",
    )
    assert norms and set(norms) == {5.0}
    assert gaussian["training_settings"]["gradient_clip_norm"] == 5.0
    norms.clear()
    train_model(
        io.BytesIO(source),
        structure.with_activations(("tanh",)),
        preparation,
        epochs=1,
        gradient_clip_norm=0,
        device="cpu",
    )
    assert norms == []
    # And the clip really bounds the gradient norm.
    layer = torch.nn.Linear(3, 1)
    layer.weight.grad = torch.full_like(layer.weight, 100.0)
    layer.bias.grad = torch.full_like(layer.bias, 100.0)
    original(layer.parameters(), 1.0)
    total = torch.sqrt(sum(p.grad.square().sum() for p in layer.parameters()))
    assert float(total) == pytest.approx(1.0, rel=1e-4)


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------


def test_health_check_reports_all_metrics(data):
    source, preparation, structure = data
    report = compare_point_and_gaussian(
        io.BytesIO(source),
        structure,
        preparation,
        hidden_activations=("tanh",),
        epochs=30,
        learning_rate=0.01,
        seed=4,
        device="cpu",
    )
    table = report["table"]
    assert list(table["model"]) == ["point (baseline)", "gaussian"]
    for column in ("RMSE", "bias", "rms_residual", "mean_sigma_learned", "coverage_68"):
        assert column in table
    gaussian = table.iloc[1]
    assert 0 <= gaussian["coverage_68"] <= 1
    assert gaussian["mean_sigma_learned"] > 0
    assert set(report["training"]) == {"point", "gaussian"}
    assert isinstance(report["warnings"], list)


def test_health_check_warns_when_gaussian_is_clearly_worse(data):
    source, preparation, structure = data
    report = compare_point_and_gaussian(
        io.BytesIO(source),
        structure,
        preparation,
        hidden_activations=("tanh",),
        epochs=1,
        learning_rate=0.01,
        seed=4,
        rmse_tolerance=-0.99,  # any Gaussian RMSE now counts as "worse"
        coverage_range=(0.0, 0.0),
        device="cpu",
    )
    assert any("worse than the point baseline" in w for w in report["warnings"])
    assert any("68% coverage" in w for w in report["warnings"])
