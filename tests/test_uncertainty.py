"""Tests for Gaussian members, the modern committee and error propagation."""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from annz_rebuilt.architecture import Architecture
from annz_rebuilt.committee import (
    _pack_committee,
    combine_modern_committee,
    evaluate_modern_committee,
    predict_committee,
    predict_modern_committee,
    total_uncertainty,
    train_committee,
    unpack_committee,
    write_modern_predictions_csv,
)
from annz_rebuilt.data_preparation import fit_data_preparation, iter_prepared_batches
from annz_rebuilt.model_bundle import create_model_bundle, open_model_bundle
from annz_rebuilt.neural_network import predict_single, train_model
from annz_rebuilt.project import create_project_zip, open_project_zip

pytest.importorskip("torch")


def _linear_catalogue(rows, noise_sigma, seed, error=0.0):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(-1.0, 1.0, rows)
    x2 = rng.uniform(-1.0, 1.0, rows)
    y = 0.5 * x1 - 0.3 * x2 + rng.normal(0.0, noise_sigma, rows)
    frame = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "x1_err": np.full(rows, error),
            "x2_err": np.full(rows, error),
            "logsigma": y,
        }
    )
    return frame.to_csv(index=False).encode("utf-8")


def _prepare(source, batch_size=128, rows_per_batch=1000):
    return fit_data_preparation(
        io.BytesIO(source),
        ["x1", "x2"],
        ["logsigma"],
        rows_per_batch=rows_per_batch,
        batch_size=batch_size,
        train_fraction=0.7,
        validation_fraction=0.15,
        random_seed=7,
    )


def _gaussian_architecture(hidden=(16,)):
    return Architecture(
        ("x1", "x2"), ("logsigma",), hidden, "tanh", output_mode="gaussian"
    )


# ---------------------------------------------------------------------------
# Gaussian members
# ---------------------------------------------------------------------------


def test_gaussian_nll_recovers_known_noise_level_and_coverage():
    true_sigma = 0.2
    source = _linear_catalogue(3000, true_sigma, seed=1)
    preparation = _prepare(source)
    architecture = _gaussian_architecture()
    trained = train_committee(
        io.BytesIO(source),
        architecture,
        preparation,
        committee_size=1,
        epochs=40,
        learning_rate=0.01,
        device="cpu",
        committee_type="modern",
    )
    history = trained["history"]
    assert set(history["loss_type"]) == {"gaussian_nll"}
    assert "validation_mse" in history

    grid = np.column_stack([np.linspace(-0.8, 0.8, 50), np.linspace(0.6, -0.6, 50)])
    result = predict_modern_committee(
        grid, architecture, preparation, trained["checkpoint_bytes"], device="cpu"
    )
    learned = float(np.median(result["sigma_learned"]))
    assert learned == pytest.approx(true_sigma, rel=0.15)
    # One member: no committee disagreement; no errors: no input term.
    assert np.all(result["sigma_model"] == 0.0)
    assert np.all(result["sigma_input"] == 0.0)
    np.testing.assert_allclose(result["sigma_total"], result["sigma_learned"])

    report = evaluate_modern_committee(
        io.BytesIO(source),
        architecture,
        preparation,
        trained["checkpoint_bytes"],
        split="test",
        device="cpu",
    )
    assert report.loc[0, "coverage_68"] == pytest.approx(0.68, abs=0.08)
    assert report.loc[0, "sigma_input_method"].startswith("none")


def test_gaussian_network_is_adam_only_and_committee_types_are_checked():
    source = _linear_catalogue(200, 0.1, seed=2)
    preparation = _prepare(source, batch_size=32, rows_per_batch=100)
    gaussian = _gaussian_architecture((4,))
    point = Architecture(("x1", "x2"), ("logsigma",), (4,), "tanh")
    with pytest.raises(ValueError, match="Adam only"):
        train_model(io.BytesIO(source), gaussian, preparation, optimizer_name="vmmin")
    with pytest.raises(ValueError, match="only available with Adam"):
        train_model(
            io.BytesIO(source),
            point,
            preparation,
            optimizer_name="vmmin",
            input_noise_columns={"x1": "x1_err"},
        )
    with pytest.raises(ValueError, match="Gaussian"):
        train_committee(io.BytesIO(source), point, preparation, committee_type="modern")
    with pytest.raises(ValueError, match="point-output"):
        train_committee(io.BytesIO(source), gaussian, preparation)
    # Point networks keep their old config, so old checkpoint signatures match.
    assert "output_mode" not in point.to_config_dict()
    assert gaussian.to_config_dict()["output_mode"] == "gaussian"
    assert Architecture.from_config_dict(gaussian.to_config_dict()) == gaussian
    assert Architecture.from_config_dict(point.to_config_dict()) == point


def test_training_noise_is_reproducible_and_redrawn_each_epoch():
    source = _linear_catalogue(300, 0.05, seed=3, error=0.2)
    preparation = _prepare(source, batch_size=32, rows_per_batch=120)
    batches = list(
        iter_prepared_batches(
            io.BytesIO(source),
            preparation,
            split="train",
            error_columns={"x1": "x1_err"},
        )
    )
    errors = np.concatenate([batch[2] for batch in batches])
    np.testing.assert_allclose(errors[:, 0], 0.2 / preparation.input_scale[0])
    assert np.all(errors[:, 1] == 0.0)

    architecture = _gaussian_architecture((6,))

    def run(noise):
        return train_model(
            io.BytesIO(source),
            architecture,
            preparation,
            epochs=3,
            learning_rate=0.01,
            device="cpu",
            initialization_seed=11,
            input_noise_columns=noise,
        )["history"]

    with_noise_a = run({"x1": "x1_err", "x2": "x2_err"})
    with_noise_b = run({"x1": "x1_err", "x2": "x2_err"})
    without_noise = run(None)
    pd.testing.assert_frame_equal(with_noise_a, with_noise_b)
    assert not np.allclose(
        with_noise_a["training_loss"], without_noise["training_loss"]
    )


# ---------------------------------------------------------------------------
# Committee combination maths
# ---------------------------------------------------------------------------


def test_modern_committee_combination_maths():
    member_mu = np.array([[[1.0], [2.0]], [[2.0], [2.0]], [[3.0], [5.0]]])
    member_sigma = np.array([[[0.1], [1.0]], [[0.2], [2.0]], [[0.2], [2.0]]])
    combined = combine_modern_committee(member_mu, member_sigma)
    np.testing.assert_allclose(combined["prediction"], [[2.0], [3.0]])
    # Population standard deviation (ddof=0) of member means.
    np.testing.assert_allclose(
        combined["sigma_model"], [[np.sqrt(2.0 / 3.0)], [np.sqrt(2.0)]]
    )
    np.testing.assert_allclose(
        combined["sigma_learned"],
        [[np.sqrt((0.01 + 0.04 + 0.04) / 3.0)], [np.sqrt(3.0)]],
    )
    total = total_uncertainty(
        np.array([3.0]), np.array([4.0]), np.array([12.0]), include_sigma_input=True
    )
    np.testing.assert_allclose(total, [13.0])
    without_input = total_uncertainty(
        np.array([3.0]), np.array([4.0]), np.array([3.0]), include_sigma_input=False
    )
    np.testing.assert_allclose(without_input, [5.0])
    with pytest.raises(ValueError):
        combine_modern_committee(member_mu, member_sigma[:2])
    with pytest.raises(ValueError):
        combine_modern_committee(member_mu, -member_sigma)


# ---------------------------------------------------------------------------
# Error propagation and export
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def modern_committee():
    source = _linear_catalogue(600, 0.1, seed=4, error=0.01)
    preparation = _prepare(source, batch_size=64, rows_per_batch=250)
    architecture = _gaussian_architecture((8,))
    trained = train_committee(
        io.BytesIO(source),
        architecture,
        preparation,
        committee_size=3,
        epochs=5,
        learning_rate=0.01,
        device="cpu",
        committee_type="modern",
        input_noise_columns={"x1": "x1_err", "x2": "x2_err"},
    )
    return source, preparation, architecture, trained["checkpoint_bytes"]


def test_monte_carlo_matches_jacobian_for_near_linear_model(modern_committee):
    _, preparation, architecture, checkpoint = modern_committee
    inputs = np.column_stack([np.linspace(-0.7, 0.7, 12), np.linspace(0.5, -0.5, 12)])
    errors = np.column_stack([np.full(12, 0.01), np.full(12, 0.02)])
    common = dict(input_errors=errors, device="cpu")
    jacobian = predict_modern_committee(
        inputs, architecture, preparation, checkpoint, **common
    )
    monte_carlo = predict_modern_committee(
        inputs,
        architecture,
        preparation,
        checkpoint,
        sigma_input_method="monte_carlo",
        mc_draws=4000,
        random_seed=5,
        **common,
    )
    assert np.all(jacobian["sigma_input"] > 0)
    np.testing.assert_allclose(
        monte_carlo["sigma_input"], jacobian["sigma_input"], rtol=0.1
    )
    # The other components do not depend on how sigma_input is estimated.
    for key in ("prediction", "sigma_model", "sigma_learned"):
        np.testing.assert_allclose(monte_carlo[key], jacobian[key])
    assert np.all(jacobian["sigma_model"] > 0)
    # Monte Carlo is reproducible for a fixed seed.
    again = predict_modern_committee(
        inputs,
        architecture,
        preparation,
        checkpoint,
        sigma_input_method="monte_carlo",
        mc_draws=4000,
        random_seed=5,
        **common,
    )
    np.testing.assert_array_equal(again["sigma_input"], monte_carlo["sigma_input"])


def test_modern_prediction_csv_and_evaluation_columns(modern_committee, tmp_path):
    source, preparation, architecture, checkpoint = modern_committee
    output = tmp_path / "modern.csv"
    summary = write_modern_predictions_csv(
        io.BytesIO(source),
        output,
        architecture,
        preparation,
        checkpoint,
        error_columns={"x1": "x1_err", "x2": "x2_err"},
        sigma_input_method="monte_carlo",
        mc_draws=50,
        device="cpu",
    )
    frame = pd.read_csv(output)
    assert summary["predicted_rows"] == len(frame) == 600
    expected = ["source_row"] + [
        f"logsigma_{suffix}"
        for suffix in (
            "prediction",
            "sigma_input",
            "sigma_model",
            "sigma_learned",
            "sigma_total",
            "lower_68",
            "upper_68",
        )
    ]
    assert list(frame.columns) == expected
    total = np.sqrt(
        frame["logsigma_sigma_input"] ** 2
        + frame["logsigma_sigma_model"] ** 2
        + frame["logsigma_sigma_learned"] ** 2
    )
    np.testing.assert_allclose(frame["logsigma_sigma_total"], total, rtol=1e-6)
    np.testing.assert_allclose(
        frame["logsigma_upper_68"] - frame["logsigma_lower_68"], 2 * total, rtol=1e-6
    )

    with_input = evaluate_modern_committee(
        io.BytesIO(source),
        architecture,
        preparation,
        checkpoint,
        error_columns={"x1": "x1_err", "x2": "x2_err"},
        device="cpu",
    )
    without_input = evaluate_modern_committee(
        io.BytesIO(source),
        architecture,
        preparation,
        checkpoint,
        error_columns={"x1": "x1_err", "x2": "x2_err"},
        include_sigma_input=False,
        device="cpu",
    )
    for column in ("coverage_68", "mean_sigma_input", "mean_sigma_total", "RMSE"):
        assert column in with_input
    assert 0.0 <= with_input.loc[0, "coverage_68"] <= 1.0
    assert with_input.loc[0, "mean_sigma_input"] > 0
    assert (
        without_input.loc[0, "mean_sigma_total"] < with_input.loc[0, "mean_sigma_total"]
    )
    with pytest.raises(ValueError, match="modern committee"):
        predict_committee(
            np.zeros((1, 2)), architecture, preparation, checkpoint, device="cpu"
        )


# ---------------------------------------------------------------------------
# Backward compatibility
# ---------------------------------------------------------------------------


def _rewrite_manifest(blob, manifest_name, update):
    source = zipfile.ZipFile(io.BytesIO(blob))
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for name in source.namelist():
            data = source.read(name)
            if name == manifest_name:
                manifest = json.loads(data)
                update(manifest)
                data = json.dumps(manifest).encode()
            archive.writestr(name, data)
    return output.getvalue()


@pytest.mark.parametrize("old_version", [1, 2])
def test_old_point_model_bundles_still_load_and_predict(old_version):
    source = _linear_catalogue(200, 0.1, seed=6, error=0.05)
    preparation = _prepare(source, batch_size=32, rows_per_batch=100)
    point = Architecture(("x1", "x2"), ("logsigma",), (5,), "tanh")
    trained = train_model(
        io.BytesIO(source), point, preparation, epochs=2, device="cpu"
    )
    bundle = create_model_bundle(
        point.to_config_dict(),
        preparation.to_config_dict(),
        trained["checkpoint_bytes"],
        training_config={
            "optimizer": "adam",
            "prediction_error_columns": {"x1": "x1_err"},
        },
    )

    def make_old(manifest):
        manifest["format_version"] = old_version
        if old_version == 1:
            manifest.pop("committee_metadata", None)
            manifest.pop("bundle_metadata", None)

    old_bundle = _rewrite_manifest(bundle, "model.json", make_old)
    restored = open_model_bundle(old_bundle)
    architecture = Architecture.from_config_dict(restored.architecture)
    assert architecture == point and architecture.output_mode == "point"
    result = predict_single(
        np.array([[0.1, -0.2]]),
        architecture,
        preparation,
        restored.checkpoint_bytes,
        input_errors=np.array([[0.05, 0.0]]),
        device="cpu",
    )
    assert result["prediction"].shape == (1, 1)
    assert result["input_error_std"][0, 0] > 0


def test_format_one_committee_checkpoint_still_predicts():
    source = _linear_catalogue(200, 0.1, seed=8)
    preparation = _prepare(source, batch_size=32, rows_per_batch=100)
    point = Architecture(("x1", "x2"), ("logsigma",), (5,), "tanh")
    trained = train_committee(
        io.BytesIO(source), point, preparation, committee_size=3, epochs=1, device="cpu"
    )
    members, _ = unpack_committee(trained["checkpoint_bytes"])

    def make_format_one(manifest):
        manifest["format_version"] = 1
        for key in ("committee_type", "output_mode", "input_noise_columns"):
            manifest["metadata"].pop(key, None)

    old = _rewrite_manifest(
        _pack_committee(members, {"committee_size": 3}),
        "committee.json",
        make_format_one,
    )
    _, metadata = unpack_committee(old)
    assert metadata["committee_type"] == "legacy"
    result = predict_committee(
        np.array([[0.2, 0.1]]), point, preparation, old, device="cpu"
    )
    assert result["prediction"].shape == (1, 1)


def test_modern_bundle_and_project_round_trip(modern_committee):
    _, preparation, architecture, checkpoint = modern_committee
    training_config = {
        "optimizer": "adam",
        "committee_enabled": True,
        "committee_size": 3,
        "committee_type": "modern",
        "output_mode": "gaussian",
        "input_noise_columns": {"x1": "x1_err", "x2": "x2_err"},
        "sigma_input_method": "monte_carlo",
        "mc_draws": 200,
        "include_sigma_input_in_total": False,
    }
    blob = create_model_bundle(
        architecture.to_export_config_dict(),
        preparation.to_config_dict(),
        checkpoint,
        training_config=training_config,
    )
    manifest = json.loads(zipfile.ZipFile(io.BytesIO(blob)).read("model.json"))
    assert manifest["format_version"] == 3
    bundle = open_model_bundle(blob)
    assert Architecture.from_config_dict(bundle.architecture) == architecture
    for key, value in training_config.items():
        assert bundle.training_config[key] == value
    assert bundle.committee_metadata["committee_type"] == "modern"

    project = open_project_zip(
        create_project_zip(
            architecture.to_export_config_dict(),
            data_preparation_config=preparation.to_config_dict(),
            checkpoint_bytes=checkpoint,
            training_config=training_config,
        )
    )
    assert project.architecture["output_mode"] == "gaussian"
    assert project.training_config["committee_type"] == "modern"


def test_format_five_project_zip_still_opens():
    architecture = Architecture(("x1", "x2"), ("logsigma",), (5,), "tanh")
    blob = create_project_zip(architecture.to_config_dict())

    def make_old(manifest):
        manifest["format_version"] = 5

    project = open_project_zip(_rewrite_manifest(blob, "project.json", make_old))
    assert Architecture.from_config_dict(project.architecture) == architecture
