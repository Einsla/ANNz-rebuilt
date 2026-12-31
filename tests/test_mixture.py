"""Mixture (several-peak) output: the maths, training and the web app."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from annz_rebuilt.architecture import Architecture  # noqa: E402
from annz_rebuilt.committee import (  # noqa: E402
    evaluate_modern_committee,
    modern_output_columns,
    predict_modern_committee,
    read_pdf_row,
    train_committee,
    write_modern_predictions_csv,
)
from annz_rebuilt.data_preparation import fit_data_preparation  # noqa: E402
from annz_rebuilt.mixture import (  # noqa: E402
    density_curve,
    find_peaks,
    mixture_cdf,
    mixture_log_pdf,
    mixture_moments,
    mixture_pdf,
    mixture_quantiles,
)
from annz_rebuilt.model_bundle import (  # noqa: E402
    create_model_bundle,
    open_model_bundle,
)
from annz_rebuilt.neural_network import (  # noqa: E402
    _gaussian_nll,
    _mixture_nll,
    split_mixture,
    split_output,
    train_model,
)


def _density(*gaussians):
    """(weights, means, sigmas) of one object from (w, mu, sigma) triples."""
    return tuple(np.array([values], dtype=float) for values in zip(*gaussians))


def _architecture(components=3, hidden=(24,), targets=("z",)):
    return Architecture(
        ("x",), targets, hidden, ("tanh",) * len(hidden), "mixture", 1e-3, components
    )


def _two_answer_catalogue(rows=3000, seed=1) -> bytes:
    """x < 0: one answer (1.0). x > 0: 0.3 (60%) or 2.0 (40%)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, rows)
    low = rng.random(rows) < 0.6
    z = np.where(x < 0, 1.0, np.where(low, 0.3, 2.0)) + rng.normal(0, 0.05, rows)
    return pd.DataFrame({"x": x, "x_err": 0.01, "z": z}).to_csv(index=False).encode()


def test_density_maths_matches_numerical_integration():
    density = _density((0.5, 0.3, 0.1), (0.3, 2.0, 0.2), (0.2, 0.6, 0.4))
    x = np.linspace(-4, 6, 200_001)
    p = mixture_pdf(x[None, :], *density)[0]
    step = x[1] - x[0]
    mean, sigma = mixture_moments(*density)
    assert np.isclose(p.sum() * step, 1.0)
    assert np.isclose((p * x).sum() * step, mean[0])
    assert np.isclose(np.sqrt((p * (x - mean[0]) ** 2).sum() * step), sigma[0])
    assert np.isclose(p[x < 0.7].sum() * step, mixture_cdf([0.7], *density)[0], atol=1e-4)
    assert np.isclose(mixture_cdf(mixture_quantiles(0.16, *density), *density)[0], 0.16)
    middle = mixture_pdf(np.array([[0.7]]), *density)[0, 0]
    assert np.isclose(np.exp(mixture_log_pdf([0.7], *density))[0], middle)
    # Far from every peak the density underflows, but its logarithm does not.
    assert np.isfinite(mixture_log_pdf([1e4], *density)).all()

    peaks = find_peaks(*density)
    assert peaks["count"][0] == 2
    dip = x[(x > 0.5) & (x < 1.9)][np.argmin(p[(x > 0.5) & (x < 1.9)])]
    # Cutting at a grid point near the dip changes the pieces only slightly.
    for i, inside in enumerate((x < dip, x >= dip)):
        mass = p[inside].sum() * step
        centre = (p * x)[inside].sum() * step / mass
        width = np.sqrt((p * (x - centre) ** 2)[inside].sum() * step / mass)
        assert np.isclose(peaks["probability"][0, i], mass, atol=0.01)
        assert np.isclose(peaks["centre"][0, i], centre, atol=0.01)
        assert np.isclose(peaks["sigma"][0, i], width, atol=0.02)
    assert np.isnan(peaks["centre"][0, 2])


def test_peaks_ignore_ripples_and_tiny_bumps_and_find_narrow_ones():
    # Members that nearly agree make one peak, equal to the whole density.
    ripple = _density((0.5, 1.0, 0.1), (0.5, 1.21, 0.1))
    found = find_peaks(*ripple)
    mean, sigma = mixture_moments(*ripple)
    assert found["count"][0] == 1 and found["probability"][0, 0] == 1
    assert np.isclose(found["centre"][0, 0], mean[0])
    assert np.isclose(found["sigma"][0, 0], sigma[0])
    tiny = find_peaks(*_density((0.98, 0.0, 0.1), (0.02, 3.0, 0.1)))
    assert tiny["count"][0] == 1 and np.isclose(tiny["probability"][0, 0], 0.98)
    narrow = find_peaks(*_density((0.3, 0.0, 1e-3), (0.7, 50.0, 5.0)))
    assert narrow["count"][0] == 2
    assert np.allclose(narrow["centre"][0, :2], [50.0, 0.0], atol=0.05)
    x, p = density_curve(*(a[0] for a in _density((0.3, 0.0, 1e-3), (0.7, 50.0, 5.0))))
    assert np.isclose(p.max(), 0.3 / (1e-3 * np.sqrt(2 * np.pi)), rtol=0.01)


def test_mixture_loss_equals_the_gaussian_loss_when_the_gaussians_coincide():
    import torch

    architecture = _architecture(components=2, targets=("z", "y"))
    torch.manual_seed(0)
    one = torch.randn(5, 2, 1)  # one mean and one width per target
    raw = torch.cat(
        [torch.randn(5, 4), one.repeat(1, 1, 2).reshape(5, 4), torch.zeros(5, 4)], dim=1
    )
    log_weights, means, sigmas = split_mixture(raw, architecture)
    assert torch.allclose(log_weights.exp().sum(dim=2), torch.ones(5, 2))
    mean, sigma = split_output(raw, architecture)
    assert torch.allclose(mean, means[:, :, 0], atol=1e-6)
    assert torch.allclose(sigma, sigmas[:, :, 0], atol=1e-5)
    target = torch.randn(5, 2)
    assert torch.isclose(
        _mixture_nll(raw, target, architecture),
        _gaussian_nll(mean, target, sigma),
        atol=1e-4,
    )


def test_architecture_settings_and_checks():
    architecture = _architecture(components=4, targets=("z", "y"))
    assert architecture.n_network_outputs == 24 and architecture.is_probabilistic
    config = architecture.to_config_dict()
    assert Architecture.from_config_dict(config) == architecture
    # Gaussian settings are unchanged, so saved Gaussian models still open.
    gaussian = Architecture(("x",), ("z",), (4,), ("tanh",))
    assert "n_components" not in gaussian.to_config_dict()
    for wrong in (1, 11):
        with pytest.raises(ValueError, match="2 to 10"):
            _architecture(components=wrong)
    data = _two_answer_catalogue(100)
    preparation = fit_data_preparation(io.BytesIO(data), ("x",), ("z",))
    with pytest.raises(ValueError, match="beta-NLL"):
        train_model(
            io.BytesIO(data), _architecture(), preparation, epochs=1, beta_nll=0.5
        )


@pytest.fixture(scope="module")
def two_answers():
    data = _two_answer_catalogue()
    preparation = fit_data_preparation(io.BytesIO(data), ("x",), ("z",), batch_size=128)
    architecture = _architecture()
    trained = train_committee(
        io.BytesIO(data),
        architecture,
        preparation,
        committee_size=2,
        epochs=60,
        learning_rate=0.01,
        early_stopping_patience=15,
        device="cpu",
    )
    return data, preparation, architecture, trained["checkpoint_bytes"]


def test_committee_reports_both_answers_and_not_the_middle(two_answers):
    data, preparation, architecture, checkpoint = two_answers
    result = predict_modern_committee(
        np.array([[-0.5], [0.5]]), architecture, preparation, checkpoint, device="cpu"
    )
    assert result["n_peaks"][:, 0].tolist() == [1, 2]
    assert np.isclose(result["prediction"][0, 0], 1.0, atol=0.05)
    # The mean lies between the answers; the prediction is one of them.
    assert 0.7 < result["mean"][1, 0] < 1.3
    assert np.allclose(result["peak_centre"][1, 0, :2], [0.3, 2.0], atol=0.05)
    assert np.allclose(result["peak_probability"][1, 0, :2], [0.6, 0.4], atol=0.08)
    assert np.allclose(result["peak_sigma"][1, 0, :2], 0.05, atol=0.03)
    assert result["prediction"][1, 0] == result["peak_centre"][1, 0, 0]

    report = evaluate_modern_committee(
        io.BytesIO(data), architecture, preparation, checkpoint, device="cpu"
    )
    row = report.iloc[0]
    assert 40 < row["multi_peak_percent"] < 60
    assert 0.6 < row["coverage_68"] < 0.76
    assert row["NLL"] < row["NLL_one_gaussian"] - 0.5
    example = report.attrs["density_examples"][0]
    assert len(example["peaks"]) == 2 and len(example["x"]) == len(example["density"])


def test_input_errors_widen_the_peaks_the_same_way_with_both_methods(two_answers):
    _, preparation, architecture, checkpoint = two_answers
    values, errors = np.array([[-0.5], [0.5]]), np.full((2, 1), 0.02)
    arguments = (values, architecture, preparation, checkpoint)
    plain = predict_modern_committee(*arguments, device="cpu")
    results = {
        method: predict_modern_committee(
            *arguments,
            input_errors=errors,
            sigma_input_method=method,
            mc_draws=4000,
            device="cpu",
        )
        for method in ("jacobian", "monte_carlo")
    }
    assert np.allclose(plain["sigma_input"], 0)
    for result in results.values():
        assert (result["sigma_input"] > 0).all()
        parts = ("sigma_model", "sigma_learned", "sigma_input")
        total = np.sqrt(sum(result[name] ** 2 for name in parts))
        assert np.allclose(result["sigma_total"], total)
        assert np.allclose(result["mean"], plain["mean"])
    assert np.allclose(
        results["jacobian"]["sigma_input"],
        results["monte_carlo"]["sigma_input"],
        rtol=0.15,
    )
    left_out = predict_modern_committee(
        *arguments, input_errors=errors, include_sigma_input=False, device="cpu"
    )
    assert np.allclose(left_out["sigma_total"], plain["sigma_total"])
    assert (left_out["sigma_input"] > 0).all()


def test_prediction_file_and_saved_model(two_answers, tmp_path):
    data, preparation, architecture, checkpoint = two_answers
    blob = create_model_bundle(
        architecture.to_export_config_dict(),
        preparation.to_config_dict(),
        checkpoint,
        training_config={"committee_enabled": True, "committee_size": 2},
    )
    bundle = open_model_bundle(blob)
    restored = Architecture.from_config_dict(bundle.architecture)
    assert restored == architecture
    result = write_modern_predictions_csv(
        io.BytesIO(data),
        tmp_path / "p.csv",
        restored,
        preparation,
        bundle.checkpoint_bytes,
        error_columns={"x": "x_err"},
        device="cpu",
    )
    frame = pd.read_csv(tmp_path / "p.csv")
    expected = [f"z_{suffix}" for suffix in modern_output_columns(architecture)]
    assert list(frame.columns) == ["source_row", *expected]
    assert result["multi_peak_rows"] == (frame["z_n_peaks"] > 1).sum() > 1000
    one_peak = frame[frame["z_n_peaks"] == 1]
    assert one_peak["z_peak2"].isna().all()
    assert (frame["z_prediction"] == frame["z_peak1"]).all()
    assert (frame["z_lower_68"] < frame["z_upper_68"]).all()


def test_full_pdf_file_gives_back_the_same_density(two_answers, tmp_path):
    _, preparation, architecture, checkpoint = two_answers
    x = [0.5, None, -0.5]
    source = pd.DataFrame({"x": x}).to_csv(index=False, na_rep="nan").encode()
    path = tmp_path / "pdf.csv"
    written = write_modern_predictions_csv(
        io.BytesIO(source),
        tmp_path / "p.csv",
        architecture,
        preparation,
        checkpoint,
        device="cpu",
        pdf_path=path,
    )
    frame = pd.read_csv(path)
    assert frame["source_row"].tolist() == [1, 3]
    assert frame.shape[1] == 1 + 3 * 2 * 3  # weight, mean, sigma; 2 members x 3
    weights = frame.filter(like="_weight")
    assert np.allclose(weights.sum(axis=1), 1.0, atol=1e-5)
    predicted = pd.read_csv(tmp_path / "p.csv")
    (curve,) = read_pdf_row(path, 1)
    assert curve["target"] == "z" and len(curve["peaks"]) == 2
    assert np.isclose(curve["peaks"][0]["centre"], predicted["z_prediction"][0], atol=1e-4)
    assert np.isclose(curve["mean"], predicted["z_mean"][0], atol=1e-4)
    density = np.array(curve["density"])
    area = np.sum(np.diff(curve["x"]) * (density[1:] + density[:-1]) / 2)
    assert np.isclose(area, 1.0, atol=0.02)
    assert len(read_pdf_row(path, 3)[0]["peaks"]) == 1
    assert read_pdf_row(path, 2) is None and read_pdf_row(path, 4) is None
    # Only the object with two peaks is drawn as an example.
    assert [e["source_row"] for e in written["density_examples"]] == [1]


def test_index_column_replaces_the_row_number(two_answers, tmp_path):
    _, preparation, architecture, checkpoint = two_answers
    # Long IDs that differ in the last digit, text, a blank, a repeat, a comma.
    ids = ["1237648720693755918", "1237648720693755919", "007", "", "007", "NGC 1, a"]
    x = [0.5, -0.5, None, 0.5, -0.5, 0.5]
    frame = pd.DataFrame({"# objid": ids, "x": x})

    def write(name, table=frame, **options):
        return write_modern_predictions_csv(
            io.BytesIO(table.to_csv(index=False).encode()),
            tmp_path / f"{name}.csv",
            architecture,
            preparation,
            checkpoint,
            device="cpu",
            pdf_path=tmp_path / f"{name}_pdf.csv",
            **options,
        )

    assert "index_column" not in write("rows")
    result = write("ids", index_column="objid")
    assert (result["predicted_rows"], result["skipped_rows"]) == (5, 1)
    assert (result["index_blank_rows"], result["index_repeated_rows"]) == (1, 0)
    assert result["density_examples"][0]["index"] == ids[0]
    kept = [ids[i] for i in (0, 1, 3, 4, 5)]
    for name in ("", "_pdf"):
        read = {"dtype": str, "keep_default_na": False}
        by_row = pd.read_csv(tmp_path / f"rows{name}.csv", **read)
        by_id = pd.read_csv(tmp_path / f"ids{name}.csv", **read)
        assert by_id.columns[0] == "objid" and "source_row" not in by_id
        assert by_id["objid"].tolist() == kept
        # Only the first column differs.
        pd.testing.assert_frame_equal(by_row.iloc[:, 1:], by_id.iloc[:, 1:])
    path = tmp_path / "ids_pdf.csv"
    for row, value in ((1, ids[0]), (2, ids[1]), (6, ids[5])):
        assert read_pdf_row(path, value) == read_pdf_row(tmp_path / "rows_pdf.csv", row)
    assert read_pdf_row(path, "7") is None
    repeated = write("again", frame.assign(x=0.5), index_column="objid")
    assert repeated["index_repeated_rows"] == 1
    # An input column can be the index without changing the predictions.
    write("input", index_column="x")
    assert pd.read_csv(tmp_path / "input.csv")["x"].tolist() == [0.5, -0.5, 0.5, -0.5, 0.5]
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "rows.csv").iloc[:, 1:],
        pd.read_csv(tmp_path / "input.csv").iloc[:, 1:],
    )
    with pytest.raises(ValueError, match="index column 'name' is not in"):
        write("wrong", index_column="name")
    with pytest.raises(ValueError, match="same name as a column"):
        table = frame.rename(columns={"# objid": "z_mean"})
        write("clash", table, index_column="z_mean")


def test_mixture_through_the_web_app(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from test_webapp import _run

    from annz_rebuilt.webapp import create_app

    data = _two_answer_catalogue(1200)
    with TestClient(create_app(tmp_path / "one")) as client:
        _run(client, "/api/catalogue", files={"file": ("g.csv", data, "text/csv")})
        _run(client, "/api/selection", {"inputs": ["x"], "targets": ["z"]})
        _run(client, "/api/prepare", {"train_percent": 70, "validation_percent": 15})
        _run(client, "/api/network", {"hidden_layers": [16], "hidden_activations": ["tanh"]})
        # beta-NLL has no mixture version; a saved value must not break training.
        _run(
            client,
            "/api/settings",
            {"output_mode": "mixture", "n_components": 2, "beta_nll": 0.5},
        )
        assert client.post("/api/settings", json={"n_components": 1}).status_code == 422
        candidates = [{"hidden_layers": [n], "activations": [["tanh"]]} for n in (4, 16)]
        search = {"candidates": candidates, "learning_rates": [0.01], "max_epochs": 3}
        assert _run(client, "/api/optimise", search)["result"]["trained"] == 2
        assert _run(client, "/api/optimise", search)["result"]["reused"] == 2
        _run(client, "/api/settings", {"n_components": 3})
        # Another number of Gaussians is another network: nothing is reused.
        assert _run(client, "/api/optimise", search)["result"]["trained"] == 2
        _run(client, "/api/train", {"epochs": 60, "learning_rate": 0.02, "members": 2})
        _run(client, "/api/evaluate", {"split": "test"})
        state = client.get("/api/state").json()
        assert state["architecture"]["n_components"] == 3
        assert "multi_peak_percent" in state["tables"]["evaluation"]["columns"]
        assert state["state"]["density_examples"]
        job = _run(client, "/api/predict", files={"file": ("n.csv", data, "text/csv")})
        assert job["result"]["multi_peak_rows"] > 300
        state = client.get("/api/state").json()
        summary = state["state"]["prediction_summary"]
        assert state["predictions"] == [summary["file"]]
        assert state["pdf_files"] == [summary["pdf_file"]]
        assert summary["multi_peak_rows"] == job["result"]["multi_peak_rows"]
        assert "density_examples" not in job["result"]
        example = summary["examples"][0]
        query = {"file": summary["pdf_file"], "row": example["source_row"]}
        curves = client.get("/api/predictions/pdf", params=query).json()
        assert len(curves[0]["peaks"]) == len(example["peaks"]) > 1
        query["row"] = 99_999
        assert client.get("/api/predictions/pdf", params=query).status_code == 404
        download = client.get(f"/api/download/predictions/{summary['pdf_file']}")
        assert download.text.startswith("source_row,z_weight1,z_mean1,z_sigma1")
        table = pd.read_csv(io.BytesIO(data))
        table["objid"] = [f"12376487206937{i:05d}" for i in range(len(table))]
        files = {"file": ("ids.csv", table.to_csv(index=False).encode(), "text/csv")}
        job = _run(client, "/api/predict?index_column=objid", files=files)
        assert job["result"]["index_repeated_rows"] == 0
        with_ids = client.get("/api/state").json()["state"]["prediction_summary"]
        assert with_ids["index_column"] == "objid"
        wanted = with_ids["examples"][0]["index"]
        assert wanted == table["objid"][example["source_row"] - 1]
        query = {"file": with_ids["pdf_file"], "row": wanted}
        assert client.get("/api/predictions/pdf", params=query).json() == curves
        files = {"file": ("n.csv", data, "text/csv")}
        _run(client, "/api/predict?save_pdf=false", files=files)
        state = client.get("/api/state").json()
        assert state["state"]["prediction_summary"]["pdf_file"] is None
        assert (len(state["predictions"]), len(state["pdf_files"])) == (3, 2)
        project = client.get("/api/download/project?include_data=true").content
        # A new number of Gaussians no longer fits the trained model.
        _run(client, "/api/settings", {"n_components": 4})
        state = client.get("/api/state").json()
        assert not state["has_model"] and state["state"]["density_examples"] == []
        assert state["state"]["prediction_summary"] is None
    with TestClient(create_app(tmp_path / "two")) as other:
        files = {"file": ("p.zip", project, "application/zip")}
        _run(other, "/api/open/project", files=files)
        state = other.get("/api/state").json()["state"]
        assert (state["output_mode"], state["n_components"]) == ("mixture", 3)
        _run(other, "/api/evaluate", {"split": "test"})


def _write_pdf_file(path):
    """Two galaxies (row 2 was skipped), two targets, two Gaussians each."""
    header = ["source_row"] + [
        f"{t}_{part}{n}"
        for t in ("z", "size")
        for n in (1, 2)
        for part in ("weight", "mean", "sigma")
    ]
    one = [1, 0.6, 0.3, 0.05, 0.4, 2.0, 0.1, 0.5, 5, 1, 0.5, 5.5, 1]
    three = [3, 0.5, 1.0, 0.1, 0.5, 1.0, 0.1, 0.2, 7, 2, 0.8, 7, 1]
    lines = [",".join(map(str, line)) for line in (header, one, three)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return header, one


def test_pdf_viewer_curves_from_one_line(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from annz_rebuilt.webapp import create_app

    header, one = _write_pdf_file(tmp_path / "pdf_x.csv")
    # No model or catalogue is needed.
    with TestClient(create_app(tmp_path / "work")) as client:
        body = {"header": header, "line": [str(v) for v in one]}
        z, size = client.post("/api/pdf-curves", json=body).json()
        assert (z["target"], size["target"]) == ("z", "size")
        assert [round(p["centre"], 3) for p in z["peaks"]] == [0.3, 2.0]
        assert len(size["peaks"]) == 1
        # The Gaussians add up to the curve.
        parts = np.sum([g["density"] for g in z["gaussians"]], axis=0)
        assert np.allclose(parts, z["density"])
        bad_header = {**body, "header": ["source_row", "z_prediction"]}
        bad_lines = [one[:-1], [*one[:-1], 0], [*one[:-1], "x"], [*one[:-1], "nan"]]
        for wrong in [bad_header] + [
            {**body, "line": [str(v) for v in line]} for line in bad_lines
        ]:
            assert client.post("/api/pdf-curves", json=wrong).status_code == 400
        for name in ("pdf-viewer.html", "pdf-viewer.js", "pdf-stack.js", "plot_pdf.py"):
            assert client.get(f"/{name}").status_code == 200


def test_plot_script_draws_the_same_density(tmp_path, capsys):
    import runpy

    import annz_rebuilt.webapp

    path = tmp_path / "pdf_x.csv"
    _write_pdf_file(path)
    folder = Path(annz_rebuilt.webapp.__file__).parent / "static"
    script = runpy.run_path(str(folder / "plot_pdf.py"))
    curves = read_pdf_row(path, 1)
    for curve in curves:
        mixture = script["read_galaxy"](path, 1)[curve["target"]]
        assert np.allclose(script["density"](curve["x"], *mixture), curve["density"])
        x = script["plotting_range"](*mixture)
        assert x[0] < curve["peaks"][0]["centre"] < x[-1]
    with pytest.raises(ValueError, match="Row 2 is not in this file"):
        script["read_galaxy"](path, 2)
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    picture = tmp_path / "out.png"
    script["main"]([str(path), "1", "3", "--gaussians", "--save", str(picture)])
    assert picture.stat().st_size > 10_000
    with pytest.raises(SystemExit):
        script["main"]([str(path), "2"])
    assert "Row 2 is not in this file" in capsys.readouterr().err
    # The same file with an index column instead of the row number.
    text = path.read_text(encoding="utf-8")
    text = text.replace("source_row", "objid").replace("\n1,", "\n1237648720693755918,")
    path.write_text(text, encoding="utf-8")
    assert script["read_galaxy"](path, "1237648720693755918").keys() == {"z", "size"}
    with pytest.raises(ValueError, match="objid 1 is not in this file"):
        script["read_galaxy"](path, 1)
