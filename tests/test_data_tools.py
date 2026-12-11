"""Row filters, stratified split (sorted dealing), split check and the data
report's bad/good counts (5.9.0)."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from annz_rebuilt.data_analysis import analyze_catalogue_csv
from annz_rebuilt.data_preparation import (
    DataPreparation,
    dealing_pattern,
    fit_data_preparation,
    iter_prepared_batches,
    normalise_row_filters,
    stratified_labels,
)


def _catalogue(rows=2003, seed=3) -> bytes:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "g": rng.normal(size=rows),
            "r": rng.normal(size=rows),
            "z": rng.exponential(size=rows),
        }
    )
    frame["y"] = 0.5 * frame["g"] + frame["z"] + rng.normal(0, 0.1, rows)
    frame.loc[5, "g"] = np.nan
    return frame.to_csv(index=False).encode()


@pytest.mark.parametrize(
    "shares, size, counts",
    [
        ((0.70, 0.15, 0.15), 20, [14, 3, 3]),
        ((0.33, 0.33, 0.34), 3, [1, 1, 1]),
        ((0.80, 0.10, 0.10), 10, [8, 1, 1]),
        ((0.75, 0.25, 0.0), 4, [3, 1, 0]),
    ],
)
def test_dealing_block_follows_the_proportions(shares, size, counts):
    pattern = dealing_pattern(shares)
    assert len(pattern) == size
    assert np.bincount(pattern, minlength=3).tolist() == counts


def test_sorted_dealing_puts_each_block_in_every_split():
    values = np.random.default_rng(0).normal(size=200)
    labels = stratified_labels(values, (0.7, 0.15, 0.15), seed=1)
    in_order = labels[np.argsort(values, kind="stable")]
    for block in in_order.reshape(10, 20):
        assert np.bincount(block, minlength=3).tolist() == [14, 3, 3]
    # The seed fixes the order inside each block.
    assert np.array_equal(labels, stratified_labels(values, (0.7, 0.15, 0.15), seed=1))
    assert not np.array_equal(labels, stratified_labels(values, (0.7, 0.15, 0.15), seed=2))


def test_stratified_split_matches_the_batches_and_balances_the_column():
    data = _catalogue()
    preparation = fit_data_preparation(
        io.BytesIO(data), ["g", "r"], ["y"], rows_per_batch=500, stratify_column="z"
    )
    assert preparation.split_method == "stratified"
    assert sum(preparation.rows_by_split.values()) == preparation.usable_rows == 2002
    for split, expected in preparation.rows_by_split.items():
        seen = sum(
            len(batch[0])
            for batch in iter_prepared_batches(
                io.BytesIO(data), preparation, split=split, batch_size=64
            )
        )
        assert seen == expected
    check = {row["variable"]: row for row in preparation.split_check}
    assert check["z"]["role"] == "stratify"
    assert check["z"]["max_gap_sigma"] < 0.05
    assert set(check) == {"g", "r", "y", "z"}


def test_row_filters_keep_only_rows_in_range_and_are_saved():
    data = _catalogue()
    filters = [{"column": "z", "min": 0.1, "max": 2.0}, {"column": "r", "max": ""}]
    preparation = fit_data_preparation(
        io.BytesIO(data), ["g", "r"], ["y"], rows_per_batch=500, row_filters=filters
    )
    frame = pd.read_csv(io.BytesIO(data))
    inside = frame["z"].between(0.1, 2.0)
    assert preparation.kept_rows == int(inside.sum())
    assert preparation.usable_rows == int((inside & frame["g"].notna()).sum())
    # The empty filter does nothing and is dropped.
    assert preparation.row_filters == ({"column": "z", "min": 0.1, "max": 2.0},)
    rows = sum(
        len(batch[0])
        for split in ("train", "validation", "test")
        for batch in iter_prepared_batches(io.BytesIO(data), preparation, split=split)
    )
    assert rows == preparation.usable_rows
    restored = DataPreparation.from_config_dict(preparation.to_config_dict())
    assert restored == preparation


def test_plain_random_split_is_saved_as_before():
    preparation = fit_data_preparation(io.BytesIO(_catalogue()), ["g"], ["y"])
    config = preparation.to_config_dict()
    assert "row_filters" not in config and "split_method" not in config
    assert DataPreparation.from_config_dict(config) == preparation


def test_bad_filters_are_refused():
    with pytest.raises(ValueError, match="larger than the maximum"):
        normalise_row_filters([{"column": "z", "min": 2, "max": 1}])
    with pytest.raises(ValueError, match="remove every row"):
        fit_data_preparation(
            io.BytesIO(_catalogue()),
            ["g"],
            ["y"],
            row_filters=[{"column": "z", "min": 1e9}],
        )


def test_report_counts_missing_bad_and_good_values():
    frame = pd.DataFrame(
        {"m": [1.0, -9999.0, np.nan, np.inf, 2.0], "t": ["a", 1, 2, 3, None]}
    )
    data = frame.to_csv(index=False).encode()
    summary, _, rows = analyze_catalogue_csv(io.BytesIO(data))
    by_name = summary.set_index("variable")
    assert rows == 5
    m = by_name.loc["m"]
    # NaN is missing (never also infinite); -9999 is an ordinary number.
    assert (m["missing"], m["non_finite"], m["bad"], m["good"]) == (1, 1, 2, 3)
    assert m["percent_good"] == pytest.approx(60.0)
    assert m["minimum"] == -9999.0 and m["maximum"] == 2.0
    t = by_name.loc["t"]
    assert (t["missing"], t["non_numeric"], t["bad"], t["good"]) == (1, 1, 2, 3)
    assert "sentinel" not in summary.columns


def test_report_covers_only_the_rows_the_filters_keep():
    data = _catalogue()
    frame = pd.read_csv(io.BytesIO(data))
    summary, _, rows = analyze_catalogue_csv(
        io.BytesIO(data), row_filters=[{"column": "z", "max": 1.0}]
    )
    assert rows == int((frame["z"] <= 1.0).sum())
    assert summary.set_index("variable").loc["z", "maximum"] <= 1.0
