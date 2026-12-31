"""Training-only scaling and deterministic train/validation/test splitting.

Two extras (5.9.0):

* Row filters: keep only rows whose value of a column lies in a range. The
  catalogue file is never changed; the filters are re-applied whenever the
  rows are read, so widening or removing a range brings rows back.
* Stratified split ("sorted dealing"): the usable rows are sorted by one
  chosen column, cut into small blocks sized by the split proportions (70/15/15
  gives blocks of 20 holding 14/3/3 rows), and each block's rows are dealt to
  training, validation and test in a seeded random order. Every split then
  covers the whole range of that column.

Without a stratify column the usable rows are shuffled with the seed and cut
at the exact shares (split method "exact"). Splits saved by older versions use
the method "random", an independent draw per row, and are still read that way.
"""

from __future__ import annotations

import math
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class DataPreparation:
    """Split assignments and scaling values ready for later neural-network training."""

    input_columns: tuple[str, ...]
    target_columns: tuple[str, ...]
    train_fraction: float
    validation_fraction: float
    test_fraction: float
    random_seed: int
    rows_per_batch: int
    batch_size: int
    total_rows: int
    usable_rows: int
    dropped_rows: int
    rows_by_split: dict[str, int]
    input_mean: tuple[float, ...]
    input_scale: tuple[float, ...]
    target_mean: tuple[float, ...]
    target_scale: tuple[float, ...]
    # 5.9.0 (optional, so preparations saved by older versions still load).
    # Each filter: {"column": name, "min": number or None, "max": ...}.
    row_filters: tuple[dict, ...] = ()
    # "exact" (seeded shuffle cut at the exact shares), "stratified" (sorted
    # dealing) or "random" (independent draw per row; only in splits saved by
    # older versions, whose files do not name a method).
    split_method: str = "random"
    stratify_column: str | None = None
    # Rows left after the row filters (None = no filters were used).
    kept_rows: int | None = None
    # Per variable: mean in each split and the training spread, for the
    # split check table (see split_check_rows).
    split_check: tuple[dict, ...] = field(default=())

    def to_config_dict(self) -> dict[str, object]:
        """Convert the settings and fitted scaling values to JSON-compatible data.

        The 5.9.0 settings are left out while they have their default value,
        so a plain random split without filters is saved exactly as before.
        """
        config = asdict(self)
        if not config["row_filters"]:
            del config["row_filters"]
            del config["kept_rows"]
        else:
            config["row_filters"] = [dict(f) for f in config["row_filters"]]
        if config["split_method"] == "random":
            del config["split_method"]
            del config["stratify_column"]
        config["split_check"] = [dict(row) for row in config["split_check"]]
        return config

    @classmethod
    def from_config_dict(cls, config: dict[str, object]) -> "DataPreparation":
        """Rebuild preparation settings saved in a project ZIP."""
        values = dict(config)
        values["input_columns"] = tuple(values["input_columns"])
        values["target_columns"] = tuple(values["target_columns"])
        for key in ("input_mean", "input_scale", "target_mean", "target_scale"):
            values[key] = tuple(float(value) for value in values[key])
        values["rows_by_split"] = {
            str(name): int(count) for name, count in values["rows_by_split"].items()
        }
        for key in (
            "random_seed",
            "rows_per_batch",
            "batch_size",
            "total_rows",
            "usable_rows",
            "dropped_rows",
        ):
            values[key] = int(values[key])
        for key in ("train_fraction", "validation_fraction", "test_fraction"):
            values[key] = float(values[key])
        values["row_filters"] = normalise_row_filters(values.get("row_filters") or ())
        values["split_check"] = tuple(dict(r) for r in values.get("split_check") or ())
        values["split_method"] = str(values.get("split_method") or "random")
        if values.get("kept_rows") is not None:
            values["kept_rows"] = int(values["kept_rows"])
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in values.items() if k in known})


# ---------------------------------------------------------------------------
# Row filters
# ---------------------------------------------------------------------------


def _bound(value: Any) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    number = float(value)
    if math.isnan(number):
        return None
    return number


def normalise_row_filters(filters: Sequence[Mapping[str, Any]]) -> tuple[dict, ...]:
    """Check and tidy row filters: {"column", "min", "max"}; empty bounds are None.

    A filter without any bound does nothing and is dropped.
    """
    tidy = []
    for item in filters or ():
        column = str(item.get("column") or "").strip()
        if not column:
            continue
        low, high = _bound(item.get("min")), _bound(item.get("max"))
        if low is None and high is None:
            continue
        if low is not None and high is not None and low > high:
            raise ValueError(
                f"Filter on {column}: the minimum ({low:g}) is larger than the "
                f"maximum ({high:g})."
            )
        tidy.append({"column": column, "min": low, "max": high})
    return tuple(tidy)


def filter_values_mask(values: np.ndarray, row_filter: Mapping[str, Any]) -> np.ndarray:
    """True where a value lies inside one filter's range (bounds included).

    Missing, non-numeric and infinite values are never inside a range.
    """
    keep = np.isfinite(values)
    if row_filter.get("min") is not None:
        keep &= values >= row_filter["min"]
    if row_filter.get("max") is not None:
        keep &= values <= row_filter["max"]
    return keep


def row_filter_mask(chunk: pd.DataFrame, filters: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """True for the rows of a chunk that every filter keeps."""
    keep = np.ones(len(chunk), dtype=bool)
    for row_filter in filters:
        name = row_filter["column"]
        if name not in chunk.columns:
            raise ValueError(f"The filter column {name} is not in the catalogue.")
        values = pd.to_numeric(chunk[name], errors="coerce").to_numpy(
            dtype="float64", na_value=np.nan
        )
        keep &= filter_values_mask(values, row_filter)
    return keep


# ---------------------------------------------------------------------------
# Stratified split: sorted dealing
# ---------------------------------------------------------------------------


def dealing_pattern(fractions: Sequence[float], *, tolerance: float = 0.05) -> np.ndarray:
    """The split labels (0 train, 1 validation, 2 test) of one dealing block.

    The block is the smallest number of rows n (up to 100) for which every
    share times n is a whole number to within ``tolerance`` rows: 70/15/15
    gives 20 rows (14/3/3), 33/33/34 gives 3 rows (1/1/1), 80/10/10 gives 10.
    """
    shares = np.asarray(fractions, dtype="float64")
    best = None
    for n in range(1, 101):
        exact = shares * n
        counts = np.rint(exact).astype(int)
        if counts.sum() == n and np.all(np.abs(exact - counts) <= tolerance) and (
            np.all(counts[shares > 0] > 0)
        ):
            best = counts
            break
    if best is None:
        # Largest remainder on a block of 100 rows.
        exact = shares * 100
        best = np.floor(exact).astype(int)
        for index in np.argsort(-(exact - best))[: 100 - best.sum()]:
            best[index] += 1
    return np.repeat(np.arange(3, dtype=np.int8), best)


def stratified_labels(
    values: np.ndarray, fractions: Sequence[float], seed: int
) -> np.ndarray:
    """Split labels for rows with these stratify values (sorted dealing).

    Rows are sorted by value (ties keep file order), cut into blocks of the
    dealing pattern, and each block's labels are shuffled with the seed. The
    last, shorter block gets the first labels of its shuffled pattern.
    """
    count = len(values)
    labels = np.empty(count, dtype=np.int8)
    if count == 0:
        return labels
    pattern = dealing_pattern(fractions)
    size = len(pattern)
    blocks = -(-count // size)
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random((blocks, size)), axis=1)
    dealt = pattern[order].ravel()[:count]
    labels[np.argsort(values, kind="stable")] = dealt
    return labels


def split_counts(count: int, fractions: Sequence[float]) -> np.ndarray:
    """Rows per split: each share of count, rounded so they add up to count.

    Rows left over after rounding down go to the splits with the largest
    remainders, so every split is within one row of its exact share.
    """
    exact = np.asarray(fractions, dtype="float64") * count
    counts = np.floor(exact + 1e-9).astype(np.int64)
    # Rounding makes equal shares tie, so the earlier split gets the extra row.
    remainders = np.round(exact - counts, 6)
    for index in np.argsort(-remainders, kind="stable")[: count - counts.sum()]:
        counts[index] += 1
    return counts


def exact_labels(count: int, fractions: Sequence[float], seed: int) -> np.ndarray:
    """Split labels in random order, with exactly split_counts rows per split."""
    labels = np.repeat(np.arange(3, dtype=np.int8), split_counts(count, fractions))
    return np.random.default_rng(seed).permutation(labels)


def _read_chunks(
    source: str | Path | BinaryIO,
    *,
    separator: str | None,
    rows_per_batch: int,
) -> Iterator[pd.DataFrame]:
    """Read a reusable file source in chunks and normalize its column names."""
    if hasattr(source, "seek"):
        source.seek(0)
    # chunksize makes pandas yield smaller DataFrames instead of loading the whole catalogue.
    reader = pd.read_csv(source, sep=separator, chunksize=rows_per_batch)
    try:
        for chunk in reader:
            chunk.columns = [str(name).lstrip("#").strip() for name in chunk.columns]
            if len(set(chunk.columns)) != len(chunk.columns):
                raise ValueError(
                    "Column names must be unique after removing a leading #."
                )
            yield chunk
    finally:
        reader.close()


def _masks_from_labels(labels: np.ndarray) -> dict[str, np.ndarray]:
    return {split: labels == index for index, split in enumerate(SPLITS)}


def _split_masks(
    row_count: int,
    *,
    rng: np.random.Generator,
    train_fraction: float,
    validation_fraction: float,
) -> dict[str, np.ndarray]:
    """Assign each row to one split with an independent draw (older versions).

    Kept unchanged so that saved projects get back the split they were made with.
    """
    draws = rng.random(row_count)
    validation_end = train_fraction + validation_fraction
    return {
        "train": draws < train_fraction,
        "validation": (draws >= train_fraction) & (draws < validation_end),
        "test": draws >= validation_end,
    }


def _numeric_matrix(
    chunk: pd.DataFrame,
    columns: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Convert selected columns to numbers and identify rows where all are finite."""
    missing = [name for name in columns if name not in chunk.columns]
    if missing:
        raise ValueError("Missing selected variables: " + ", ".join(missing))
    numeric = chunk.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
    matrix = numeric.to_numpy(dtype="float64", na_value=np.nan)
    return matrix, np.isfinite(matrix).all(axis=1)


def _update_moments(
    values: np.ndarray,
    *,
    count: int,
    total: np.ndarray,
    sum_squares: np.ndarray,
) -> int:
    """Accumulate sums and squared sums for a batch of rows."""
    if len(values) == 0:
        return count
    total += values.sum(axis=0, dtype="float64")
    sum_squares += np.square(values).sum(axis=0, dtype="float64")
    return count + len(values)


def _mean_and_scale(
    count: int,
    total: np.ndarray,
    sum_squares: np.ndarray,
    *,
    label: str,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Calculate means and standard deviations; replace zero scales with 1."""
    if count == 0:
        raise ValueError(f"No usable training rows remain for {label}.")
    mean = total / count
    # Match ANNz+'s sample-standard-deviation convention (N-1 denominator).
    # Scaling is still fitted on the training split only to avoid validation leakage.
    if count > 1:
        variance = np.maximum(
            (sum_squares - count * np.square(mean)) / (count - 1), 0.0
        )
    else:
        variance = np.zeros_like(mean)
    scale = np.sqrt(variance)
    # Constant columns (or a single training row) must not cause division by zero.
    scale[scale == 0.0] = 1.0
    return tuple(mean.tolist()), tuple(scale.tolist())


def _split_assignment(
    source: str | Path | BinaryIO,
    *,
    inputs: Sequence[str],
    targets: Sequence[str],
    row_filters: Sequence[Mapping[str, Any]],
    stratify_column: str | None,
    fractions: Sequence[float],
    seed: int,
    separator: str | None,
    rows_per_batch: int,
) -> np.ndarray:
    """Split label of every row of the file: -1 unused, 0/1/2 train/val/test."""
    validity = []
    values = []
    for chunk in _read_chunks(source, separator=separator, rows_per_batch=rows_per_batch):
        _, valid_inputs = _numeric_matrix(chunk, inputs)
        _, valid_targets = _numeric_matrix(chunk, targets)
        valid = valid_inputs & valid_targets & row_filter_mask(chunk, row_filters)
        if stratify_column is not None:
            strat, valid_strat = _numeric_matrix(chunk, (stratify_column,))
            valid &= valid_strat
            values.append(strat[:, 0])
        validity.append(valid)
    if not validity:
        return np.empty(0, dtype=np.int8)
    valid = np.concatenate(validity)
    labels = np.full(len(valid), -1, dtype=np.int8)
    if stratify_column is None:
        labels[valid] = exact_labels(int(valid.sum()), fractions, seed)
    else:
        column = np.concatenate(values)
        labels[valid] = stratified_labels(column[valid], fractions, seed)
    return labels


# Split labels are reused between epochs: key -> labels. A key holds the
# file's path, size and modification time, so a changed file is re-read.
_ASSIGNMENT_CACHE: dict[tuple, np.ndarray] = {}
_ASSIGNMENT_LOCK = threading.Lock()


def _cached_assignment(source, preparation: "DataPreparation", separator) -> np.ndarray:
    def compute() -> np.ndarray:
        return _split_assignment(
            source,
            inputs=preparation.input_columns,
            targets=preparation.target_columns,
            row_filters=preparation.row_filters,
            stratify_column=preparation.stratify_column,
            fractions=(
                preparation.train_fraction,
                preparation.validation_fraction,
                preparation.test_fraction,
            ),
            seed=preparation.random_seed,
            separator=separator,
            rows_per_batch=preparation.rows_per_batch,
        )

    if not isinstance(source, (str, Path)):
        return compute()
    path = Path(source)
    stat = path.stat()
    key = (
        str(path.resolve()),
        stat.st_size,
        stat.st_mtime_ns,
        separator,
        preparation.input_columns,
        preparation.target_columns,
        repr(preparation.row_filters),
        preparation.stratify_column,
        preparation.train_fraction,
        preparation.validation_fraction,
        preparation.random_seed,
    )
    with _ASSIGNMENT_LOCK:
        labels = _ASSIGNMENT_CACHE.get(key)
        if labels is None:
            labels = compute()
            _ASSIGNMENT_CACHE.clear()  # keep only the latest catalogue
            _ASSIGNMENT_CACHE[key] = labels
        return labels


def split_check_rows(
    names: Sequence[str],
    roles: Sequence[str],
    means: np.ndarray,
    counts: Sequence[int],
    training_scale: Sequence[float],
) -> tuple[dict, ...]:
    """One row per variable: its mean in each split, the training spread and
    the largest gap between split means in training standard deviations."""
    rows = []
    for index, (name, role) in enumerate(zip(names, roles)):
        per_split = {}
        present = []
        for split_index, split in enumerate(SPLITS):
            if counts[split_index]:
                value = float(means[split_index, index])
                per_split[split] = value
                present.append(value)
            else:
                per_split[split] = None
        scale = float(training_scale[index])
        gap = (
            (max(present) - min(present)) / scale
            if len(present) >= 2 and scale > 0
            else None
        )
        rows.append(
            {
                "variable": name,
                "role": role,
                "mean_train": per_split["train"],
                "mean_validation": per_split["validation"],
                "mean_test": per_split["test"],
                "training_scale": scale,
                "max_gap_sigma": gap,
            }
        )
    return tuple(rows)


class PredictionIndex:
    """The first column of a prediction file, which says which object a line is.

    Without a column it is "source_row", the object's row in the catalogue
    (1 = first data row). With a column it is that column's own text, read
    without turning it into a number, so long object IDs keep every digit.
    Blank and repeated values are allowed and counted for summary().
    """

    def __init__(self, source, separator: str = ",", column: str | None = None):
        self.column = str(column or "").strip() or None
        self.name = self.column or "source_row"
        self.read_options: dict[str, Any] = {}
        self._offset = 0
        self._blank = 0
        self._hashes: list[np.ndarray] = []
        if self.column:
            if hasattr(source, "seek"):
                source.seek(0)
            header = pd.read_csv(source, sep=separator, nrows=0).columns
            if hasattr(source, "seek"):
                source.seek(0)
            found = [c for c in header if str(c).lstrip("#").strip() == self.column]
            if not found:
                raise ValueError(
                    f"The index column {self.column!r} is not in the prediction catalogue."
                )
            self.read_options["dtype"] = {name: str for name in found}

    def values(self, chunk: pd.DataFrame, valid: np.ndarray) -> tuple:
        """(row numbers, index values) of the valid rows of the next chunk."""
        rows = np.arange(self._offset + 1, self._offset + len(chunk) + 1)[valid]
        self._offset += len(chunk)
        if not self.column:
            return rows, rows
        # Blank for a missing value. A line break inside a value becomes a space,
        # so every object stays one line of the file.
        values = np.array(
            [
                " ".join(str(value).splitlines()).strip() if known else ""
                for value, known in zip(chunk[self.column], chunk[self.column].notna())
            ],
            dtype=object,
        )[valid]
        filled = values[values != ""]
        self._blank += len(values) - len(filled)
        self._hashes.append(pd.util.hash_array(filled, categorize=False))
        return rows, values

    def add_to(self, frame: pd.DataFrame, values: np.ndarray) -> None:
        """Put the index in front of the other columns of an output table."""
        if self.name in frame.columns:
            raise ValueError(
                f"The index column {self.name!r} has the same name as a column of "
                "the prediction file. Choose another index column."
            )
        frame.insert(0, self.name, values)

    def summary(self) -> dict[str, Any]:
        """The column, and how many written rows have no value or a repeated one."""
        if not self.column:
            return {}
        hashes = np.concatenate(self._hashes) if self._hashes else np.array([])
        return {
            "index_column": self.column,
            "index_blank_rows": self._blank,
            "index_repeated_rows": len(hashes) - len(np.unique(hashes)),
        }


def fit_data_preparation(
    source: str | Path | BinaryIO,
    input_columns: Sequence[str],
    target_columns: Sequence[str],
    *,
    separator: str | None = ",",
    rows_per_batch: int = 50_000,
    batch_size: int = 512,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    random_seed: int = 42,
    row_filters: Sequence[Mapping[str, Any]] = (),
    stratify_column: str | None = None,
) -> DataPreparation:
    """Fit scaling on training rows and record reproducible data splits.

    A row is dropped if a selected input or target is missing, non-numeric, or
    infinite, or if a row filter removes it. Validation and test rows are
    never used to calculate scaling. The usable rows are shuffled with the seed
    and cut at the exact shares. With ``stratify_column`` they are instead
    dealt to the splits in order of that column (see the module docstring);
    rows where it is missing or not a finite number are then dropped too.
    """
    inputs = tuple(input_columns)
    targets = tuple(target_columns)
    if not inputs or not targets:
        raise ValueError("Choose at least one input variable and one target variable.")
    if set(inputs) & set(targets):
        raise ValueError("Input and target variables must be distinct.")
    if rows_per_batch < 1 or batch_size < 1:
        raise ValueError("Batch sizes must be at least 1.")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("The training share must be between 0 and 1.")
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("The validation share must be between 0 and 1.")
    test_fraction = 1.0 - train_fraction - validation_fraction
    if test_fraction < -1e-9:
        raise ValueError("Training and validation shares cannot add to more than 1.")
    test_fraction = max(test_fraction, 0.0)
    if not math.isclose(train_fraction + validation_fraction + test_fraction, 1.0):
        raise ValueError("Train, validation, and test shares must add to 1.")
    filters = normalise_row_filters(row_filters)
    stratify = (stratify_column or "").strip() or None

    labels = _split_assignment(
        source,
        inputs=inputs,
        targets=targets,
        row_filters=filters,
        stratify_column=stratify,
        fractions=(train_fraction, validation_fraction, test_fraction),
        seed=random_seed,
        separator=separator,
        rows_per_batch=rows_per_batch,
    )

    # Split-check variables: inputs, targets, then the stratify column.
    check_names = list(inputs) + list(targets)
    check_roles = ["input"] * len(inputs) + ["target"] * len(targets)
    if stratify is not None:
        if stratify in check_names:
            check_roles[check_names.index(stratify)] += ", stratify"
        else:
            check_names.append(stratify)
            check_roles.append("stratify")
    split_sums = np.zeros((len(SPLITS), len(check_names)), dtype="float64")
    strat_squares = 0.0

    total_rows = 0
    kept_rows = 0
    usable_rows = 0
    rows_by_split = {split: 0 for split in SPLITS}
    input_count = 0
    target_count = 0
    input_total = np.zeros(len(inputs), dtype="float64")
    target_total = np.zeros(len(targets), dtype="float64")
    input_squares = np.zeros(len(inputs), dtype="float64")
    target_squares = np.zeros(len(targets), dtype="float64")

    for chunk in _read_chunks(
        source,
        separator=separator,
        rows_per_batch=rows_per_batch,
    ):
        start = total_rows
        total_rows += len(chunk)
        masks = _masks_from_labels(labels[start:total_rows])
        input_values, valid_inputs = _numeric_matrix(chunk, inputs)
        target_values, valid_targets = _numeric_matrix(chunk, targets)
        kept = row_filter_mask(chunk, filters)
        kept_rows += int(kept.sum())
        valid_rows = valid_inputs & valid_targets & kept
        valid_rows &= labels[start:total_rows] >= 0
        usable_rows += int(valid_rows.sum())
        check_values = np.concatenate([input_values, target_values], axis=1)
        if len(check_names) > check_values.shape[1]:
            extra, _ = _numeric_matrix(chunk, (stratify,))
            check_values = np.concatenate([check_values, extra], axis=1)
        for index, split in enumerate(SPLITS):
            chosen = masks[split] & valid_rows
            rows_by_split[split] += int(chosen.sum())
            if chosen.any():
                split_sums[index] += check_values[chosen].sum(axis=0)
        train_rows = masks["train"] & valid_rows
        if len(check_names) > len(inputs) + len(targets) and train_rows.any():
            strat_squares += float(np.square(check_values[train_rows, -1]).sum())
        input_count = _update_moments(
            input_values[train_rows],
            count=input_count,
            total=input_total,
            sum_squares=input_squares,
        )
        target_count = _update_moments(
            target_values[train_rows],
            count=target_count,
            total=target_total,
            sum_squares=target_squares,
        )

    if total_rows == 0:
        raise ValueError("The catalogue has no data rows.")
    if filters and kept_rows == 0:
        raise ValueError("The row filters remove every row. Widen or remove a filter.")
    input_mean, input_scale = _mean_and_scale(
        input_count, input_total, input_squares, label="inputs"
    )
    target_mean, target_scale = _mean_and_scale(
        target_count, target_total, target_squares, label="targets"
    )
    counts = [rows_by_split[split] for split in SPLITS]
    means = split_sums / np.maximum(np.asarray(counts, dtype="float64"), 1.0)[:, None]
    scales = list(input_scale) + list(target_scale)
    if len(check_names) > len(scales):
        _, extra_scale = _mean_and_scale(
            counts[0],
            split_sums[0, -1:].copy(),
            np.asarray([strat_squares]),
            label="the stratify column",
        )
        scales.append(extra_scale[0])
    return DataPreparation(
        input_columns=inputs,
        target_columns=targets,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        random_seed=random_seed,
        rows_per_batch=rows_per_batch,
        batch_size=batch_size,
        total_rows=total_rows,
        usable_rows=usable_rows,
        dropped_rows=total_rows - usable_rows,
        rows_by_split=rows_by_split,
        input_mean=input_mean,
        input_scale=input_scale,
        target_mean=target_mean,
        target_scale=target_scale,
        row_filters=filters,
        split_method="exact" if stratify is None else "stratified",
        stratify_column=stratify,
        kept_rows=kept_rows if filters else None,
        split_check=split_check_rows(check_names, check_roles, means, counts, scales),
    )


def iter_prepared_chunks(
    source: str | Path | BinaryIO,
    preparation: DataPreparation,
    *,
    splits: Sequence[str] = ("train",),
    separator: str | None = ",",
    error_columns: Mapping[str, str] | None = None,
) -> Iterator[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]]]:
    """Read the catalogue once, giving {split: (inputs, targets, errors)} per chunk.

    Values are normalized and rows are in file order. The errors are None
    without error_columns; iter_prepared_batches explains their values.
    """
    if any(split not in SPLITS for split in splits):
        raise ValueError("Split must be train, validation, or test.")
    split_rng = np.random.default_rng(preparation.random_seed)
    input_mean = np.asarray(preparation.input_mean)
    input_scale = np.asarray(preparation.input_scale)
    target_mean = np.asarray(preparation.target_mean)
    target_scale = np.asarray(preparation.target_scale)
    error_columns = dict(error_columns or {})
    unknown = set(error_columns).difference(preparation.input_columns)
    if unknown:
        raise ValueError(
            "Error mappings refer to non-input columns: " + ", ".join(sorted(unknown))
        )

    labels = (
        _cached_assignment(source, preparation, separator)
        if preparation.split_method != "random"
        else None
    )
    row = 0
    for chunk in _read_chunks(
        source,
        separator=separator,
        rows_per_batch=preparation.rows_per_batch,
    ):
        start, row = row, row + len(chunk)
        if labels is None:
            masks = _split_masks(
                len(chunk),
                rng=split_rng,
                train_fraction=preparation.train_fraction,
                validation_fraction=preparation.validation_fraction,
            )
        else:
            masks = _masks_from_labels(labels[start:row])
        input_values, valid_inputs = _numeric_matrix(chunk, preparation.input_columns)
        target_values, valid_targets = _numeric_matrix(
            chunk, preparation.target_columns
        )
        usable_rows = valid_inputs & valid_targets
        if preparation.row_filters:
            usable_rows &= row_filter_mask(chunk, preparation.row_filters)
        all_errors = None
        if error_columns:
            missing = [n for n in error_columns.values() if n not in chunk.columns]
            if missing:
                raise ValueError("Missing error columns: " + ", ".join(missing))
            all_errors = np.zeros((len(chunk), len(preparation.input_columns)))
            for index, name in enumerate(preparation.input_columns):
                error_name = error_columns.get(name)
                if error_name:
                    column = pd.to_numeric(chunk[error_name], errors="coerce").to_numpy(
                        dtype=np.float64
                    )
                    usable = np.isfinite(column) & (column >= 0)
                    all_errors[:, index] = np.where(usable, column, 0.0)
            all_errors /= input_scale
        parts = {}
        for split in splits:
            chosen = masks[split] & usable_rows
            parts[split] = (
                (input_values[chosen] - input_mean) / input_scale,
                (target_values[chosen] - target_mean) / target_scale,
                None if all_errors is None else all_errors[chosen],
            )
        yield parts


def iter_prepared_batches(
    source: str | Path | BinaryIO,
    preparation: DataPreparation,
    *,
    split: str = "train",
    batch_size: int | None = None,
    separator: str | None = ",",
    shuffle_seed: int | None = None,
    error_columns: Mapping[str, str] | None = None,
) -> Iterator[tuple[np.ndarray, ...]]:
    """Yield normalized input and target arrays for one split in bounded batches.

    Rows are shuffled within each source chunk. Supplying a different
    shuffle_seed each epoch changes mini-batch order while remaining
    reproducible for a fixed seed and catalogue.

    When error_columns maps input names to 1-sigma error columns, a third array
    of input errors (divided by the input scale, i.e. in normalized units) is
    yielded in the same row order. Inputs without a mapping, and missing,
    non-finite or negative error values, get an error of zero. Rows are never
    dropped because of their error values, so split assignments are unchanged.
    """
    if batch_size is None:
        batch_size = preparation.batch_size
    if split not in SPLITS:
        raise ValueError("Split must be train, validation, or test.")
    if batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    effective_shuffle_seed = (
        preparation.random_seed + 1 if shuffle_seed is None else shuffle_seed
    )
    shuffle_rng = np.random.default_rng(effective_shuffle_seed)
    for parts in iter_prepared_chunks(
        source,
        preparation,
        splits=(split,),
        separator=separator,
        error_columns=error_columns,
    ):
        inputs, targets, errors = parts[split]
        if len(inputs):
            order = shuffle_rng.permutation(len(inputs))
            inputs = inputs[order]
            targets = targets[order]
            if errors is not None:
                errors = errors[order]
            for start in range(0, len(inputs), batch_size):
                stop = start + batch_size
                if errors is None:
                    yield inputs[start:stop], targets[start:stop]
                else:
                    yield inputs[start:stop], targets[start:stop], errors[start:stop]
