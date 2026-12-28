"""Read small CSV files for the page without pandas.

GET /api/state sends the page a 10-row preview of the catalogue and the
result tables (training history, evaluation, ...). Reading them with the
standard csv module gives the same {"columns", "rows"} answer as
``table_json(pd.read_csv(...))`` without needing pandas, so the page can
show up before pandas has loaded (see lazy_import.py).

Each column is typed like pandas would: all numbers -> numbers (empty cells
become None), all True/False -> booleans, otherwise text.
"""

from __future__ import annotations

import csv
import math
from itertools import islice
from pathlib import Path

_MISSING = {"", "nan", "NaN", "NA", "N/A", "n/a", "null", "NULL", "None", "#N/A", "-nan"}


def _column(values: list[str]) -> list:
    present = [v for v in values if v.strip() not in _MISSING]
    if present and all(v.strip() in ("True", "False") for v in present):
        return [None if v.strip() in _MISSING else v.strip() == "True" for v in values]
    try:
        numbers = [None if v.strip() in _MISSING else float(v) for v in values]
    except ValueError:
        return [None if v in _MISSING else v for v in values]
    whole = all(n is None or (math.isfinite(n) and n.is_integer()) for n in numbers)
    has_missing = any(n is None for n in numbers)
    if whole and not has_missing and all("." not in v and "e" not in v.lower() for v in present):
        return [int(n) for n in numbers]
    return [None if n is None or not math.isfinite(n) else n for n in numbers]


def _unique(names: list[str]) -> list[str]:
    """Rename repeated headers "a", "a" to "a", "a.1" like pandas does."""
    seen: dict[str, int] = {}
    result = []
    for name in names:
        if name in seen:
            seen[name] += 1
            name = f"{name}.{seen[name]}"
        else:
            seen[name] = 0
        result.append(name)
    return result


def read_table(
    path: Path, *, sep: str = ",", nrows: int | None = None, index_first: bool = False
) -> dict | None:
    """The file as {"columns": [...], "rows": [[...], ...]}, or None if unreadable.

    ``index_first`` is for files whose first column is a row index (the
    correlations table): its blank header stays blank, as with
    ``table_json(..., keep_index=True)``. Other blank headers become
    "Unnamed: N" as in pandas.
    """
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.reader(handle, delimiter=sep)
            header = next(reader, None)
            if header is None:
                return None
            lines = [row for row in islice(reader, nrows) if row]
    except (OSError, UnicodeDecodeError, csv.Error):
        return None
    width = len(header)
    lines = [(row + [""] * width)[:width] for row in lines]
    columns = [_column([row[i] for row in lines]) for i in range(width)]
    rows = [list(values) for values in zip(*columns)] if lines else []
    header = [
        name if name or (index_first and i == 0) else f"Unnamed: {i}"
        for i, name in enumerate(header)
    ]
    return {"columns": _unique(header), "rows": rows}
