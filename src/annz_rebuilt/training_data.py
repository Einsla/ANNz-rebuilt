"""Keep the training and validation rows ready between epochs.

Reading a CSV file is far slower than training a small network on it. So the
catalogue is read once, the chosen columns are filtered and scaled, and the
rows stay in memory for every epoch and for every network that shares them:

* in GPU memory when training on a GPU and they fit there ("gpu");
* otherwise in the computer's memory ("ram");
* otherwise the file is read again in every epoch, as before 5.14 ("file").

All three give the same mini-batches in the same order: rows are shuffled
within each chunk of the file with the epoch's seed, and input noise comes from
the same random stream. So where the rows are kept changes the speed, not what
the network learns.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import BinaryIO, Iterator, Mapping

import numpy as np

from .data_preparation import (
    DataPreparation,
    iter_prepared_batches,
    iter_prepared_chunks,
)

# Use at most this share of the memory that is free when training starts.
MEMORY_SHARE = 0.5
# Where the free memory cannot be found out.
UNKNOWN_FREE_MEMORY = 2 * 1024**3


def _free_ram() -> int:
    """Bytes of memory that programs can still use."""
    try:
        if sys.platform == "win32":

            class Status(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("load", ctypes.c_ulong),
                    *(
                        (name, ctypes.c_ulonglong)
                        for name in (
                            "total",
                            "available",
                            "total_page",
                            "available_page",
                            "total_virtual",
                            "available_virtual",
                            "extended",
                        )
                    ),
                ]

            status = Status(length=ctypes.sizeof(Status))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.available)
        else:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        pass
    return UNKNOWN_FREE_MEMORY


def _bytes_needed(preparation: DataPreparation, noise: bool) -> int:
    """Memory for the kept rows (see _KeptData for the number types)."""
    inputs, targets = len(preparation.input_columns), len(preparation.target_columns)
    train = preparation.rows_by_split.get("train", 0)
    validation = preparation.rows_by_split.get("validation", 0)
    train_row = 4 * targets + (16 * inputs if noise else 4 * inputs)
    return train * train_row + validation * 4 * (inputs + targets)


class TrainingData:
    """Mini-batches of (inputs, targets) on the training device."""

    location = "file"

    def __init__(self, preparation, device, noise_columns):
        self.preparation = preparation
        self.device = device
        self.noise_columns = dict(noise_columns or {})

    def check(self, preparation, device, noise_columns) -> None:
        """Refuse rows that were loaded for other settings."""
        if (
            preparation != self.preparation
            or device != self.device
            or dict(noise_columns or {}) != self.noise_columns
        ):
            raise ValueError("The training data was loaded for other settings.")

    def train_batches(self, *, shuffle_seed: int, noise_seed) -> Iterator[tuple]:
        """One epoch of training rows, with fresh input noise if it is used."""
        raise NotImplementedError

    def validation_batches(self) -> Iterator[tuple]:
        raise NotImplementedError


class _FileData(TrainingData):
    """Reads the catalogue again for every epoch: slow, but needs no memory."""

    def __init__(self, source, preparation, device, noise_columns, separator, torch):
        super().__init__(preparation, device, noise_columns)
        self._source = source
        self._separator = separator
        self._torch = torch

    def _tensor(self, values):
        return self._torch.as_tensor(
            values, dtype=self._torch.float32, device=self.device
        )

    def train_batches(self, *, shuffle_seed, noise_seed):
        noise_rng = np.random.default_rng(noise_seed) if self.noise_columns else None
        for batch in iter_prepared_batches(
            self._source,
            self.preparation,
            split="train",
            separator=self._separator,
            shuffle_seed=shuffle_seed,
            error_columns=self.noise_columns or None,
        ):
            inputs = batch[0]
            if noise_rng is not None:
                # batch[2] holds 1-sigma input errors already in scaled units.
                inputs = inputs + noise_rng.standard_normal(inputs.shape) * batch[2]
            yield self._tensor(inputs), self._tensor(batch[1])

    def validation_batches(self):
        for inputs, targets in iter_prepared_batches(
            self._source,
            self.preparation,
            split="validation",
            separator=self._separator,
        ):
            yield self._tensor(inputs), self._tensor(targets)


class _KeptData(TrainingData):
    """Holds the rows in GPU memory or RAM, one group per chunk of the file.

    Without input noise everything is kept as float32, the type the network
    uses. With noise, the training inputs and their errors are kept as
    float64, because the noise is added before rounding to float32.
    """

    def __init__(self, train, validation, preparation, device, noise_columns, torch):
        super().__init__(preparation, device, noise_columns)
        self._torch = torch
        self._train = train
        self._validation = [
            batch
            for rows, order in zip(
                validation, self._orders(validation, preparation.random_seed + 1)
            )
            for batch in self._batches(rows[0][order], rows[1][order])
        ]

    @property
    def location(self) -> str:
        kept = self._train or self._validation
        return "gpu" if kept and kept[0][0].device.type == "cuda" else "ram"

    def _orders(self, chunks, seed):
        """The shuffled row numbers of each chunk, as iter_prepared_batches."""
        rng = np.random.default_rng(seed)
        for rows in chunks:
            order = self._torch.from_numpy(rng.permutation(len(rows[0])))
            yield order.to(rows[0].device)

    def _batches(self, inputs, targets):
        inputs = inputs.to(device=self.device, dtype=self._torch.float32)
        targets = targets.to(self.device)
        size = self.preparation.batch_size
        for start in range(0, len(inputs), size):
            yield inputs[start : start + size], targets[start : start + size]

    def train_batches(self, *, shuffle_seed, noise_seed):
        noise_rng = np.random.default_rng(noise_seed) if self.noise_columns else None
        for rows, order in zip(self._train, self._orders(self._train, shuffle_seed)):
            inputs = rows[0][order]
            if noise_rng is not None:
                noise = self._torch.from_numpy(noise_rng.standard_normal(inputs.shape))
                inputs = inputs + noise.to(inputs.device) * rows[2][order]
            yield from self._batches(inputs, rows[1][order])

    def validation_batches(self):
        return iter(self._validation)


def load_training_data(
    source: str | Path | BinaryIO,
    preparation: DataPreparation,
    *,
    separator: str | None = ",",
    device: str = "auto",
    noise_columns: Mapping[str, str] | None = None,
    keep: str = "auto",
) -> TrainingData:
    """Read the rows once and keep them in the fastest memory they fit in.

    keep: "auto", or "gpu", "ram" or "file" to choose the place ("gpu" needs
    training on a GPU).
    """
    from .neural_network import _device, _torch

    if keep not in ("auto", "gpu", "ram", "file"):
        raise ValueError("Keep the training data in auto, gpu, ram or file.")
    torch, _ = _torch()
    target = _device(torch, device)
    if keep == "gpu" and target.type != "cuda":
        raise ValueError("Only training on a GPU can keep the data in GPU memory.")
    noise_columns = dict(noise_columns or {})
    needed = _bytes_needed(preparation, bool(noise_columns))
    if keep == "file" or (keep == "auto" and needed > MEMORY_SHARE * _free_ram()):
        return _FileData(source, preparation, target, noise_columns, separator, torch)

    train, validation = [], []
    for parts in iter_prepared_chunks(
        source,
        preparation,
        splits=("train", "validation"),
        separator=separator,
        error_columns=noise_columns or None,
    ):
        for split, chunks in (("train", train), ("validation", validation)):
            inputs, targets, errors = parts[split]
            if not len(inputs):
                continue
            with_noise = split == "train" and errors is not None
            rows = [
                torch.as_tensor(
                    inputs, dtype=torch.float64 if with_noise else torch.float32
                ),
                torch.as_tensor(targets, dtype=torch.float32),
            ]
            if with_noise:
                rows.append(torch.as_tensor(errors, dtype=torch.float64))
            chunks.append(rows)

    def build(where):
        moved = [
            [[part.to(where) for part in rows] for rows in chunks]
            for chunks in (train, validation)
        ]
        return _KeptData(*moved, preparation, target, noise_columns, torch)

    if target.type == "cuda" and keep != "ram":
        free = torch.cuda.mem_get_info(target)[0]
        if keep == "gpu" or needed <= MEMORY_SHARE * free:
            try:
                return build(target)
            except torch.cuda.OutOfMemoryError:
                if keep == "gpu":
                    raise
                torch.cuda.empty_cache()
    return build(torch.device("cpu"))
