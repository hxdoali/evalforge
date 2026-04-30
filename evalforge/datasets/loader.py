"""Streaming dataset loader with batching support."""

from __future__ import annotations

from typing import Any, Generator, Iterator, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class DatasetLoader(Protocol):
    """Protocol for dataset loaders.

    Must be callable and yield (x_batch, y_batch) tuples when invoked,
    enabling streaming evaluation without loading entire datasets into memory.
    """

    def __call__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]: ...


class ArrayDatasetLoader:
    """Streams batches from in-memory numpy arrays.

    Usage::

        loader = ArrayDatasetLoader(X, y, batch_size=32)
        for x_batch, y_batch in loader():
            predictions = model.predict(x_batch)
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        batch_size: int = 64,
        shuffle: bool = False,
        seed: int | None = None,
    ) -> None:
        self.x = np.asarray(x)
        self.y = np.asarray(y)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed

        if self.x.shape[0] != self.y.shape[0]:
            raise ValueError(
                f"x and y must have same number of samples, "
                f"got {self.x.shape[0]} and {self.y.shape[0]}"
            )

    def __call__(self) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
        n = self.x.shape[0]
        indices = np.arange(n)

        if self.shuffle:
            rng = np.random.default_rng(self.seed)
            rng.shuffle(indices)

        for start in range(0, n, self.batch_size):
            end = min(start + self.batch_size, n)
            batch_idx = indices[start:end]
            yield self.x[batch_idx], self.y[batch_idx]

    @property
    def num_samples(self) -> int:
        return self.x.shape[0]

    @property
    def num_batches(self) -> int:
        return int(np.ceil(self.num_samples / self.batch_size))


class CSVDatasetLoader:
    """Streams batches from a CSV file without loading it entirely into memory."""

    def __init__(
        self,
        path: str,
        target_column: str,
        batch_size: int = 64,
        delimiter: str = ",",
    ) -> None:
        self.path = path
        self.target_column = target_column
        self.batch_size = batch_size
        self.delimiter = delimiter

    def __call__(self) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
        import csv

        with open(self.path) as f:
            reader = csv.DictReader(f, delimiter=self.delimiter)
            x_batch: list[list[float]] = []
            y_batch: list[Any] = []

            for row in reader:
                y_val = float(row.pop(self.target_column))
                x_row = [float(v) for v in row.values()]
                x_batch.append(x_row)
                y_batch.append(y_val)

                if len(x_batch) >= self.batch_size:
                    yield np.array(x_batch), np.array(y_batch)
                    x_batch, y_batch = [], []

            if x_batch:
                yield np.array(x_batch), np.array(y_batch)
