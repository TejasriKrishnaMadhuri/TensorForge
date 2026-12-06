"""Mini-batch data loading utilities."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from tensorforge.data.dataset import TensorDataset
from tensorforge.tensor import Tensor


class DataLoader:
    """Iterate over a TensorDataset in mini-batches."""

    def __init__(
        self,
        dataset: TensorDataset,
        batch_size: int = 32,
        shuffle: bool = False,
        drop_last: bool = False,
        seed: int | None = None,
    ) -> None:
        if not isinstance(dataset, TensorDataset):
            raise TypeError("dataset must be a TensorDataset.")

        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an integer.")

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if not isinstance(shuffle, bool):
            raise TypeError("shuffle must be a bool.")

        if not isinstance(drop_last, bool):
            raise TypeError("drop_last must be a bool.")

        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise TypeError("seed must be an integer or None.")

        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        sample_count = len(self.dataset)

        if self.drop_last:
            return sample_count // self.batch_size

        return (sample_count + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[tuple[Tensor, ...]]:
        indices = np.arange(len(self.dataset))

        if self.shuffle:
            self._rng.shuffle(indices)

        tensors = self.dataset.tensors

        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start:start + self.batch_size]

            if self.drop_last and len(batch_indices) < self.batch_size:
                break

            yield tuple(
                Tensor(tensor.numpy(copy=False)[batch_indices])
                for tensor in tensors
            )