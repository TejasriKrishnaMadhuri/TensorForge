"""Dataset utilities for TensorForge."""

from __future__ import annotations

from collections.abc import Sequence

from tensorforge.tensor import Tensor


class TensorDataset:
    """Dataset wrapping multiple tensors with matching sample dimensions."""

    def __init__(self, *tensors: Tensor) -> None:
        if not tensors:
            raise ValueError("TensorDataset requires at least one tensor.")

        if any(not isinstance(tensor, Tensor) for tensor in tensors):
            raise TypeError("All dataset components must be Tensor instances.")

        if any(tensor.ndim == 0 for tensor in tensors):
            raise ValueError("Dataset tensors must have a sample dimension.")

        sample_counts = {tensor.shape[0] for tensor in tensors}

        if len(sample_counts) != 1:
            raise ValueError("All dataset tensors must have the same sample count.")

        self.tensors = tuple(tensors)
        self._length = next(iter(sample_counts))

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("Dataset index must be an integer.")

        if index < 0:
            index += self._length

        if index < 0 or index >= self._length:
            raise IndexError("Dataset index out of range.")

        return tuple(
            Tensor(tensor.numpy(copy=False)[index])
            for tensor in self.tensors
        )