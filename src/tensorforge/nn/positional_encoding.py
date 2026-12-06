"""Sinusoidal positional encoding."""

from __future__ import annotations

import numpy as np

from tensorforge.nn.modules import Module
from tensorforge.tensor import Tensor


class PositionalEncoding(Module):
    """Add fixed sinusoidal position information to token embeddings."""

    def __init__(self, embedding_dim: int, max_length: int = 512) -> None:
        super().__init__()

        for name, value in (
            ("embedding_dim", embedding_dim),
            ("max_length", max_length),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        self.embedding_dim = embedding_dim
        self.max_length = max_length

        positions = np.arange(max_length, dtype=np.float64)[:, None]
        dimensions = np.arange(embedding_dim, dtype=np.float64)
        frequencies = np.power(
            10000.0,
            -(2.0 * np.floor(dimensions / 2.0)) / embedding_dim,
        )

        angles = positions * frequencies[None, :]
        encoding = np.empty((max_length, embedding_dim), dtype=np.float64)
        encoding[:, 0::2] = np.sin(angles[:, 0::2])
        encoding[:, 1::2] = np.cos(angles[:, 1::2])

        self._encoding = encoding

    def forward(self, inputs: Tensor) -> Tensor:
        """Add positional encodings to a sequence or batch of sequences."""
        if not isinstance(inputs, Tensor):
            raise TypeError("inputs must be a Tensor.")

        if inputs.ndim not in (2, 3):
            raise ValueError(
                "inputs must have shape (sequence, features) or "
                "(batch, sequence, features)."
            )

        if inputs.shape[-1] != self.embedding_dim:
            raise ValueError("The input embedding dimension does not match.")

        sequence_length = inputs.shape[-2]
        if sequence_length == 0:
            raise ValueError("The input sequence must not be empty.")
        if sequence_length > self.max_length:
            raise ValueError("The input sequence exceeds max_length.")

        positions = Tensor(
            self._encoding[:sequence_length],
            requires_grad=False,
        )
        return inputs + positions