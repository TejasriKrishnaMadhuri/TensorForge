"""Multi-head causal self-attention."""

from __future__ import annotations

import numpy as np

from tensorforge.nn.attention import ScaledDotProductAttention
from tensorforge.nn.linear import Linear
from tensorforge.nn.modules import Module
from tensorforge.tensor import Tensor


class MultiHeadAttention(Module):
    """Project, split, attend and combine multiple attention heads."""

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        causal: bool = True,
        seed: int | None = None,
    ) -> None:
        super().__init__()

        for name, value in (
            ("embedding_dim", embedding_dim),
            ("num_heads", num_heads),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if embedding_dim % num_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible by num_heads."
            )
        if not isinstance(causal, bool):
            raise TypeError("causal must be a boolean.")
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int)
        ):
            raise TypeError("seed must be an integer or None.")

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        seeds = (
            [None] * 4
            if seed is None
            else [seed + offset for offset in range(4)]
        )

        self.query_projection = Linear(
            embedding_dim, embedding_dim, seed=seeds[0]
        )
        self.key_projection = Linear(
            embedding_dim, embedding_dim, seed=seeds[1]
        )
        self.value_projection = Linear(
            embedding_dim, embedding_dim, seed=seeds[2]
        )
        self.output_projection = Linear(
            embedding_dim, embedding_dim, seed=seeds[3]
        )
        self.attention = ScaledDotProductAttention(causal=causal)

    def _split_heads(self, inputs: Tensor) -> Tensor:
        batch_size, sequence_length, _ = inputs.shape
        return inputs.reshape(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim,
        ).transpose(0, 2, 1, 3)

    def forward(self, inputs: Tensor) -> Tensor:
        """Apply multi-head self-attention to a batch of sequences."""
        if not isinstance(inputs, Tensor):
            raise TypeError("inputs must be a Tensor.")
        if inputs.ndim != 3:
            raise ValueError(
                "inputs must have shape (batch, sequence, embedding_dim)."
            )
        if inputs.shape[0] == 0 or inputs.shape[1] == 0:
            raise ValueError("batch and sequence dimensions must be non-empty.")
        if inputs.shape[-1] != self.embedding_dim:
            raise ValueError("input embedding dimension does not match.")
        if not np.all(np.isfinite(inputs._data)):
            raise ValueError("inputs must contain finite values.")

        query = self._split_heads(self.query_projection(inputs))
        key = self._split_heads(self.key_projection(inputs))
        value = self._split_heads(self.value_projection(inputs))

        attended = self.attention(query, key, value)

        batch_size, _, sequence_length, _ = attended.shape
        combined = attended.transpose(0, 2, 1, 3).reshape(
            batch_size,
            sequence_length,
            self.embedding_dim,
        )
        return self.output_projection(combined)