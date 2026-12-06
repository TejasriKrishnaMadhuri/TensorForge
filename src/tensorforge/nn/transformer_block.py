"""Pre-normalization transformer decoder block."""

from __future__ import annotations

import numpy as np

from tensorforge.nn.feed_forward import FeedForward
from tensorforge.nn.layer_norm import LayerNorm
from tensorforge.nn.modules import Module
from tensorforge.nn.multi_head_attention import MultiHeadAttention
from tensorforge.tensor import Tensor


class TransformerDecoderBlock(Module):
    """Causal self-attention and feed-forward residual block."""

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        feedforward_dim: int,
        seed: int | None = None,
    ) -> None:
        super().__init__()

        for name, value in (
            ("embedding_dim", embedding_dim),
            ("num_heads", num_heads),
            ("feedforward_dim", feedforward_dim),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer.")

        if embedding_dim % num_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible by num_heads."
            )

        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int)
        ):
            raise TypeError("seed must be an integer or None.")

        self.embedding_dim = embedding_dim

        seeds = (
            [None, None]
            if seed is None
            else [seed + 10, seed + 20]
        )

        self.norm1 = LayerNorm(embedding_dim)
        self.attention = MultiHeadAttention(
            embedding_dim,
            num_heads,
            causal=True,
            seed=seeds[0],
        )
        self.norm2 = LayerNorm(embedding_dim)
        self.feed_forward = FeedForward(
            embedding_dim,
            feedforward_dim,
            seed=seeds[1],
        )

    def forward(self, inputs: Tensor) -> Tensor:
        """Apply pre-normalized attention and feed-forward residual paths."""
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

        attended = inputs + self.attention(self.norm1(inputs))
        return attended + self.feed_forward(self.norm2(attended))