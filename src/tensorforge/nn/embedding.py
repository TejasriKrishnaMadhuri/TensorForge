"""Token embedding layer with differentiable lookup."""

from __future__ import annotations

import math

import numpy as np

from tensorforge.nn.modules import Module, Parameter
from tensorforge.tensor import Tensor


class TokenEmbedding(Module):
    """Map integer token IDs to trainable dense embedding vectors."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        seed: int | None = None,
    ) -> None:
        super().__init__()

        for name, value in (
            ("vocab_size", vocab_size),
            ("embedding_dim", embedding_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int)
        ):
            raise TypeError("seed must be an integer or None.")

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        generator = np.random.default_rng(seed)
        scale = 1.0 / math.sqrt(embedding_dim)
        weights = generator.normal(
            0.0,
            scale,
            size=(vocab_size, embedding_dim),
        )
        self.weight = Parameter(weights)

    def forward(self, token_ids: Tensor) -> Tensor:
        """Look up embeddings and scatter-add gradients during backward."""
        if not isinstance(token_ids, Tensor):
            raise TypeError("token_ids must be a Tensor.")

        if token_ids.ndim not in (1, 2):
            raise ValueError(
                "token_ids must have shape (sequence,) or (batch, sequence)."
            )

        if token_ids.size == 0:
            raise ValueError("token_ids must not be empty.")

        if token_ids.dtype.kind not in "iu":
            raise TypeError("token_ids must contain integer values.")

        if np.any(token_ids._data < 0) or np.any(
            token_ids._data >= self.vocab_size
        ):
            raise ValueError("token_ids contain an out-of-range vocabulary ID.")

        indices = token_ids._data.astype(np.intp, copy=False)
        output_data = self.weight._data[indices]

        output = Tensor(
            output_data,
            requires_grad=self.weight.requires_grad,
        )

        if not self.weight.requires_grad:
            return output

        output._parents = (self.weight,)
        output._op = "embedding"

        def _backward() -> None:
            if output.grad is None:
                return

            embedding_gradient = np.zeros_like(self.weight._data)
            np.add.at(
                embedding_gradient,
                indices.reshape(-1),
                output.grad._data.reshape(-1, self.embedding_dim),
            )
            self.weight._accumulate_grad(embedding_gradient)

        output._backward = _backward
        return output