"""Layer normalization."""

from __future__ import annotations

import math

import numpy as np

from tensorforge.nn.modules import Module, Parameter
from tensorforge.tensor import Tensor


class LayerNorm(Module):
    """Normalize the final dimension with trainable scale and bias."""

    def __init__(
        self,
        embedding_dim: int,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()

        if (
            isinstance(embedding_dim, bool)
            or not isinstance(embedding_dim, int)
            or embedding_dim <= 0
        ):
            raise ValueError("embedding_dim must be a positive integer.")

        if (
            isinstance(eps, bool)
            or not isinstance(eps, (int, float))
            or not math.isfinite(eps)
            or eps <= 0
        ):
            raise ValueError("eps must be a finite positive number.")

        self.embedding_dim = embedding_dim
        self.eps = float(eps)

        self.weight = Parameter(np.ones(embedding_dim, dtype=np.float64))
        self.bias = Parameter(np.zeros(embedding_dim, dtype=np.float64))

    def forward(self, inputs: Tensor) -> Tensor:
        """Normalize each feature vector independently."""
        if not isinstance(inputs, Tensor):
            raise TypeError("inputs must be a Tensor.")
        if inputs.ndim == 0 or inputs.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"Expected final input dimension {self.embedding_dim}, "
                f"got shape {inputs.shape}."
            )
        if not np.all(np.isfinite(inputs._data)):
            raise ValueError("inputs must contain finite values.")

        mean = inputs.mean(axis=-1, keepdims=True)
        centered = inputs - mean
        variance = (centered ** 2).mean(axis=-1, keepdims=True)
        normalized = centered / ((variance + self.eps) ** 0.5)

        return normalized * self.weight + self.bias