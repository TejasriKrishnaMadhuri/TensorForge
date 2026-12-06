"""Transformer position-wise feed-forward network."""

from __future__ import annotations

from tensorforge.nn.activations import GELU
from tensorforge.nn.linear import Linear
from tensorforge.nn.modules import Module
from tensorforge.tensor import Tensor


class FeedForward(Module):
    """Two linear projections with GELU activation."""

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int,
        seed: int | None = None,
    ) -> None:
        super().__init__()

        for name, value in (
            ("embedding_dim", embedding_dim),
            ("hidden_dim", hidden_dim),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer.")

        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int)
        ):
            raise TypeError("seed must be an integer or None.")

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim

        first_seed = seed
        second_seed = None if seed is None else seed + 1

        self.linear1 = Linear(
            embedding_dim, hidden_dim, seed=first_seed
        )
        self.activation = GELU()
        self.linear2 = Linear(
            hidden_dim, embedding_dim, seed=second_seed
        )

    def forward(self, inputs: Tensor) -> Tensor:
        """Transform the final feature dimension."""
        if not isinstance(inputs, Tensor):
            raise TypeError("inputs must be a Tensor.")

        if inputs.ndim == 0 or inputs.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"Expected final input dimension {self.embedding_dim}, "
                f"got shape {inputs.shape}."
            )

        return self.linear2(self.activation(self.linear1(inputs)))