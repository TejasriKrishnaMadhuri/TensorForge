"""Fully connected neural-network layers."""

from __future__ import annotations

import math

import numpy as np

from tensorforge.nn.modules import Module, Parameter
from tensorforge.tensor import Tensor


class Linear(Module):
    """Apply an affine transformation to the final input dimension."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        seed: int | None = None,
    ) -> None:
        super().__init__()

        if (
            isinstance(in_features, bool)
            or not isinstance(in_features, int)
            or in_features <= 0
        ):
            raise ValueError("in_features must be a positive integer.")

        if (
            isinstance(out_features, bool)
            or not isinstance(out_features, int)
            or out_features <= 0
        ):
            raise ValueError("out_features must be a positive integer.")

        if not isinstance(bias, bool):
            raise TypeError("bias must be a boolean.")

        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int)
        ):
            raise TypeError("seed must be an integer or None.")

        self.in_features = in_features
        self.out_features = out_features

        limit = math.sqrt(6.0 / (in_features + out_features))
        generator = np.random.default_rng(seed)

        weight = generator.uniform(
            -limit,
            limit,
            size=(out_features, in_features),
        )
        self.weight = Parameter(weight)

        if bias:
            self.bias = Parameter(np.zeros(out_features, dtype=np.float64))
        else:
            self.bias = None

    def forward(self, inputs: Tensor) -> Tensor:
        """Apply inputs @ weight.T + bias."""
        if not isinstance(inputs, Tensor):
            raise TypeError("Linear input must be a Tensor.")

        if inputs.ndim == 0 or inputs.shape[-1] != self.in_features:
            raise ValueError(
                f"Expected input's final dimension to be {self.in_features}, "
                f"got shape {inputs.shape}."
            )

        output = inputs @ self.weight.T

        if self.bias is not None:
            output = output + self.bias

        return output