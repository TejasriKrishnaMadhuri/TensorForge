"""Differentiable neural-network activation layers."""

from __future__ import annotations

from typing import Any

import numpy as np

from tensorforge.nn.modules import Module
from tensorforge.tensor import Tensor


def _apply_activation(
    inputs: Tensor,
    output_data: Any,
    derivative: Any,
    operation: str,
) -> Tensor:
    """Create an activation output with its reverse-mode gradient."""
    output = Tensor(output_data, requires_grad=inputs.requires_grad)

    if not inputs.requires_grad:
        return output

    output._parents = (inputs,)
    output._op = operation

    def _backward() -> None:
        if output.grad is None:
            return

        inputs._accumulate_grad(
            output.grad._data * derivative
        )

    output._backward = _backward
    return output


class ReLU(Module):
    """Rectified Linear Unit activation."""

    def forward(self, inputs: Tensor) -> Tensor:
        if not isinstance(inputs, Tensor):
            raise TypeError("ReLU input must be a Tensor.")

        output = np.maximum(inputs._data, 0)
        derivative = (inputs._data > 0).astype(np.float64)

        return _apply_activation(
            inputs, output, derivative, "relu"
        )


class Sigmoid(Module):
    """Numerically stable logistic sigmoid activation."""

    def forward(self, inputs: Tensor) -> Tensor:
        if not isinstance(inputs, Tensor):
            raise TypeError("Sigmoid input must be a Tensor.")

        data = inputs._data
        positive = data >= 0

        exp_negative = np.exp(-np.maximum(data, 0))
        exp_positive = np.exp(np.minimum(data, 0))

        output = np.where(
            positive,
            1.0 / (1.0 + exp_negative),
            exp_positive / (1.0 + exp_positive),
        )

        derivative = output * (1.0 - output)

        return _apply_activation(
            inputs, output, derivative, "sigmoid"
        )


class Tanh(Module):
    """Hyperbolic tangent activation."""

    def forward(self, inputs: Tensor) -> Tensor:
        if not isinstance(inputs, Tensor):
            raise TypeError("Tanh input must be a Tensor.")

        output = np.tanh(inputs._data)
        derivative = 1.0 - np.square(output)

        return _apply_activation(
            inputs, output, derivative, "tanh"
        )

class GELU(Module):
    """Gaussian Error Linear Unit using the tanh approximation."""

    def forward(self, inputs: Tensor) -> Tensor:
        if not isinstance(inputs, Tensor):
            raise TypeError("GELU input must be a Tensor.")

        coefficient = np.sqrt(2.0 / np.pi)
        cubic_coefficient = 0.044715

        data = inputs._data
        inner = coefficient * (
            data + cubic_coefficient * data ** 3
        )
        tangent = np.tanh(inner)

        output = 0.5 * data * (1.0 + tangent)
        derivative = (
            0.5 * (1.0 + tangent)
            + 0.5 * data * (1.0 - tangent ** 2)
            * coefficient
            * (1.0 + 3.0 * cubic_coefficient * data ** 2)
        )

        return _apply_activation(
            inputs, output, derivative, "gelu"
        )
