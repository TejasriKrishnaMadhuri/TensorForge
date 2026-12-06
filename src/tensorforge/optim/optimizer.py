"""Base classes for parameter optimization."""

from __future__ import annotations

from collections.abc import Iterable

from tensorforge.tensor import Tensor


class Optimizer:
    """Base class for optimizers operating on trainable tensors."""

    def __init__(self, parameters: Iterable[Tensor]) -> None:
        if isinstance(parameters, Tensor):
            raise TypeError(
                "parameters must be an iterable of Tensors, not a single Tensor."
            )

        try:
            supplied = list(parameters)
        except TypeError as exc:
            raise TypeError("parameters must be iterable.") from exc

        if not supplied:
            raise ValueError("Optimizer requires at least one parameter.")

        unique_parameters = []
        seen = set()

        for parameter in supplied:
            if not isinstance(parameter, Tensor):
                raise TypeError("Every optimizer parameter must be a Tensor.")

            if not parameter.requires_grad:
                raise ValueError(
                    "Optimizer parameters must have requires_grad=True."
                )

            identity = id(parameter)

            if identity not in seen:
                seen.add(identity)
                unique_parameters.append(parameter)

        self._parameters = tuple(unique_parameters)

    @property
    def parameters(self) -> tuple[Tensor, ...]:
        """Return the optimizer's parameters."""
        return self._parameters

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear gradients for all optimized parameters."""

        if not isinstance(set_to_none, bool):
            raise TypeError("set_to_none must be a bool.")

        for parameter in self._parameters:
            if parameter.grad is None:
                continue

            if set_to_none:
                parameter.grad = None
            else:
                parameter.grad._data[...] = 0

    def step(self) -> None:
        """Update parameters. Implemented by concrete optimizers."""
        raise NotImplementedError(
            "Optimizer subclasses must implement step()."
        )