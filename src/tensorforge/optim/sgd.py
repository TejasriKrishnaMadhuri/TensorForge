"""Stochastic gradient descent optimizer."""

from __future__ import annotations

import math

import numpy as np

from tensorforge.optim.optimizer import Optimizer


class SGD(Optimizer):
    """Stochastic gradient descent with optional momentum and weight decay."""

    def __init__(
        self,
        parameters,
        lr: float = 0.01,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(parameters)

        for name, value in (
            ("lr", lr),
            ("momentum", momentum),
            ("weight_decay", weight_decay),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a real number.")

            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if lr <= 0:
            raise ValueError("lr must be greater than zero.")

        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1).")

        if weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative.")

        self.lr = float(lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)

        self._velocity = {}

    def step(self) -> None:
        """Update parameters using their current gradients."""

        for parameter in self._parameters:
            if parameter.grad is None:
                continue

            gradient = parameter.grad._data

            if gradient.shape != parameter._data.shape:
                raise ValueError(
                    "Parameter gradient shape must match parameter shape."
                )

            update = gradient.copy()

            if self.weight_decay:
                update += self.weight_decay * parameter._data

            if self.momentum:
                identity = id(parameter)

                if identity not in self._velocity:
                    velocity = update.copy()
                else:
                    velocity = (
                        self.momentum * self._velocity[identity]
                        + update
                    )

                self._velocity[identity] = velocity
                update = velocity

            parameter._data[...] -= self.lr * update