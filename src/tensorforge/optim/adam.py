"""Adam optimization algorithm."""

from __future__ import annotations

import math

import numpy as np

from tensorforge.optim.optimizer import Optimizer


class Adam(Optimizer):
    """Adaptive Moment Estimation optimizer."""

    def __init__(
        self,
        parameters,
        lr: float = 0.001,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(parameters)

        if isinstance(lr, bool) or not isinstance(lr, (int, float)):
            raise TypeError("lr must be a real number.")

        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be finite and greater than zero.")

        if not isinstance(betas, (tuple, list)) or len(betas) != 2:
            raise TypeError("betas must contain exactly two values.")

        beta1, beta2 = betas

        for name, value in (("beta1", beta1), ("beta2", beta2)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a real number.")

            if not math.isfinite(value) or not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1).")

        if isinstance(eps, bool) or not isinstance(eps, (int, float)):
            raise TypeError("eps must be a real number.")

        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and greater than zero.")

        if isinstance(weight_decay, bool) or not isinstance(
            weight_decay, (int, float)
        ):
            raise TypeError("weight_decay must be a real number.")

        if not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError(
                "weight_decay must be finite and non-negative."
            )

        self.lr = float(lr)
        self.betas = (float(beta1), float(beta2))
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)

        self._state = {
            id(parameter): {
                "step": 0,
                "exp_avg": np.zeros_like(parameter._data, dtype=np.float64),
                "exp_avg_sq": np.zeros_like(parameter._data, dtype=np.float64),
            }
            for parameter in self._parameters
        }

    def step(self) -> None:
        """Update parameters using bias-corrected adaptive moments."""

        beta1, beta2 = self.betas

        for parameter in self._parameters:
            if parameter.grad is None:
                continue

            gradient = parameter.grad._data

            if gradient.shape != parameter._data.shape:
                raise ValueError(
                    "Parameter gradient shape must match parameter shape."
                )

            if not np.all(np.isfinite(gradient)):
                raise ValueError("Gradients must contain finite values.")

            gradient = gradient.copy()

            if self.weight_decay:
                gradient += self.weight_decay * parameter._data

            state = self._state[id(parameter)]
            state["step"] += 1

            state["exp_avg"] *= beta1
            state["exp_avg"] += (1.0 - beta1) * gradient

            state["exp_avg_sq"] *= beta2
            state["exp_avg_sq"] += (1.0 - beta2) * np.square(gradient)

            step = state["step"]

            corrected_avg = state["exp_avg"] / (1.0 - beta1 ** step)
            corrected_avg_sq = state["exp_avg_sq"] / (1.0 - beta2 ** step)

            parameter._data[...] -= (
                self.lr
                * corrected_avg
                / (np.sqrt(corrected_avg_sq) + self.eps)
            )