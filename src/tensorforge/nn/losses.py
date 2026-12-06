"""Differentiable loss functions."""

from __future__ import annotations

from typing import Any

import numpy as np

from tensorforge.nn.modules import Module
from tensorforge.tensor import Tensor


class MSELoss(Module):
    """Mean squared error loss."""

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()

        if reduction not in ("mean", "sum"):
            raise ValueError(
                "reduction must be either 'mean' or 'sum'."
            )

        self.reduction = reduction

    def forward(
        self,
        predictions: Tensor,
        targets: Tensor,
    ) -> Tensor:
        if not isinstance(predictions, Tensor):
            raise TypeError("predictions must be a Tensor.")

        if not isinstance(targets, Tensor):
            raise TypeError("targets must be a Tensor.")

        if predictions.shape != targets.shape:
            raise ValueError(
                "predictions and targets must have identical shapes."
            )

        if predictions.size == 0:
            raise ValueError(
                "MSELoss does not support empty tensors."
            )

        difference = predictions._data - targets._data
        squared_error = np.square(difference)

        if self.reduction == "mean":
            loss_value = np.mean(squared_error)
            scale = 2.0 / predictions.size
        else:
            loss_value = np.sum(squared_error)
            scale = 2.0

        output = Tensor(
            loss_value,
            requires_grad=predictions.requires_grad,
        )

        if not predictions.requires_grad:
            return output

        output._parents = (predictions,)
        output._op = "mse_loss"

        def _backward() -> None:
            if output.grad is None:
                return

            gradient = (
                output.grad._data
                * scale
                * difference
            )

            predictions._accumulate_grad(gradient)

        output._backward = _backward
        return output

class BCELoss(Module):
    """Binary cross-entropy loss for probability predictions."""

    def __init__(
        self,
        reduction: str = "mean",
        epsilon: float = 1e-7,
    ) -> None:
        super().__init__()

        if reduction not in ("mean", "sum"):
            raise ValueError(
                "reduction must be either 'mean' or 'sum'."
            )

        if not np.isfinite(epsilon) or not 0.0 < epsilon < 0.5:
            raise ValueError("epsilon must be finite and between 0 and 0.5.")

        self.reduction = reduction
        self.epsilon = float(epsilon)

    def forward(
        self,
        predictions: Tensor,
        targets: Tensor,
    ) -> Tensor:
        if not isinstance(predictions, Tensor):
            raise TypeError("predictions must be a Tensor.")

        if not isinstance(targets, Tensor):
            raise TypeError("targets must be a Tensor.")

        if predictions.shape != targets.shape:
            raise ValueError(
                "predictions and targets must have identical shapes."
            )

        if predictions.size == 0:
            raise ValueError("BCELoss does not support empty tensors.")

        probabilities = predictions._data
        target_values = targets._data

        if not np.all(np.isfinite(probabilities)):
            raise ValueError("predictions must contain finite values.")

        if not np.all(np.isfinite(target_values)):
            raise ValueError("targets must contain finite values.")

        if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
            raise ValueError("predictions must be probabilities in [0, 1].")

        if np.any(target_values < 0.0) or np.any(target_values > 1.0):
            raise ValueError("targets must be in [0, 1].")

        clipped = np.clip(
            probabilities,
            self.epsilon,
            1.0 - self.epsilon,
        )

        elementwise_loss = -(
            target_values * np.log(clipped)
            + (1.0 - target_values) * np.log1p(-clipped)
        )

        if self.reduction == "mean":
            loss_value = np.mean(elementwise_loss)
            scale = 1.0 / predictions.size
        else:
            loss_value = np.sum(elementwise_loss)
            scale = 1.0

        output = Tensor(
            loss_value,
            requires_grad=predictions.requires_grad,
        )

        if not predictions.requires_grad:
            return output

        output._parents = (predictions,)
        output._op = "bce_loss"

        derivative = np.zeros_like(probabilities, dtype=np.float64)
        interior = (
            (probabilities > self.epsilon)
            & (probabilities < 1.0 - self.epsilon)
        )

        derivative[interior] = (
            (clipped[interior] - target_values[interior])
            / (
                clipped[interior]
                * (1.0 - clipped[interior])
            )
        )

        def _backward() -> None:
            if output.grad is None:
                return

            predictions._accumulate_grad(
                output.grad._data * scale * derivative
            )

        output._backward = _backward
        return output

class CrossEntropyLoss(Module):
    """Multiclass cross-entropy loss accepting unnormalized logits."""

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()

        if reduction not in ("mean", "sum"):
            raise ValueError(
                "reduction must be either 'mean' or 'sum'."
            )

        self.reduction = reduction

    def forward(
        self,
        logits: Tensor,
        targets: Tensor,
    ) -> Tensor:
        if not isinstance(logits, Tensor):
            raise TypeError("logits must be a Tensor.")

        if not isinstance(targets, Tensor):
            raise TypeError("targets must be a Tensor.")

        if logits.ndim != 2:
            raise ValueError("logits must have shape (batch_size, num_classes).")

        batch_size, num_classes = logits.shape

        if batch_size == 0 or num_classes < 2:
            raise ValueError(
                "logits require a non-empty batch and at least two classes."
            )

        if targets.shape != (batch_size,):
            raise ValueError(
                "targets must have shape (batch_size,)."
            )

        logits_data = logits._data
        target_data = targets._data

        if not np.all(np.isfinite(logits_data)):
            raise ValueError("logits must contain finite values.")

        if not np.all(np.isfinite(target_data)):
            raise ValueError("targets must contain finite class indices.")

        if not np.all(target_data == np.floor(target_data)):
            raise ValueError("targets must contain integer class indices.")

        if np.any(target_data < 0) or np.any(target_data >= num_classes):
            raise ValueError("target class indices are out of range.")

        target_indices = target_data.astype(np.int64)

        # Stable log-sum-exp and softmax.
        row_max = np.max(logits_data, axis=1, keepdims=True)
        shifted = logits_data - row_max
        exp_shifted = np.exp(shifted)
        exp_sum = np.sum(exp_shifted, axis=1, keepdims=True)

        log_sum_exp = np.log(exp_sum[:, 0]) + row_max[:, 0]
        selected_logits = logits_data[
            np.arange(batch_size),
            target_indices,
        ]

        per_sample_loss = log_sum_exp - selected_logits

        probabilities = exp_shifted / exp_sum

        if self.reduction == "mean":
            loss_value = np.mean(per_sample_loss)
            scale = 1.0 / batch_size
        else:
            loss_value = np.sum(per_sample_loss)
            scale = 1.0

        output = Tensor(
            loss_value,
            requires_grad=logits.requires_grad,
        )

        if not logits.requires_grad:
            return output

        output._parents = (logits,)
        output._op = "cross_entropy_loss"

        gradient = probabilities.copy()
        gradient[np.arange(batch_size), target_indices] -= 1.0

        def _backward() -> None:
            if output.grad is None:
                return

            logits._accumulate_grad(
                output.grad._data * scale * gradient
            )

        output._backward = _backward
        return output
