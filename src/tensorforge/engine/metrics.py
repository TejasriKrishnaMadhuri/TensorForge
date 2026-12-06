"""Metrics for evaluating TensorForge models."""

from __future__ import annotations

import numpy as np

from tensorforge.tensor import Tensor


def accuracy(predictions: Tensor, targets: Tensor) -> float:
    """Calculate binary or multiclass classification accuracy.

    Binary predictions must be probabilities in [0, 1] and have
    the same shape as binary targets containing only 0 and 1.

    Multiclass predictions must be logits shaped (batch, classes).
    Targets must contain integer class indices shaped (batch,).
    """

    if not isinstance(predictions, Tensor):
        raise TypeError("predictions must be a Tensor.")

    if not isinstance(targets, Tensor):
        raise TypeError("targets must be a Tensor.")

    predicted_values = predictions.numpy(copy=False)
    target_values = targets.numpy(copy=False)

    if predicted_values.ndim == 2 and predicted_values.shape[1] >= 2:
        if predicted_values.shape[0] == 0:
            raise ValueError("Accuracy does not support empty tensors.")

        if target_values.shape != (predicted_values.shape[0],):
            raise ValueError(
                "Multiclass targets must have shape (batch_size,)."
            )

        if not np.all(np.isfinite(predicted_values)):
            raise ValueError("Predictions must be finite.")

        if not np.all(np.isfinite(target_values)):
            raise ValueError("Targets must be finite.")

        if not np.all(target_values == np.floor(target_values)):
            raise ValueError("Multiclass targets must be integer indices.")

        predicted_classes = np.argmax(predicted_values, axis=1)

        if np.any(target_values < 0) or np.any(
            target_values >= predicted_values.shape[1]
        ):
            raise ValueError("Target class indices are out of range.")

        return float(np.mean(predicted_classes == target_values))

    if predicted_values.shape != target_values.shape:
        raise ValueError(
            "Binary predictions and targets must have identical shapes."
        )

    if predicted_values.size == 0:
        raise ValueError("Accuracy does not support empty tensors.")

    if not np.all(np.isfinite(predicted_values)):
        raise ValueError("Predictions must be finite.")

    if not np.all(np.isfinite(target_values)):
        raise ValueError("Targets must be finite.")

    if np.any(predicted_values < 0) or np.any(predicted_values > 1):
        raise ValueError("Binary predictions must be probabilities in [0, 1].")

    if np.any((target_values != 0) & (target_values != 1)):
        raise ValueError("Binary targets must contain only 0 and 1.")

    predicted_classes = predicted_values >= 0.5

    return float(np.mean(predicted_classes == target_values))