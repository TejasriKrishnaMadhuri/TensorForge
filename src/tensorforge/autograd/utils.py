"""Utilities used by TensorForge automatic differentiation."""

from __future__ import annotations

from typing import Any

import numpy as np


def unbroadcast(gradient: Any, target_shape: tuple[int, ...]) -> np.ndarray:
    """Reduce a broadcasted gradient to the original input shape."""
    result = np.asarray(gradient)

    if result.ndim < len(target_shape):
        raise ValueError(
            "Gradient rank cannot be smaller than the target shape rank."
        )

    while result.ndim > len(target_shape):
        result = result.sum(axis=0)

    for axis, dimension in enumerate(target_shape):
        if dimension == 1 and result.shape[axis] != 1:
            result = result.sum(axis=axis, keepdims=True)

    if result.shape != target_shape:
        raise ValueError(
            f"Cannot reduce gradient shape {result.shape} "
            f"to target shape {target_shape}."
        )

    return result