"""Differentiable scaled dot-product attention."""

from __future__ import annotations

import math

import numpy as np

from tensorforge.nn.modules import Module
from tensorforge.tensor import Tensor


class ScaledDotProductAttention(Module):
    """Compute scaled dot-product attention with optional causal masking."""

    def __init__(self, causal: bool = True) -> None:
        super().__init__()

        if not isinstance(causal, bool):
            raise TypeError("causal must be a boolean.")

        self.causal = causal

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
    ) -> Tensor:
        """Attend over the sequence dimension of four-dimensional inputs."""
        for name, tensor in (
            ("query", query),
            ("key", key),
            ("value", value),
        ):
            if not isinstance(tensor, Tensor):
                raise TypeError(f"{name} must be a Tensor.")
            if tensor.ndim != 4:
                raise ValueError(
                    f"{name} must have shape (batch, heads, sequence, features)."
                )
            if not np.all(np.isfinite(tensor._data)):
                raise ValueError(f"{name} must contain finite values.")

        if query.shape[:2] != key.shape[:2]:
            raise ValueError("query and key batch/head dimensions must match.")
        if key.shape[:2] != value.shape[:2]:
            raise ValueError("key and value batch/head dimensions must match.")
        if query.shape[-1] != key.shape[-1]:
            raise ValueError("query and key feature dimensions must match.")
        if key.shape[-2] != value.shape[-2]:
            raise ValueError("key and value sequence lengths must match.")
        if query.shape[-2] == 0 or key.shape[-2] == 0:
            raise ValueError("attention sequences must not be empty.")
        if self.causal and query.shape[-2] != key.shape[-2]:
            raise ValueError(
                "causal self-attention requires equal query and key lengths."
            )

        batch_size, num_heads, query_length, head_dim = query.shape
        key_length = key.shape[-2]
        scale = 1.0 / math.sqrt(head_dim)

        scores = np.matmul(
            query._data,
            np.swapaxes(key._data, -1, -2),
        ) * scale

        if self.causal:
            mask = np.triu(
                np.ones((query_length, key_length), dtype=bool),
                k=1,
            )
            scores = np.where(mask[None, None, :, :], -np.inf, scores)

        row_max = np.max(scores, axis=-1, keepdims=True)
        exponentials = np.exp(scores - row_max)
        probabilities = exponentials / np.sum(
            exponentials,
            axis=-1,
            keepdims=True,
        )

        output_data = np.matmul(probabilities, value._data)

        requires_grad = (
            query.requires_grad
            or key.requires_grad
            or value.requires_grad
        )
        output = Tensor(output_data, requires_grad=requires_grad)

        if not requires_grad:
            return output

        output._parents = (query, key, value)
        output._op = "scaled_dot_product_attention"

        def _backward() -> None:
            if output.grad is None:
                return

            grad_output = output.grad._data

            if value.requires_grad:
                grad_value = np.matmul(
                    np.swapaxes(probabilities, -1, -2),
                    grad_output,
                )
                value._accumulate_grad(grad_value)

            grad_probabilities = np.matmul(
                grad_output,
                np.swapaxes(value._data, -1, -2),
            )

            grad_scores = probabilities * (
                grad_probabilities
                - np.sum(
                    grad_probabilities * probabilities,
                    axis=-1,
                    keepdims=True,
                )
            )

            if self.causal:
                grad_scores = np.where(
                    mask[None, None, :, :],
                    0.0,
                    grad_scores,
                )

            if query.requires_grad:
                grad_query = np.matmul(grad_scores, key._data) * scale
                query._accumulate_grad(grad_query)

            if key.requires_grad:
                grad_key = np.matmul(
                    np.swapaxes(grad_scores, -1, -2),
                    query._data,
                ) * scale
                key._accumulate_grad(grad_key)

        output._backward = _backward
        return output