"""Core Tensor abstraction for TensorForge."""

from __future__ import annotations

from typing import Any

import numpy as np


class Tensor:
    """A NumPy-backed multidimensional tensor.

    Tensor owns its numerical storage and exposes basic metadata.
    Automatic differentiation will be implemented by the autograd
    subsystem in a later phase.
    """

    def __init__(
        self,
        data: Any,
        dtype: np.dtype | type | None = None,
        requires_grad: bool = False,
        copy: bool = True,
    ) -> None:
        if isinstance(data, Tensor):
            data = data._data

        try:
            array = np.array(data, dtype=dtype, copy=copy)
        except (TypeError, ValueError) as exc:
            raise TypeError("Tensor data could not be converted to a NumPy array.") from exc

        if array.dtype.kind not in "biufc":
            raise TypeError(
                "Tensor supports boolean, integer, unsigned, floating-point, "
                "and complex numerical data."
            )

        self._data = array
        self.requires_grad = bool(requires_grad)
        self.grad: Tensor | None = None

        # Automatic differentiation graph metadata.
        self._parents: tuple[Tensor, ...] = ()
        self._op: str = ""
        self._backward = lambda: None

    @property
    def data(self) -> np.ndarray:
        """Return the underlying NumPy array."""
        return self._data

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    def __len__(self) -> int:
        """Return the size of the tensor's first dimension."""
        if self.ndim == 0:
            raise TypeError("len() of a scalar tensor.")
        return self.shape[0]

    @property
    def ndim(self) -> int:
        return self._data.ndim

    @property
    def size(self) -> int:
        return self._data.size

    @property
    def dtype(self) -> np.dtype:
        return self._data.dtype

    def numpy(self, copy: bool = True) -> np.ndarray:
        """Return the underlying array, copying by default."""
        return self._data.copy() if copy else self._data

    def item(self) -> Any:
        """Return the Python scalar contained in a zero-dimensional tensor."""
        return self._data.item()

    def _accumulate_grad(self, gradient: Any) -> None:
        """Accumulate a gradient without constructing a higher-order graph."""
        if not self.requires_grad:
            return

        gradient_array = np.asarray(gradient)
        gradient_dtype = np.result_type(gradient_array.dtype, np.float64)
        gradient_array = gradient_array.astype(gradient_dtype, copy=False)

        if self.grad is None:
            self.grad = Tensor(gradient_array, copy=True)
        else:
            self.grad._data += gradient_array

    def _binary_op(self, other: Any, operation: Any, reverse: bool = False) -> Tensor:
        """Apply a binary operation and attach its reverse-mode gradient."""
        from tensorforge.autograd.utils import unbroadcast

        other_tensor = other if isinstance(other, Tensor) else None

        if reverse:
            left_data = other_tensor._data if other_tensor is not None else other
            right_data = self._data
            left_tensor = other_tensor
            right_tensor = self
        else:
            left_data = self._data
            right_data = other_tensor._data if other_tensor is not None else other
            left_tensor = self
            right_tensor = other_tensor

        requires_grad = any(
            tensor is not None and tensor.requires_grad
            for tensor in (left_tensor, right_tensor)
        )

        result_data = operation(left_data, right_data)
        output = Tensor(result_data, requires_grad=requires_grad)

        parents = tuple(
            tensor for tensor in (left_tensor, right_tensor)
            if tensor is not None and tensor.requires_grad
        )

        if not parents:
            return output

        output._parents = parents
        output._op = operation.__name__

        def _backward() -> None:
            if output.grad is None:
                return

            grad_output = output.grad._data

            if left_tensor is not None and left_tensor.requires_grad:
                if operation is np.add:
                    grad_left = grad_output
                elif operation is np.subtract:
                    grad_left = grad_output
                elif operation is np.multiply:
                    grad_left = grad_output * right_data
                elif operation is np.true_divide:
                    grad_left = grad_output / right_data
                elif operation is np.power:
                    grad_left = (
                        grad_output
                        * right_data
                        * np.power(left_data, right_data - 1)
                    )
                else:
                    raise NotImplementedError(
                        f"Backward not implemented for {operation.__name__}."
                    )

                left_tensor._accumulate_grad(
                    unbroadcast(grad_left, left_tensor.shape)
                )

            if right_tensor is not None and right_tensor.requires_grad:
                if operation is np.add:
                    grad_right = grad_output
                elif operation is np.subtract:
                    grad_right = -grad_output
                elif operation is np.multiply:
                    grad_right = grad_output * left_data
                elif operation is np.true_divide:
                    grad_right = (
                        -grad_output * left_data / np.square(right_data)
                    )
                elif operation is np.power:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        grad_right = (
                            grad_output
                            * output._data
                            * np.log(left_data)
                        )
                else:
                    raise NotImplementedError(
                        f"Backward not implemented for {operation.__name__}."
                    )

                right_tensor._accumulate_grad(
                    unbroadcast(grad_right, right_tensor.shape)
                )

        output._backward = _backward
        return output
    def __add__(self, other: Any) -> Tensor:
        return self._binary_op(other, np.add)

    def __radd__(self, other: Any) -> Tensor:
        return self.__add__(other)

    def __sub__(self, other: Any) -> Tensor:
        return self._binary_op(other, np.subtract)

    def __rsub__(self, other: Any) -> Tensor:
        return self._binary_op(other, np.subtract, reverse=True)

    def __mul__(self, other: Any) -> Tensor:
        return self._binary_op(other, np.multiply)

    def __rmul__(self, other: Any) -> Tensor:
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> Tensor:
        return self._binary_op(other, np.divide)

    def __rtruediv__(self, other: Any) -> Tensor:
        return self._binary_op(other, np.divide, reverse=True)

    def __pow__(self, exponent: Any) -> Tensor:
        return self._binary_op(exponent, np.power)

    def __rpow__(self, base: Any) -> Tensor:
        return self._binary_op(base, np.power, reverse=True)

    def __neg__(self) -> Tensor:
        """Negate tensor values and propagate reverse-mode gradients."""
        result = Tensor(
            -self._data,
            requires_grad=self.requires_grad,
        )

        if self.requires_grad:
            result._parents = (self,)
            result._op = "neg"

            def _backward() -> None:
                if result.grad is not None:
                    self._accumulate_grad(-result.grad._data)

            result._backward = _backward

        return result
    def __matmul__(self, other: Any) -> Tensor:
        """Perform matrix multiplication with reverse-mode gradients."""
        from .autograd.utils import unbroadcast

        other_tensor = other if isinstance(other, Tensor) else None
        other_data = (
            other_tensor._data
            if other_tensor is not None
            else np.asarray(other)
        )

        result = Tensor(
            np.matmul(self._data, other_data),
            requires_grad=self.requires_grad or (
                other_tensor is not None and other_tensor.requires_grad
            ),
        )

        result._parents = tuple(
            parent
            for parent in (self, other_tensor)
            if parent is not None and parent.requires_grad
        )
        result._op = "matmul"

        def _backward() -> None:
            if result.grad is None:
                return

            left = self._data
            right = other_data
            grad = result.grad._data

            left_vector = left.ndim == 1
            right_vector = right.ndim == 1

            # A vector dot product produces a scalar. Handle it directly
            # rather than inserting matrix axes into a zero-dimensional grad.
            if left_vector and right_vector:
                if self.requires_grad:
                    self._accumulate_grad(grad * right)
                if other_tensor is not None and other_tensor.requires_grad:
                    other_tensor._accumulate_grad(grad * left)
                return

            left_matrix = left[np.newaxis, :] if left_vector else left
            right_matrix = (
                right[..., :, np.newaxis] if right_vector else right
            )
            grad_matrix = grad

            if left_vector:
                grad_matrix = np.expand_dims(grad_matrix, axis=-2)
            if right_vector:
                grad_matrix = np.expand_dims(grad_matrix, axis=-1)

            if self.requires_grad:
                left_grad = np.matmul(
                    grad_matrix,
                    np.swapaxes(right_matrix, -1, -2),
                )
                if left_vector:
                    left_grad = np.squeeze(left_grad, axis=-2)
                self._accumulate_grad(
                    unbroadcast(left_grad, self.shape)
                )

            if other_tensor is not None and other_tensor.requires_grad:
                right_grad = np.matmul(
                    np.swapaxes(left_matrix, -1, -2),
                    grad_matrix,
                )
                if right_vector:
                    right_grad = np.squeeze(right_grad, axis=-1)
                other_tensor._accumulate_grad(
                    unbroadcast(right_grad, other_tensor.shape)
                )

        result._backward = _backward
        return result

    def __rmatmul__(self, other: Any) -> Tensor:
        """Perform matrix multiplication with this tensor on the right."""
        return Tensor(other).__matmul__(self)
    def sum(self, axis: Any = None, keepdims: bool = False) -> Tensor:
        """Sum tensor elements and propagate reverse-mode gradients."""
        result = Tensor(
            np.sum(self._data, axis=axis, keepdims=keepdims),
            requires_grad=self.requires_grad,
        )

        if not self.requires_grad:
            return result

        result._parents = (self,)
        result._op = "sum"

        if axis is None:
            reduced_axes = tuple(range(self.ndim))
        elif isinstance(axis, tuple):
            reduced_axes = axis
        else:
            reduced_axes = (axis,)

        normalized_axes = []
        for item in reduced_axes:
            if not isinstance(item, (int, np.integer)):
                raise TypeError("Reduction axes must be integers.")
            normalized = int(item)
            if normalized < 0:
                normalized += self.ndim
            if normalized < 0 or normalized >= self.ndim:
                raise ValueError(f"Invalid reduction axis: {item}.")
            if normalized in normalized_axes:
                raise ValueError("Duplicate reduction axis.")
            normalized_axes.append(normalized)

        normalized_axes.sort()

        def _backward() -> None:
            if result.grad is None:
                return

            grad = result.grad._data
            if not keepdims:
                for reduction_axis in normalized_axes:
                    grad = np.expand_dims(grad, axis=reduction_axis)

            self._accumulate_grad(
                np.broadcast_to(grad, self.shape)
            )

        result._backward = _backward
        return result

    def mean(self, axis: Any = None, keepdims: bool = False) -> Tensor:
        """Calculate the mean and propagate reverse-mode gradients."""
        result = Tensor(
            np.mean(self._data, axis=axis, keepdims=keepdims),
            requires_grad=self.requires_grad,
        )

        if not self.requires_grad:
            return result

        if axis is None:
            reduced_axes = tuple(range(self.ndim))
        elif isinstance(axis, tuple):
            reduced_axes = axis
        else:
            reduced_axes = (axis,)

        normalized_axes = []
        for item in reduced_axes:
            if not isinstance(item, (int, np.integer)):
                raise TypeError("Reduction axes must be integers.")
            normalized = int(item)
            if normalized < 0:
                normalized += self.ndim
            if normalized < 0 or normalized >= self.ndim:
                raise ValueError(f"Invalid reduction axis: {item}.")
            if normalized in normalized_axes:
                raise ValueError("Duplicate reduction axis.")
            normalized_axes.append(normalized)

        normalized_axes.sort()
        reduction_size = int(
            np.prod([self.shape[item] for item in normalized_axes], dtype=np.int64)
        )

        result._parents = (self,)
        result._op = "mean"

        def _backward() -> None:
            if result.grad is None:
                return

            grad = result.grad._data
            if not keepdims:
                for reduction_axis in normalized_axes:
                    grad = np.expand_dims(grad, axis=reduction_axis)

            self._accumulate_grad(
                np.broadcast_to(grad / reduction_size, self.shape)
            )

        result._backward = _backward
        return result

    def max(self, axis: Any = None, keepdims: bool = False) -> Tensor:
        """Calculate the maximum and propagate gradients across tied extrema."""
        result = Tensor(
            np.max(self._data, axis=axis, keepdims=keepdims),
            requires_grad=self.requires_grad,
        )

        if not self.requires_grad:
            return result

        if axis is None:
            reduced_axes = tuple(range(self.ndim))
        elif isinstance(axis, tuple):
            reduced_axes = axis
        else:
            reduced_axes = (axis,)

        normalized_axes = []
        for item in reduced_axes:
            if not isinstance(item, (int, np.integer)):
                raise TypeError("Reduction axes must be integers.")
            normalized = int(item)
            if normalized < 0:
                normalized += self.ndim
            if normalized < 0 or normalized >= self.ndim:
                raise ValueError(f"Invalid reduction axis: {item}.")
            if normalized in normalized_axes:
                raise ValueError("Duplicate reduction axis.")
            normalized_axes.append(normalized)

        normalized_axes.sort()
        result._parents = (self,)
        result._op = "max"

        def _backward() -> None:
            if result.grad is None:
                return

            maximum = result._data
            grad = result.grad._data
            if not keepdims:
                for reduction_axis in normalized_axes:
                    maximum = np.expand_dims(maximum, axis=reduction_axis)
                    grad = np.expand_dims(grad, axis=reduction_axis)

            mask = self._data == maximum
            if np.issubdtype(self._data.dtype, np.inexact):
                mask = mask | (np.isnan(self._data) & np.isnan(maximum))

            counts = np.sum(
                mask, axis=tuple(normalized_axes), keepdims=True
            )
            self._accumulate_grad(
                mask * (grad / counts)
            )

        result._backward = _backward
        return result

    def min(self, axis: Any = None, keepdims: bool = False) -> Tensor:
        """Calculate the minimum and propagate gradients across tied extrema."""
        result = Tensor(
            np.min(self._data, axis=axis, keepdims=keepdims),
            requires_grad=self.requires_grad,
        )

        if not self.requires_grad:
            return result

        if axis is None:
            reduced_axes = tuple(range(self.ndim))
        elif isinstance(axis, tuple):
            reduced_axes = axis
        else:
            reduced_axes = (axis,)

        normalized_axes = []
        for item in reduced_axes:
            if not isinstance(item, (int, np.integer)):
                raise TypeError("Reduction axes must be integers.")
            normalized = int(item)
            if normalized < 0:
                normalized += self.ndim
            if normalized < 0 or normalized >= self.ndim:
                raise ValueError(f"Invalid reduction axis: {item}.")
            if normalized in normalized_axes:
                raise ValueError("Duplicate reduction axis.")
            normalized_axes.append(normalized)

        normalized_axes.sort()
        result._parents = (self,)
        result._op = "min"

        def _backward() -> None:
            if result.grad is None:
                return

            minimum = result._data
            grad = result.grad._data
            if not keepdims:
                for reduction_axis in normalized_axes:
                    minimum = np.expand_dims(minimum, axis=reduction_axis)
                    grad = np.expand_dims(grad, axis=reduction_axis)

            mask = self._data == minimum
            if np.issubdtype(self._data.dtype, np.inexact):
                mask = mask | (np.isnan(self._data) & np.isnan(minimum))

            counts = np.sum(
                mask, axis=tuple(normalized_axes), keepdims=True
            )
            self._accumulate_grad(
                mask * (grad / counts)
            )

        result._backward = _backward
        return result

    def reshape(self, *shape: Any) -> Tensor:
        """Return a reshaped tensor with reverse-mode gradient support."""
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])

        result = Tensor(
            self._data.reshape(*shape),
            requires_grad=self.requires_grad,
        )

        if self.requires_grad:
            result._parents = (self,)
            result._op = "reshape"

            def _backward() -> None:
                if result.grad is not None:
                    self._accumulate_grad(
                        result.grad._data.reshape(self.shape)
                    )

            result._backward = _backward

        return result

    def flatten(self) -> Tensor:
        """Return a flattened tensor with reverse-mode gradient support."""
        result = Tensor(
            self._data.flatten(),
            requires_grad=self.requires_grad,
        )

        if self.requires_grad:
            result._parents = (self,)
            result._op = "flatten"

            def _backward() -> None:
                if result.grad is not None:
                    self._accumulate_grad(
                        result.grad._data.reshape(self.shape)
                    )

            result._backward = _backward

        return result

    def transpose(self, *axes: Any) -> Tensor:
        """Return a transposed tensor with reverse-mode gradient support."""
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])

        normalized_axes = axes if axes else None
        result = Tensor(
            np.transpose(self._data, axes=normalized_axes),
            requires_grad=self.requires_grad,
        )

        if self.requires_grad:
            if normalized_axes is None:
                inverse_axes = None
            else:
                inverse_axes = tuple(
                    int(item) for item in np.argsort(normalized_axes)
                )

            result._parents = (self,)
            result._op = "transpose"

            def _backward() -> None:
                if result.grad is not None:
                    self._accumulate_grad(
                        np.transpose(
                            result.grad._data,
                            axes=inverse_axes,
                        )
                    )

            result._backward = _backward

        return result

    @property
    def T(self) -> Tensor:
        """Return the transposed tensor."""
        return self.transpose()
    def __array_ufunc__(
        self,
        ufunc: Any,
        method: str,
        *inputs: Any,
        **kwargs: Any,
    ) -> Any:
        """Dispatch supported NumPy operations involving Tensor objects."""
        supported_ufuncs = {
            np.add,
            np.subtract,
            np.multiply,
            np.true_divide,
            np.power,
            np.negative,
            np.matmul,
        }

        if ufunc not in supported_ufuncs or method != "__call__":
            return NotImplemented

        if kwargs.get("out") is not None or kwargs.keys() - {"out"}:
            return NotImplemented

        operands = tuple(
            value if isinstance(value, Tensor) else Tensor(value)
            for value in inputs
        )

        if ufunc is np.negative:
            if len(operands) != 1:
                return NotImplemented
            return -operands[0]

        if len(operands) != 2:
            return NotImplemented

        left, right = operands

        if ufunc is np.add:
            return left + right
        if ufunc is np.subtract:
            return left - right
        if ufunc is np.multiply:
            return left * right
        if ufunc is np.true_divide:
            return left / right
        if ufunc is np.power:
            return left ** right
        if ufunc is np.matmul:
            return left @ right

        return NotImplemented
    def backward(self, gradient: Any = None) -> None:
        """Compute gradients through the graph using reverse-mode autodiff.

        A gradient must be supplied for non-scalar outputs. Gradients
        accumulate at leaf tensors across repeated backward calls.
        """
        if not self.requires_grad:
            raise RuntimeError(
                "Cannot call backward() on a tensor that does not require gradients."
            )

        if gradient is None:
            if self.size != 1:
                raise RuntimeError(
                    "A gradient must be supplied for non-scalar outputs."
                )
            seed = np.ones_like(self._data, dtype=np.result_type(
                self._data.dtype, np.float64
            ))
        else:
            seed = (
                gradient._data
                if isinstance(gradient, Tensor)
                else np.asarray(gradient)
            )

            if seed.shape != self.shape:
                raise ValueError(
                    f"Gradient shape {seed.shape} does not match "
                    f"output shape {self.shape}."
                )

        if seed.dtype.kind not in "biufc":
            raise TypeError("Gradient must contain numerical values.")

        # Build a topological ordering without revisiting shared nodes.
        topology: list[Tensor] = []
        visited: set[int] = set()

        def build_topology(tensor: Tensor) -> None:
            identity = id(tensor)
            if identity in visited:
                return

            visited.add(identity)

            for parent in tensor._parents:
                build_topology(parent)

            topology.append(tensor)

        build_topology(self)

        # Intermediate gradients are local to this backward invocation.
        # Leaf gradients persist and accumulate across invocations.
        for tensor in topology:
            if tensor._parents:
                tensor.grad = None

        if self._parents:
            self.grad = Tensor(seed, copy=True)
        else:
            self._accumulate_grad(seed)

        for tensor in reversed(topology):
            tensor._backward()
    def __repr__(self) -> str:
        return f"Tensor({self._data!r}, requires_grad={self.requires_grad})"
