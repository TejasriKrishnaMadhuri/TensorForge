"""Base abstractions for TensorForge neural-network modules."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from tensorforge.tensor import Tensor


class Parameter(Tensor):
    """A trainable Tensor registered automatically by a Module."""

    def __init__(
        self,
        data: Any,
        dtype: Any = None,
        requires_grad: bool = True,
        copy: bool = True,
    ) -> None:
        super().__init__(
            data,
            dtype=dtype,
            requires_grad=requires_grad,
            copy=copy,
        )


class Module:
    """Base class for neural-network layers and composed models."""

    def __init__(self) -> None:
        self._parameters: dict[str, Parameter] = {}
        self._modules: dict[str, Module] = {}
        self.training = True

    def __setattr__(self, name: str, value: Any) -> None:
        parameters = self.__dict__.get("_parameters")
        modules = self.__dict__.get("_modules")

        if parameters is not None:
            parameters.pop(name, None)
        if modules is not None:
            modules.pop(name, None)

        if isinstance(value, Parameter):
            if parameters is not None:
                parameters[name] = value
        elif isinstance(value, Module):
            if modules is not None:
                modules[name] = value

        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        parameters = self.__dict__.get("_parameters")
        modules = self.__dict__.get("_modules")

        if parameters is not None:
            parameters.pop(name, None)
        if modules is not None:
            modules.pop(name, None)

        object.__delattr__(self, name)

    def forward(self, *inputs: Any, **kwargs: Any) -> Any:
        """Define the computation performed by this module."""
        raise NotImplementedError(
            f"{type(self).__name__}.forward() must be implemented."
        )

    def __call__(self, *inputs: Any, **kwargs: Any) -> Any:
        return self.forward(*inputs, **kwargs)

    def named_parameters(
        self,
        prefix: str = "",
        recurse: bool = True,
        remove_duplicate: bool = True,
    ) -> Iterator[tuple[str, Parameter]]:
        """Yield registered parameters, optionally including child modules."""
        seen: set[int] = set()

        def visit(module: Module, module_prefix: str):
            for name, parameter in module._parameters.items():
                identity = id(parameter)
                if remove_duplicate and identity in seen:
                    continue
                seen.add(identity)
                full_name = f"{module_prefix}.{name}" if module_prefix else name
                yield full_name, parameter

            if recurse:
                for name, child in module._modules.items():
                    child_prefix = (
                        f"{module_prefix}.{name}" if module_prefix else name
                    )
                    yield from visit(child, child_prefix)

        yield from visit(self, prefix)

    def parameters(
        self,
        recurse: bool = True,
        remove_duplicate: bool = True,
    ) -> Iterator[Parameter]:
        """Yield registered parameters."""
        for _, parameter in self.named_parameters(
            recurse=recurse,
            remove_duplicate=remove_duplicate,
        ):
            yield parameter

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Reset gradients for all registered parameters."""
        for parameter in self.parameters():
            if set_to_none:
                parameter.grad = None
            elif parameter.grad is not None:
                parameter.grad._data.fill(0)

    def train(self, mode: bool = True) -> Module:
        """Set this module and all child modules to training or evaluation mode."""
        self.training = bool(mode)
        for child in self._modules.values():
            child.train(mode)
        return self

    def eval(self) -> Module:
        """Set this module and all child modules to evaluation mode."""
        return self.train(False)