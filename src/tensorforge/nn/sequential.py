"""Sequential neural-network module composition."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from tensorforge.nn.modules import Module


class Sequential(Module):
    """Apply a sequence of registered modules in order."""

    def __init__(self, *modules: Module) -> None:
        super().__init__()

        if len(modules) == 1 and not isinstance(modules[0], Module):
            candidate = modules[0]
            if isinstance(candidate, Iterable):
                modules = tuple(candidate)

        for index, module in enumerate(modules):
            if not isinstance(module, Module):
                raise TypeError(
                    f"Sequential item {index} must be a Module, "
                    f"got {type(module).__name__}."
                )

            setattr(self, str(index), module)

    def forward(self, inputs: Any) -> Any:
        """Pass inputs through each child module in registration order."""
        output = inputs

        for module in self._modules.values():
            output = module(output)

        return output

    def __len__(self) -> int:
        return len(self._modules)

    def __getitem__(self, index: int | slice) -> Module | Sequential:
        modules = list(self._modules.values())

        if isinstance(index, slice):
            return Sequential(*modules[index])

        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("Sequential indices must be integers or slices.")

        try:
            return modules[index]
        except IndexError:
            raise IndexError("Sequential index out of range.") from None

    def __iter__(self):
        return iter(self._modules.values())