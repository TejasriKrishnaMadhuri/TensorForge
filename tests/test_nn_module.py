import numpy as np
import pytest

from tensorforge import Tensor
from tensorforge.nn import Module, Parameter


class Scale(Module):
    def __init__(self):
        super().__init__()
        self.weight = Parameter([2.0, 3.0])

    def forward(self, value):
        return value * self.weight


class Network(Module):
    def __init__(self):
        super().__init__()
        self.first = Scale()
        self.second = Scale()

    def forward(self, value):
        return self.second(self.first(value))


def test_parameter_is_tensor_and_requires_grad_by_default():
    parameter = Parameter([1.0, 2.0])
    assert isinstance(parameter, Tensor)
    assert parameter.requires_grad
    np.testing.assert_allclose(parameter.numpy(), [1.0, 2.0])


def test_parameter_can_disable_gradient_tracking():
    assert not Parameter([1.0], requires_grad=False).requires_grad


def test_module_registers_direct_parameters_and_children():
    module = Network()
    assert [name for name, _ in module.named_parameters()] == [
        "first.weight", "second.weight"
    ]
    assert len(list(module.parameters())) == 2


def test_module_forward_call_and_gradient_flow():
    module = Scale()
    output = module(Tensor([4.0, 5.0]))
    output.sum().backward()
    np.testing.assert_allclose(output.numpy(), [8.0, 15.0])
    np.testing.assert_allclose(module.weight.grad.numpy(), [4.0, 5.0])


def test_shared_parameter_is_deduplicated_by_default():
    module = Module()
    shared = Parameter([1.0])
    module.left = shared
    module.right = shared
    assert len(list(module.parameters())) == 1
    assert len(list(module.parameters(remove_duplicate=False))) == 2


def test_parameter_replacement_updates_registration():
    module = Module()
    module.weight = Parameter([1.0])
    replacement = Parameter([2.0])
    module.weight = replacement
    assert list(module.parameters()) == [replacement]


def test_parameter_deletion_removes_registration():
    module = Module()
    module.weight = Parameter([1.0])
    del module.weight
    assert list(module.parameters()) == []


def test_zero_grad_supports_none_and_zero_modes():
    module = Scale()
    module.weight.grad = Tensor([4.0, 5.0])
    module.zero_grad()
    assert module.weight.grad is None

    module.weight.grad = Tensor([4.0, 5.0])
    module.zero_grad(set_to_none=False)
    np.testing.assert_allclose(module.weight.grad.numpy(), [0.0, 0.0])


def test_train_and_eval_propagate_to_child_modules():
    module = Network()
    assert module.training and module.first.training

    assert module.eval() is module
    assert not module.training
    assert not module.first.training
    assert not module.second.training

    module.train()
    assert module.training and module.first.training and module.second.training


def test_base_module_forward_raises_not_implemented():
    with pytest.raises(NotImplementedError, match="forward"):
        Module()(Tensor([1.0]))