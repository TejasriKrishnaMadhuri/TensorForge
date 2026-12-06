import numpy as np
import pytest

from tensorforge import Tensor
from tensorforge.nn import (
    Linear,
    Module,
    ReLU,
    Sequential,
    Sigmoid,
    Tanh,
)


def test_sequential_applies_modules_in_order():
    model = Sequential(ReLU(), Sigmoid())
    inputs = Tensor([-2.0, 0.0, 2.0])

    output = model(inputs)

    np.testing.assert_allclose(
        output.numpy(),
        [0.5, 0.5, 1.0 / (1.0 + np.exp(-2.0))],
    )


def test_sequential_registers_child_modules():
    first = Linear(3, 4, seed=1)
    second = Linear(4, 2, seed=2)
    model = Sequential(first, ReLU(), second)

    assert len(model) == 3
    assert model[0] is first
    assert model[2] is second
    assert list(model._modules.keys()) == ["0", "1", "2"]


def test_sequential_discovers_nested_parameters():
    model = Sequential(Linear(3, 4), ReLU(), Linear(4, 2))

    parameters = list(model.parameters())

    assert len(parameters) == 4
    assert [name for name, _ in model.named_parameters()] == [
        "0.weight",
        "0.bias",
        "2.weight",
        "2.bias",
    ]


def test_sequential_backpropagates_through_all_layers():
    first = Linear(3, 4, seed=3)
    second = Linear(4, 2, seed=4)
    model = Sequential(first, ReLU(), second)

    inputs = Tensor([[1.0, 2.0, 3.0]], requires_grad=True)
    model(inputs).sum().backward()

    assert inputs.grad is not None

    for parameter in model.parameters():
        assert parameter.grad is not None


def test_sequential_propagates_train_and_eval_modes():
    model = Sequential(Linear(3, 4), Sequential(ReLU(), Tanh()))

    model.eval()
    assert not model.training
    assert not model[0].training
    assert not model[1].training
    assert not model[1][0].training

    model.train()
    assert model.training
    assert model[0].training
    assert model[1][0].training


def test_sequential_supports_iteration_and_negative_index():
    first = ReLU()
    second = Tanh()
    model = Sequential(first, second)

    assert list(model) == [first, second]
    assert model[-1] is second


def test_sequential_slice_returns_sequential():
    model = Sequential(ReLU(), Sigmoid(), Tanh())

    subset = model[1:]

    assert isinstance(subset, Sequential)
    assert len(subset) == 2
    assert isinstance(subset[0], Sigmoid)
    assert isinstance(subset[1], Tanh)


def test_sequential_accepts_iterable_of_modules():
    layers = [ReLU(), Tanh()]
    model = Sequential(layers)

    assert len(model) == 2
    assert list(model) == layers


def test_sequential_rejects_non_module_items():
    with pytest.raises(TypeError, match="must be a Module"):
        Sequential(ReLU(), "not a module")


def test_sequential_rejects_invalid_index_type():
    model = Sequential(ReLU())

    with pytest.raises(TypeError, match="indices"):
        model["0"]


def test_sequential_rejects_out_of_range_index():
    model = Sequential(ReLU())

    with pytest.raises(IndexError, match="out of range"):
        model[5]


def test_empty_sequential_returns_input_unchanged():
    model = Sequential()
    inputs = Tensor([1.0, 2.0])

    assert model(inputs) is inputs
    assert len(model) == 0


def test_sequential_zero_grad_reaches_nested_parameters():
    model = Sequential(Linear(2, 2, seed=5))
    inputs = Tensor([[1.0, 2.0]])

    model(inputs).sum().backward()
    model.zero_grad()

    for parameter in model.parameters():
        assert parameter.grad is None