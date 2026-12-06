import numpy as np
import pytest

from tensorforge import Tensor
from tensorforge.nn import Linear, Parameter


def test_linear_parameter_shapes_and_registration():
    layer = Linear(3, 4, seed=7)

    assert isinstance(layer.weight, Parameter)
    assert isinstance(layer.bias, Parameter)
    assert layer.weight.shape == (4, 3)
    assert layer.bias.shape == (4,)
    assert [name for name, _ in layer.named_parameters()] == [
        "weight", "bias"
    ]


def test_linear_forward_for_vector_input():
    layer = Linear(3, 2, seed=11)
    inputs = Tensor([1.0, 2.0, 3.0])

    output = layer(inputs)
    expected = inputs.numpy() @ layer.weight.numpy().T + layer.bias.numpy()

    assert output.shape == (2,)
    np.testing.assert_allclose(output.numpy(), expected)


def test_linear_forward_for_batch_input():
    layer = Linear(3, 2, seed=12)
    inputs = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    output = layer(inputs)
    expected = inputs.numpy() @ layer.weight.numpy().T + layer.bias.numpy()

    assert output.shape == (2, 2)
    np.testing.assert_allclose(output.numpy(), expected)


def test_linear_forward_supports_multiple_leading_dimensions():
    layer = Linear(3, 5, seed=13)
    inputs = Tensor(np.ones((2, 4, 3)))

    assert layer(inputs).shape == (2, 4, 5)


def test_linear_without_bias():
    layer = Linear(3, 2, bias=False, seed=14)

    assert layer.bias is None
    assert [name for name, _ in layer.named_parameters()] == ["weight"]

    inputs = Tensor([[1.0, 2.0, 3.0]])
    expected = inputs.numpy() @ layer.weight.numpy().T
    np.testing.assert_allclose(layer(inputs).numpy(), expected)


def test_linear_backpropagates_to_input_weight_and_bias():
    layer = Linear(2, 3, seed=15)
    inputs = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)

    layer(inputs).sum().backward()

    assert inputs.grad is not None
    assert layer.weight.grad is not None
    assert layer.bias.grad is not None

    np.testing.assert_allclose(
        inputs.grad.numpy(),
        np.ones((2, 3)) @ layer.weight.numpy(),
    )
    np.testing.assert_allclose(
        layer.weight.grad.numpy(),
        np.ones((2, 3)).T @ inputs.numpy(),
    )
    np.testing.assert_allclose(layer.bias.grad.numpy(), [2.0, 2.0, 2.0])


def test_linear_rejects_invalid_feature_sizes():
    for invalid in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            Linear(invalid, 2)

        with pytest.raises(ValueError):
            Linear(2, invalid)


def test_linear_rejects_non_tensor_input():
    layer = Linear(2, 3)

    with pytest.raises(TypeError, match="Tensor"):
        layer([[1.0, 2.0]])


def test_linear_rejects_wrong_input_feature_dimension():
    layer = Linear(3, 2)

    with pytest.raises(ValueError, match="final dimension"):
        layer(Tensor([[1.0, 2.0]]))


def test_linear_initialization_is_reproducible_and_bounded():
    first = Linear(8, 6, seed=42)
    second = Linear(8, 6, seed=42)

    np.testing.assert_array_equal(first.weight.numpy(), second.weight.numpy())

    limit = np.sqrt(6.0 / 14.0)
    assert np.all(first.weight.numpy() >= -limit)
    assert np.all(first.weight.numpy() <= limit)