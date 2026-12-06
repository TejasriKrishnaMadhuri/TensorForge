import numpy as np
import pytest

from tensorforge import Tensor
from tensorforge.nn import ReLU, Sigmoid, Tanh


@pytest.mark.parametrize(
    "activation, expected",
    [
        (ReLU(), [0.0, 0.0, 0.0, 2.0, 4.0]),
        (
            Sigmoid(),
            [
                1.0 / (1.0 + np.exp(2.0)),
                1.0 / (1.0 + np.exp(1.0)),
                0.5,
                1.0 / (1.0 + np.exp(-2.0)),
                1.0 / (1.0 + np.exp(-4.0)),
            ],
        ),
        (Tanh(), np.tanh([-2.0, -1.0, 0.0, 2.0, 4.0])),
    ],
)
def test_activation_forward_values(activation, expected):
    inputs = Tensor([-2.0, -1.0, 0.0, 2.0, 4.0])
    output = activation(inputs)

    np.testing.assert_allclose(output.numpy(), expected)


@pytest.mark.parametrize(
    "activation, derivative",
    [
        (ReLU(), [0.0, 0.0, 0.0, 1.0, 1.0]),
        (
            Sigmoid(),
            lambda y: y * (1.0 - y),
        ),
        (
            Tanh(),
            lambda y: 1.0 - y**2,
        ),
    ],
)
def test_activation_backward(activation, derivative):
    inputs = Tensor([-2.0, -1.0, 0.0, 2.0, 4.0], requires_grad=True)
    output = activation(inputs)
    output.sum().backward()

    expected = (
        derivative(output.numpy())
        if callable(derivative)
        else derivative
    )

    np.testing.assert_allclose(inputs.grad.numpy(), expected)


def test_relu_zero_derivative_at_zero():
    inputs = Tensor([-1.0, 0.0, 1.0], requires_grad=True)

    ReLU()(inputs).sum().backward()

    np.testing.assert_array_equal(
        inputs.grad.numpy(), [0.0, 0.0, 1.0]
    )


def test_sigmoid_is_stable_for_extreme_inputs():
    inputs = Tensor([-1000.0, 0.0, 1000.0], requires_grad=True)
    output = Sigmoid()(inputs)

    assert np.all(np.isfinite(output.numpy()))
    np.testing.assert_allclose(
        output.numpy(), [0.0, 0.5, 1.0], atol=1e-15
    )

    output.sum().backward()
    assert np.all(np.isfinite(inputs.grad.numpy()))


def test_tanh_saturates_for_extreme_inputs():
    inputs = Tensor([-1000.0, 0.0, 1000.0], requires_grad=True)
    output = Tanh()(inputs)

    np.testing.assert_allclose(
        output.numpy(), [-1.0, 0.0, 1.0]
    )

    output.sum().backward()
    assert np.all(np.isfinite(inputs.grad.numpy()))


@pytest.mark.parametrize("activation", [ReLU(), Sigmoid(), Tanh()])
def test_activation_supports_multidimensional_inputs(activation):
    inputs = Tensor(np.ones((2, 3, 4)), requires_grad=True)
    output = activation(inputs)

    assert output.shape == (2, 3, 4)

    output.sum().backward()
    assert inputs.grad.shape == inputs.shape


@pytest.mark.parametrize("activation", [ReLU(), Sigmoid(), Tanh()])
def test_activation_rejects_non_tensor_input(activation):
    with pytest.raises(TypeError, match="Tensor"):
        activation([[1.0, 2.0]])


@pytest.mark.parametrize("activation", [ReLU(), Sigmoid(), Tanh()])
def test_activation_preserves_gradient_accumulation(activation):
    inputs = Tensor([1.0, 2.0], requires_grad=True)

    activation(inputs).sum().backward()
    first_gradient = inputs.grad.numpy().copy()

    activation(inputs).sum().backward()

    np.testing.assert_allclose(
        inputs.grad.numpy(), 2.0 * first_gradient
    )


def test_activation_without_grad_tracking():
    inputs = Tensor([1.0, 2.0])
    output = ReLU()(inputs)

    assert not output.requires_grad
    assert output._parents == ()