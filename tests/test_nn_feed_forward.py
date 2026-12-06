import numpy as np
import pytest

from tensorforge import Tensor
from tensorforge.nn import GELU, FeedForward


def test_gelu_matches_tanh_approximation():
    data = np.array([-3.0, -1.0, 0.0, 0.5, 1.0, 3.0])
    coefficient = np.sqrt(2.0 / np.pi)
    inner = coefficient * (data + 0.044715 * data ** 3)
    expected = 0.5 * data * (1.0 + np.tanh(inner))

    output = GELU()(Tensor(data))

    np.testing.assert_allclose(
        output.numpy(), expected, rtol=1e-12, atol=1e-12
    )


def test_gelu_backpropagates_gradients():
    inputs = Tensor(
        np.array([-2.0, -0.5, 0.0, 0.5, 2.0]),
        requires_grad=True,
    )

    GELU()(inputs).sum().backward()

    assert inputs.grad is not None
    assert np.all(np.isfinite(inputs.grad.numpy()))


def test_gelu_gradient_matches_finite_differences():
    data = np.array([-1.3, -0.4, 0.2, 1.1])
    inputs = Tensor(data.copy(), requires_grad=True)

    GELU()(inputs).sum().backward()
    analytical = inputs.grad.numpy()

    epsilon = 1e-6
    numerical = np.zeros_like(data)

    for index in range(data.size):
        plus = data.copy()
        minus = data.copy()
        plus[index] += epsilon
        minus[index] -= epsilon

        positive = GELU()(Tensor(plus)).numpy().sum()
        negative = GELU()(Tensor(minus)).numpy().sum()

        numerical[index] = (positive - negative) / (2 * epsilon)

    np.testing.assert_allclose(
        analytical, numerical, rtol=2e-5, atol=2e-6
    )


def test_gelu_supports_multidimensional_inputs():
    inputs = Tensor(np.ones((2, 3, 4)))
    assert GELU()(inputs).shape == (2, 3, 4)


def test_gelu_rejects_non_tensor_input():
    with pytest.raises(TypeError):
        GELU()(np.ones(3))


def test_feed_forward_output_shape():
    layer = FeedForward(8, 16, seed=10)
    output = layer(Tensor(np.ones((2, 4, 8))))

    assert output.shape == (2, 4, 8)


def test_feed_forward_supports_arbitrary_leading_dimensions():
    layer = FeedForward(8, 16, seed=11)
    output = layer(Tensor(np.ones((2, 3, 5, 8))))

    assert output.shape == (2, 3, 5, 8)


def test_feed_forward_registers_all_parameters():
    layer = FeedForward(8, 16, seed=12)
    names = [name for name, _ in layer.named_parameters()]

    assert names == [
        "linear1.weight",
        "linear1.bias",
        "linear2.weight",
        "linear2.bias",
    ]


def test_feed_forward_backpropagates_to_input_and_parameters():
    rng = np.random.default_rng(30)
    layer = FeedForward(8, 16, seed=13)
    inputs = Tensor(
        rng.normal(size=(2, 3, 8)),
        requires_grad=True,
    )

    layer(inputs).sum().backward()

    assert inputs.grad is not None
    assert np.all(np.isfinite(inputs.grad.numpy()))

    for parameter in layer.parameters():
        assert parameter.grad is not None
        assert np.all(np.isfinite(parameter.grad.numpy()))


def test_feed_forward_rejects_wrong_embedding_dimension():
    layer = FeedForward(8, 16)

    with pytest.raises(ValueError, match="final input dimension"):
        layer(Tensor(np.ones((2, 3, 6))))


def test_feed_forward_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        FeedForward(0, 16)

    with pytest.raises(ValueError):
        FeedForward(8, -1)

    with pytest.raises(ValueError):
        FeedForward(True, 16)


def test_feed_forward_rejects_invalid_seed():
    with pytest.raises(TypeError):
        FeedForward(8, 16, seed=True)


def test_feed_forward_deterministic_initialization():
    first = FeedForward(8, 16, seed=42)
    second = FeedForward(8, 16, seed=42)

    for left, right in zip(first.parameters(), second.parameters()):
        np.testing.assert_array_equal(left.numpy(), right.numpy())