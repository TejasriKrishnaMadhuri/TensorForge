import numpy as np
import pytest

from tensorforge import Tensor
from tensorforge.nn.layer_norm import LayerNorm


def test_layer_norm_output_shape():
    layer = LayerNorm(4)
    output = layer(Tensor(np.ones((2, 3, 4))))

    assert output.shape == (2, 3, 4)


def test_layer_norm_matches_numpy_reference():
    rng = np.random.default_rng(20)
    data = rng.normal(size=(2, 3, 4))
    layer = LayerNorm(4, eps=1e-5)

    output = layer(Tensor(data)).numpy()

    mean = data.mean(axis=-1, keepdims=True)
    variance = data.var(axis=-1, keepdims=True)
    expected = (data - mean) / np.sqrt(variance + 1e-5)

    np.testing.assert_allclose(output, expected, rtol=1e-10, atol=1e-10)


def test_layer_norm_normalizes_each_feature_vector():
    data = np.array([
        [[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]]
    ])
    output = LayerNorm(4)(Tensor(data)).numpy()

    np.testing.assert_allclose(output.mean(axis=-1), 0.0, atol=1e-10)
    np.testing.assert_allclose(
        output.var(axis=-1),
        1.0,
        atol=1e-4,
    )


def test_layer_norm_registers_trainable_parameters():
    layer = LayerNorm(5)
    parameters = dict(layer.named_parameters())

    assert set(parameters) == {"weight", "bias"}
    np.testing.assert_array_equal(parameters["weight"].numpy(), np.ones(5))
    np.testing.assert_array_equal(parameters["bias"].numpy(), np.zeros(5))


def test_layer_norm_backpropagates_to_input_and_parameters():
    rng = np.random.default_rng(21)
    layer = LayerNorm(4)
    inputs = Tensor(rng.normal(size=(2, 3, 4)), requires_grad=True)

    layer(inputs).sum().backward()

    assert inputs.grad is not None
    assert layer.weight.grad is not None
    assert layer.bias.grad is not None

    for gradient in (
        inputs.grad,
        layer.weight.grad,
        layer.bias.grad,
    ):
        assert np.all(np.isfinite(gradient.numpy()))


def test_layer_norm_supports_arbitrary_leading_dimensions():
    layer = LayerNorm(4)
    output = layer(Tensor(np.ones((2, 3, 5, 4))))

    assert output.shape == (2, 3, 5, 4)


def test_layer_norm_rejects_wrong_feature_dimension():
    layer = LayerNorm(4)

    with pytest.raises(ValueError, match="final input dimension"):
        layer(Tensor(np.ones((2, 3, 5))))


def test_layer_norm_rejects_scalar_input():
    layer = LayerNorm(4)

    with pytest.raises(ValueError, match="final input dimension"):
        layer(Tensor(2.0))


def test_layer_norm_rejects_non_finite_inputs():
    layer = LayerNorm(2)

    with pytest.raises(ValueError, match="finite"):
        layer(Tensor([[1.0, np.nan]]))


def test_layer_norm_rejects_invalid_embedding_dimension():
    with pytest.raises(ValueError):
        LayerNorm(0)

    with pytest.raises(ValueError):
        LayerNorm(True)


def test_layer_norm_rejects_invalid_epsilon():
    for eps in (0, -1, float("inf"), float("nan"), True):
        with pytest.raises(ValueError):
            LayerNorm(4, eps=eps)


def test_layer_norm_custom_epsilon():
    data = np.array([[1.0, 2.0, 3.0, 4.0]])
    eps = 1e-3

    output = LayerNorm(4, eps=eps)(Tensor(data)).numpy()
    mean = data.mean(axis=-1, keepdims=True)
    variance = data.var(axis=-1, keepdims=True)
    expected = (data - mean) / np.sqrt(variance + eps)

    np.testing.assert_allclose(output, expected, rtol=1e-10, atol=1e-10)