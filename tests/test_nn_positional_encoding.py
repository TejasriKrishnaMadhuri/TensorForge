import numpy as np
import pytest

from tensorforge import Tensor
from tensorforge.nn.positional_encoding import PositionalEncoding


def test_positional_encoding_preserves_sequence_shape():
    layer = PositionalEncoding(6, max_length=10)
    output = layer(Tensor(np.zeros((4, 6))))

    assert output.shape == (4, 6)


def test_positional_encoding_supports_batched_sequences():
    layer = PositionalEncoding(6, max_length=10)
    output = layer(Tensor(np.zeros((2, 4, 6))))

    assert output.shape == (2, 4, 6)


def test_first_position_has_expected_sinusoidal_values():
    layer = PositionalEncoding(4, max_length=5)
    output = layer(Tensor(np.zeros((1, 4))))

    np.testing.assert_allclose(
        output.numpy()[0],
        [0.0, 1.0, 0.0, 1.0],
        atol=1e-12,
    )


def test_position_encoding_is_deterministic():
    layer = PositionalEncoding(8, max_length=5)
    inputs = Tensor(np.zeros((5, 8)))

    np.testing.assert_array_equal(layer(inputs).numpy(), layer(inputs).numpy())


def test_positions_differ_between_sequence_locations():
    layer = PositionalEncoding(8, max_length=5)
    output = layer(Tensor(np.zeros((5, 8))))

    assert not np.allclose(output.numpy()[0], output.numpy()[1])


def test_positional_encoding_backpropagates_to_inputs():
    layer = PositionalEncoding(4, max_length=5)
    inputs = Tensor(np.ones((2, 4)), requires_grad=True)

    layer(inputs).sum().backward()

    np.testing.assert_allclose(inputs.grad.numpy(), np.ones((2, 4)))


def test_positional_encoding_adds_same_positions_to_each_batch():
    layer = PositionalEncoding(4, max_length=5)
    inputs = Tensor(np.zeros((3, 2, 4)))
    output = layer(inputs).numpy()

    np.testing.assert_allclose(output[0], output[1])
    np.testing.assert_allclose(output[1], output[2])


def test_positional_encoding_rejects_wrong_feature_dimension():
    layer = PositionalEncoding(4)

    with pytest.raises(ValueError, match="dimension"):
        layer(Tensor(np.zeros((2, 5))))


def test_positional_encoding_rejects_excessive_sequence_length():
    layer = PositionalEncoding(4, max_length=2)

    with pytest.raises(ValueError, match="max_length"):
        layer(Tensor(np.zeros((3, 4))))


def test_positional_encoding_rejects_empty_sequence():
    layer = PositionalEncoding(4)

    with pytest.raises(ValueError, match="empty"):
        layer(Tensor(np.zeros((0, 4))))


def test_positional_encoding_rejects_invalid_input_rank():
    layer = PositionalEncoding(4)

    with pytest.raises(ValueError, match="shape"):
        layer(Tensor([1.0, 2.0, 3.0, 4.0]))


def test_positional_encoding_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        PositionalEncoding(0)

    with pytest.raises(ValueError):
        PositionalEncoding(4, max_length=0)

    with pytest.raises(TypeError):
        PositionalEncoding(True)