import numpy as np
import pytest

from tensorforge import Tensor
from tensorforge.nn.embedding import TokenEmbedding


def test_embedding_output_shape_for_sequence():
    layer = TokenEmbedding(8, 4, seed=1)
    output = layer(Tensor([1, 3, 5]))

    assert output.shape == (3, 4)


def test_embedding_output_shape_for_batch():
    layer = TokenEmbedding(8, 4, seed=2)
    output = layer(Tensor([[1, 2], [3, 4]]))

    assert output.shape == (2, 2, 4)


def test_embedding_lookup_matches_weight_rows():
    layer = TokenEmbedding(6, 3, seed=3)
    token_ids = Tensor([2, 4, 1])

    output = layer(token_ids)

    np.testing.assert_allclose(
        output.numpy(),
        layer.weight.numpy()[[2, 4, 1]],
    )


def test_embedding_accumulates_gradients_for_repeated_tokens():
    layer = TokenEmbedding(5, 3, seed=4)
    token_ids = Tensor([[1, 2, 1], [3, 1, 2]])

    layer(token_ids).sum().backward()

    expected = np.zeros((5, 3))
    np.add.at(expected, [1, 2, 1, 3, 1, 2], np.ones((6, 3)))

    np.testing.assert_allclose(layer.weight.grad.numpy(), expected)


def test_embedding_is_registered_as_parameter():
    layer = TokenEmbedding(7, 4, seed=5)

    assert layer.weight.shape == (7, 4)
    assert layer.weight.requires_grad
    assert [name for name, _ in layer.named_parameters()] == ["weight"]


def test_embedding_rejects_non_tensor_input():
    layer = TokenEmbedding(5, 3)

    with pytest.raises(TypeError, match="token_ids must be a Tensor"):
        layer([1, 2, 3])


@pytest.mark.parametrize("values", [
    [[1.0, 2.0]],
    [[True, False]],
])
def test_embedding_rejects_non_integer_token_ids(values):
    layer = TokenEmbedding(5, 3)

    with pytest.raises(TypeError, match="integer"):
        layer(Tensor(values))


@pytest.mark.parametrize("values", [
    [-1, 2],
    [1, 5],
])
def test_embedding_rejects_out_of_range_token_ids(values):
    layer = TokenEmbedding(5, 3)

    with pytest.raises(ValueError, match="out-of-range"):
        layer(Tensor(values))


def test_embedding_rejects_empty_input():
    layer = TokenEmbedding(5, 3)

    with pytest.raises(ValueError, match="must not be empty"):
        layer(Tensor(np.empty((1, 0), dtype=np.int64)))


def test_embedding_rejects_scalar_and_three_dimensional_input():
    layer = TokenEmbedding(5, 3)

    with pytest.raises(ValueError, match="shape"):
        layer(Tensor(1))

    with pytest.raises(ValueError, match="shape"):
        layer(Tensor(np.zeros((1, 2, 3), dtype=np.int64)))


def test_embedding_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        TokenEmbedding(0, 3)

    with pytest.raises(ValueError):
        TokenEmbedding(5, -1)

    with pytest.raises(TypeError):
        TokenEmbedding(True, 3)


def test_embedding_supports_frozen_weights():
    layer = TokenEmbedding(5, 3)
    layer.weight.requires_grad = False

    output = layer(Tensor([1, 2]))

    assert not output.requires_grad
    assert output.shape == (2, 3)