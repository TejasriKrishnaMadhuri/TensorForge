import numpy as np
import pytest

from tensorforge import Tensor
from tensorforge.nn.multi_head_attention import MultiHeadAttention


def test_multi_head_attention_output_shape():
    layer = MultiHeadAttention(8, 2, seed=1)
    output = layer(Tensor(np.ones((2, 4, 8))))

    assert output.shape == (2, 4, 8)


def test_multi_head_attention_registers_all_projection_parameters():
    layer = MultiHeadAttention(8, 2, seed=2)
    names = [name for name, _ in layer.named_parameters()]

    assert names == [
        "query_projection.weight",
        "query_projection.bias",
        "key_projection.weight",
        "key_projection.bias",
        "value_projection.weight",
        "value_projection.bias",
        "output_projection.weight",
        "output_projection.bias",
    ]


def test_multi_head_attention_backpropagates_to_input_and_parameters():
    layer = MultiHeadAttention(8, 2, seed=3)
    inputs = Tensor(np.ones((2, 3, 8)), requires_grad=True)

    layer(inputs).sum().backward()

    assert inputs.grad is not None
    assert np.all(np.isfinite(inputs.grad.numpy()))

    for parameter in layer.parameters():
        assert parameter.grad is not None
        assert np.all(np.isfinite(parameter.grad.numpy()))


def test_multi_head_attention_causal_output_is_independent_of_future_tokens():
    layer = MultiHeadAttention(8, 2, seed=4)
    first = np.ones((1, 3, 8))
    second = first.copy()
    second[:, 2, :] = 100.0

    output_first = layer(Tensor(first)).numpy()
    output_second = layer(Tensor(second)).numpy()

    np.testing.assert_allclose(
        output_first[:, :2],
        output_second[:, :2],
        rtol=1e-10,
        atol=1e-10,
    )


def test_multi_head_attention_supports_non_causal_mode():
    layer = MultiHeadAttention(8, 2, causal=False, seed=5)
    output = layer(Tensor(np.ones((1, 3, 8))))

    assert output.shape == (1, 3, 8)


def test_multi_head_attention_rejects_wrong_embedding_dimension():
    layer = MultiHeadAttention(8, 2)

    with pytest.raises(ValueError, match="embedding dimension"):
        layer(Tensor(np.ones((1, 3, 6))))


def test_multi_head_attention_rejects_non_three_dimensional_input():
    layer = MultiHeadAttention(8, 2)

    with pytest.raises(ValueError, match="shape"):
        layer(Tensor(np.ones((3, 8))))


def test_multi_head_attention_rejects_non_divisible_dimensions():
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadAttention(7, 2)


def test_multi_head_attention_rejects_invalid_head_count():
    with pytest.raises(ValueError):
        MultiHeadAttention(8, 0)

    with pytest.raises(TypeError):
        MultiHeadAttention(8, True)


def test_multi_head_attention_rejects_empty_batch_or_sequence():
    layer = MultiHeadAttention(8, 2)

    with pytest.raises(ValueError, match="non-empty"):
        layer(Tensor(np.empty((1, 0, 8))))

    with pytest.raises(ValueError, match="non-empty"):
        layer(Tensor(np.empty((0, 3, 8))))