import numpy as np
import pytest

from tensorforge import Tensor
from tensorforge.nn.attention import ScaledDotProductAttention


def test_attention_output_shape():
    query = Tensor(np.ones((2, 2, 4, 3)))
    key = Tensor(np.ones((2, 2, 4, 3)))
    value = Tensor(np.ones((2, 2, 4, 5)))

    output = ScaledDotProductAttention()(query, key, value)

    assert output.shape == (2, 2, 4, 5)


def test_attention_non_causal_matches_reference():
    rng = np.random.default_rng(10)
    q = rng.normal(size=(1, 2, 3, 4))
    k = rng.normal(size=(1, 2, 3, 4))
    v = rng.normal(size=(1, 2, 3, 5))

    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(4)
    scores -= scores.max(axis=-1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    expected = probabilities @ v

    output = ScaledDotProductAttention(causal=False)(
        Tensor(q), Tensor(k), Tensor(v)
    )

    np.testing.assert_allclose(output.numpy(), expected, rtol=1e-10, atol=1e-10)


def test_causal_attention_first_position_uses_only_first_value():
    q = Tensor(np.ones((1, 1, 3, 2)))
    k = Tensor(np.ones((1, 1, 3, 2)))
    v = Tensor([[[[2.0], [5.0], [9.0]]]])

    output = ScaledDotProductAttention()(q, k, v)

    np.testing.assert_allclose(output.numpy()[0, 0, 0, 0], 2.0)
    np.testing.assert_allclose(output.numpy()[0, 0, 1, 0], 3.5)
    np.testing.assert_allclose(output.numpy()[0, 0, 2, 0], 16.0 / 3.0)


def test_causal_attention_does_not_depend_on_future_values():
    q = Tensor(np.ones((1, 1, 3, 2)))
    k = Tensor(np.ones((1, 1, 3, 2)))
    first = Tensor([[[[1.0], [2.0], [3.0]]]])
    second = Tensor([[[[1.0], [2.0], [300.0]]]])

    attention = ScaledDotProductAttention()
    output_first = attention(q, k, first)
    output_second = attention(q, k, second)

    np.testing.assert_allclose(
        output_first.numpy()[:, :, :2],
        output_second.numpy()[:, :, :2],
    )


def test_attention_backpropagates_to_query_key_and_value():
    rng = np.random.default_rng(11)
    q = Tensor(rng.normal(size=(1, 1, 3, 2)), requires_grad=True)
    k = Tensor(rng.normal(size=(1, 1, 3, 2)), requires_grad=True)
    v = Tensor(rng.normal(size=(1, 1, 3, 2)), requires_grad=True)

    ScaledDotProductAttention()(q, k, v).sum().backward()

    assert q.grad is not None
    assert k.grad is not None
    assert v.grad is not None
    assert np.all(np.isfinite(q.grad.numpy()))
    assert np.all(np.isfinite(k.grad.numpy()))
    assert np.all(np.isfinite(v.grad.numpy()))


def test_attention_gradients_match_finite_differences():
    rng = np.random.default_rng(12)
    q_data = rng.normal(size=(1, 1, 2, 2))
    k_data = rng.normal(size=(1, 1, 2, 2))
    v_data = rng.normal(size=(1, 1, 2, 2))

    q = Tensor(q_data.copy(), requires_grad=True)
    k = Tensor(k_data.copy(), requires_grad=True)
    v = Tensor(v_data.copy(), requires_grad=True)

    ScaledDotProductAttention(causal=False)(q, k, v).sum().backward()

    epsilon = 1e-6
    for data, analytical, argument in (
        (q_data, q.grad.numpy(), 0),
        (k_data, k.grad.numpy(), 1),
        (v_data, v.grad.numpy(), 2),
    ):
        numerical = np.zeros_like(data)

        for index in np.ndindex(data.shape):
            plus = data.copy()
            minus = data.copy()
            plus[index] += epsilon
            minus[index] -= epsilon

            inputs = [q_data, k_data, v_data]
            inputs[argument] = plus
            positive = ScaledDotProductAttention(causal=False)(
                *(Tensor(item) for item in inputs)
            ).numpy().sum()

            inputs[argument] = minus
            negative = ScaledDotProductAttention(causal=False)(
                *(Tensor(item) for item in inputs)
            ).numpy().sum()

            numerical[index] = (positive - negative) / (2 * epsilon)

        np.testing.assert_allclose(
            analytical, numerical, rtol=2e-5, atol=2e-6
        )


def test_attention_supports_frozen_inputs():
    q = Tensor(np.ones((1, 1, 2, 2)))
    k = Tensor(np.ones((1, 1, 2, 2)))
    v = Tensor(np.ones((1, 1, 2, 2)), requires_grad=True)

    output = ScaledDotProductAttention()(q, k, v)

    assert output.requires_grad
    output.sum().backward()
    assert v.grad is not None


def test_attention_rejects_mismatched_dimensions():
    attention = ScaledDotProductAttention()

    with pytest.raises(ValueError, match="query and key feature"):
        attention(
            Tensor(np.ones((1, 1, 2, 3))),
            Tensor(np.ones((1, 1, 2, 4))),
            Tensor(np.ones((1, 1, 2, 4))),
        )


def test_attention_rejects_unequal_causal_sequence_lengths():
    attention = ScaledDotProductAttention()

    with pytest.raises(ValueError, match="equal"):
        attention(
            Tensor(np.ones((1, 1, 2, 3))),
            Tensor(np.ones((1, 1, 3, 3))),
            Tensor(np.ones((1, 1, 3, 4))),
        )


def test_attention_rejects_non_four_dimensional_input():
    attention = ScaledDotProductAttention()

    with pytest.raises(ValueError, match="shape"):
        attention(
            Tensor(np.ones((2, 3))),
            Tensor(np.ones((2, 3))),
            Tensor(np.ones((2, 3))),
        )


def test_attention_rejects_non_finite_values():
    attention = ScaledDotProductAttention()

    with pytest.raises(ValueError, match="finite"):
        attention(
            Tensor([[[[np.nan]]]]),
            Tensor([[[[1.0]]]]),
            Tensor([[[[1.0]]]]),
        )


def test_attention_rejects_empty_sequences():
    attention = ScaledDotProductAttention()

    with pytest.raises(ValueError, match="empty"):
        attention(
            Tensor(np.empty((1, 1, 0, 2))),
            Tensor(np.empty((1, 1, 0, 2))),
            Tensor(np.empty((1, 1, 0, 2))),
        )