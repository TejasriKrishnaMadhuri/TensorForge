import numpy as np
import pytest

from tensorforge import Tensor
from tensorforge.nn.language_model import TransformerLanguageModel


def make_model(seed=1, num_layers=2):
    return TransformerLanguageModel(
        vocab_size=16,
        embedding_dim=8,
        num_heads=2,
        num_layers=num_layers,
        max_length=8,
        feedforward_dim=16,
        seed=seed,
    )


def test_language_model_logits_shape():
    model = make_model()
    tokens = Tensor(np.array([[1, 2, 3, 4], [4, 3, 2, 1]]))

    assert model(tokens).shape == (2, 4, 16)


def test_language_model_supports_single_token_sequence():
    model = make_model()
    tokens = Tensor(np.array([[3]]))

    assert model(tokens).shape == (1, 1, 16)


def test_language_model_registers_all_parameters():
    model = make_model()
    names = [name for name, _ in model.named_parameters()]

    assert names
    assert len(names) == len(set(names))
    assert any(name.startswith("token_embedding.") for name in names)
    assert any(name.startswith("block_0.") for name in names)
    assert any(name.startswith("block_1.") for name in names)
    assert any(name.startswith("final_norm.") for name in names)
    assert any(name.startswith("output_projection.") for name in names)


def test_language_model_backpropagates_to_all_parameters():
    model = make_model()
    tokens = Tensor(np.array([[1, 2, 3], [4, 5, 6]]))

    model(tokens).sum().backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert np.all(np.isfinite(parameter.grad.numpy()))


def test_language_model_is_causal():
    model = make_model()
    first = np.array([[1, 2, 3, 4]])
    second = np.array([[1, 2, 9, 10]])

    first_logits = model(Tensor(first)).numpy()
    second_logits = model(Tensor(second)).numpy()

    np.testing.assert_allclose(
        first_logits[:, :2],
        second_logits[:, :2],
        rtol=1e-10,
        atol=1e-10,
    )


def test_language_model_deterministic_initialization():
    first = make_model(seed=42)
    second = make_model(seed=42)

    for left, right in zip(first.parameters(), second.parameters()):
        np.testing.assert_array_equal(left.numpy(), right.numpy())


def test_language_model_different_layer_counts():
    model = make_model(num_layers=1)
    tokens = Tensor(np.array([[1, 2, 3]]))

    assert model(tokens).shape == (1, 3, 16)
    assert any(name.startswith("block_0.") for name, _ in model.named_parameters())
    assert not any(name.startswith("block_1.") for name, _ in model.named_parameters())


def test_language_model_rejects_wrong_input_rank():
    model = make_model()

    with pytest.raises(ValueError, match="shape"):
        model(Tensor(np.array([1, 2, 3])))


def test_language_model_rejects_empty_batch():
    model = make_model()

    with pytest.raises(ValueError, match="non-empty"):
        model(Tensor(np.empty((0, 3), dtype=np.int64)))


def test_language_model_rejects_empty_sequence():
    model = make_model()

    with pytest.raises(ValueError, match="non-empty"):
        model(Tensor(np.empty((1, 0), dtype=np.int64)))


def test_language_model_rejects_sequence_over_max_length():
    model = make_model()
    tokens = Tensor(np.ones((1, 9), dtype=np.int64))

    with pytest.raises(ValueError, match="max_length"):
        model(tokens)


def test_language_model_rejects_non_integer_token_ids():
    model = make_model()
    tokens = Tensor(np.array([[1.0, 2.0, 3.0]]))

    with pytest.raises(TypeError, match="integer"):
        model(tokens)


def test_language_model_rejects_out_of_range_token_ids():
    model = make_model()
    tokens = Tensor(np.array([[1, 16, 3]]))

    with pytest.raises(ValueError, match="out-of-range"):
        model(tokens)


def test_language_model_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        TransformerLanguageModel(0, 8, 2, 1)

    with pytest.raises(ValueError):
        TransformerLanguageModel(16, 8, 2, 0)

    with pytest.raises(ValueError):
        TransformerLanguageModel(16, 7, 2, 1)

    with pytest.raises(ValueError):
        TransformerLanguageModel(16, 8, 2, 1, max_length=0)


def test_language_model_rejects_invalid_seed():
    with pytest.raises(TypeError):
        TransformerLanguageModel(16, 8, 2, 1, seed=True)