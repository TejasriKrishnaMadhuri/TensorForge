import numpy as np
import pytest

from tensorforge import Tensor
from tensorforge.nn.transformer_block import TransformerDecoderBlock


def test_decoder_block_output_shape():
    block = TransformerDecoderBlock(8, 2, 16, seed=1)
    output = block(Tensor(np.ones((2, 4, 8))))

    assert output.shape == (2, 4, 8)


def test_decoder_block_preserves_input_shape():
    block = TransformerDecoderBlock(12, 3, 24, seed=2)
    inputs = Tensor(np.ones((3, 5, 12)))

    assert block(inputs).shape == inputs.shape


def test_decoder_block_registers_all_parameters():
    block = TransformerDecoderBlock(8, 2, 16, seed=3)
    names = [name for name, _ in block.named_parameters()]

    assert len(names) == 16
    assert len(names) == len(set(names))
    assert any(name.startswith("norm1.") for name in names)
    assert any(name.startswith("attention.") for name in names)
    assert any(name.startswith("norm2.") for name in names)
    assert any(name.startswith("feed_forward.") for name in names)


def test_decoder_block_backpropagates_to_input_and_parameters():
    rng = np.random.default_rng(40)
    block = TransformerDecoderBlock(8, 2, 16, seed=4)
    inputs = Tensor(
        rng.normal(size=(2, 3, 8)),
        requires_grad=True,
    )

    block(inputs).sum().backward()

    assert inputs.grad is not None
    assert np.all(np.isfinite(inputs.grad.numpy()))

    for parameter in block.parameters():
        assert parameter.grad is not None
        assert np.all(np.isfinite(parameter.grad.numpy()))


def test_decoder_block_is_causal():
    block = TransformerDecoderBlock(8, 2, 16, seed=5)
    first = np.ones((1, 3, 8))
    second = first.copy()
    second[:, 2, :] = 100.0

    output_first = block(Tensor(first)).numpy()
    output_second = block(Tensor(second)).numpy()

    np.testing.assert_allclose(
        output_first[:, :2],
        output_second[:, :2],
        rtol=1e-10,
        atol=1e-10,
    )


def test_decoder_block_supports_different_batch_sizes():
    block = TransformerDecoderBlock(8, 2, 16, seed=6)

    assert block(Tensor(np.ones((1, 3, 8)))).shape == (1, 3, 8)
    assert block(Tensor(np.ones((4, 3, 8)))).shape == (4, 3, 8)


def test_decoder_block_rejects_wrong_embedding_dimension():
    block = TransformerDecoderBlock(8, 2, 16)

    with pytest.raises(ValueError, match="embedding dimension"):
        block(Tensor(np.ones((2, 3, 6))))


def test_decoder_block_rejects_invalid_input_rank():
    block = TransformerDecoderBlock(8, 2, 16)

    with pytest.raises(ValueError, match="shape"):
        block(Tensor(np.ones((3, 8))))


def test_decoder_block_rejects_empty_dimensions():
    block = TransformerDecoderBlock(8, 2, 16)

    with pytest.raises(ValueError, match="non-empty"):
        block(Tensor(np.empty((1, 0, 8))))


def test_decoder_block_rejects_non_finite_inputs():
    block = TransformerDecoderBlock(8, 2, 16)
    data = np.ones((1, 2, 8))
    data[0, 0, 0] = np.nan

    with pytest.raises(ValueError, match="finite"):
        block(Tensor(data))


def test_decoder_block_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        TransformerDecoderBlock(0, 2, 16)

    with pytest.raises(ValueError):
        TransformerDecoderBlock(8, 0, 16)

    with pytest.raises(ValueError):
        TransformerDecoderBlock(8, 2, 0)

    with pytest.raises(ValueError, match="divisible"):
        TransformerDecoderBlock(7, 2, 16)


def test_decoder_block_rejects_invalid_seed():
    with pytest.raises(TypeError):
        TransformerDecoderBlock(8, 2, 16, seed=True)


def test_decoder_block_deterministic_initialization():
    first = TransformerDecoderBlock(8, 2, 16, seed=42)
    second = TransformerDecoderBlock(8, 2, 16, seed=42)

    for left, right in zip(first.parameters(), second.parameters()):
        np.testing.assert_array_equal(left.numpy(), right.numpy())