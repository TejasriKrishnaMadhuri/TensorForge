# TensorForge Transformer Implementation

## Overview

TensorForge includes a decoder-only Transformer language model implemented using its own Tensor, automatic differentiation, neural-network modules, and optimizer infrastructure.

The implementation demonstrates causal self-attention, multi-head attention, sinusoidal positional encoding, residual connections, normalization, GELU feed-forward networks, and next-token prediction.

The implementation is designed for educational use and small CPU experiments.

## Architecture

The language model follows this sequence:

1. TokenEmbedding converts integer token IDs into trainable vectors.
2. PositionalEncoding adds fixed sinusoidal position information.
3. TransformerDecoderBlock processes the sequence through causal self-attention and a feed-forward network.
4. Final LayerNorm normalizes the hidden representation.
5. A Linear projection produces vocabulary logits.

The decoder block uses a pre-normalization residual architecture:

    attended = inputs + attention(norm1(inputs))
    output = attended + feed_forward(norm2(attended))

Multiple decoder blocks can be stacked.

## Components

### TokenEmbedding

`TokenEmbedding(vocab_size, embedding_dim, seed=None)`

Maps token IDs to trainable embedding vectors.

- Accepts token ID tensors shaped `(sequence,)` or `(batch, sequence)`.
- Stores a trainable embedding matrix.
- Accumulates gradients correctly when token IDs repeat.

### PositionalEncoding

`PositionalEncoding(embedding_dim, max_length=512)`

Adds fixed sinusoidal positional information to token embeddings.

- Supports two-dimensional and three-dimensional input tensors.
- Supports odd embedding dimensions.
- Does not introduce trainable parameters.

### ScaledDotProductAttention

`ScaledDotProductAttention(causal=True)`

Computes scaled dot-product attention:

    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V

For causal attention, future positions are masked before softmax so that a token cannot attend to later tokens.

Inputs use the shape:

    (batch, heads, sequence, head_dimension)

The attention operation implements its own analytical backward pass.

### MultiHeadAttention

`MultiHeadAttention(embedding_dim, num_heads, causal=True, seed=None)`

Projects inputs into query, key, and value representations, splits them into attention heads, applies scaled dot-product attention, merges the heads, and applies an output projection.

The embedding dimension must be divisible by the number of heads.

Input and output shape:

    (batch, sequence, embedding_dim)

### LayerNorm

`LayerNorm(embedding_dim, eps=1e-5)`

Normalizes the final feature dimension and applies trainable scale and bias parameters.

### FeedForward

`FeedForward(embedding_dim, hidden_dim, seed=None)`

Applies two linear transformations with GELU activation between them:

    Linear -> GELU -> Linear

It supports inputs with arbitrary leading dimensions.

### TransformerDecoderBlock

`TransformerDecoderBlock(embedding_dim, num_heads, feedforward_dim, seed=None)`

Combines:

- Pre-normalized causal multi-head self-attention.
- An attention residual connection.
- Pre-normalized GELU feed-forward processing.
- A feed-forward residual connection.

### TransformerLanguageModel

`TransformerLanguageModel(vocab_size, embedding_dim, num_heads, num_layers, max_length=512, feedforward_dim=None, seed=None)`

Builds a decoder-only language model from token embeddings, positional encoding, decoder blocks, final normalization, and a vocabulary projection.

The default feed-forward dimension is four times the embedding dimension.

Input:

    (batch, sequence_length)

Output:

    (batch, sequence_length, vocab_size)

The output contains unnormalized vocabulary logits at every sequence position.

## Next-Token Training

The model predicts the token following each input position.

For a token sequence:

    [0, 1, 2, 3, 0, 1, 2, 3]

The shifted targets are:

    [1, 2, 3, 0, 1, 2, 3, 0]

The language model produces logits shaped `(batch, sequence, vocabulary)`. TensorForge's CrossEntropyLoss accepts two-dimensional logits and one-dimensional targets.

Training therefore reshapes:

    logits:  (batch * sequence, vocabulary)
    targets: (batch * sequence)

This preserves the existing CrossEntropyLoss API.

## Training Example

Run the synthetic next-token example from the repository root:

    python examples/train_transformer.py

The example uses:

- Vocabulary size: 4
- Sequence length: 8
- Training sequences: 64
- Validation sequences: 16
- Embedding dimension: 8
- Attention heads: 2
- Decoder blocks: 1
- Feed-forward dimension: 16
- Optimizer: Adam
- Training epochs: 60

Verified example output:

- Trainable parameters: 684
- Initial training loss: 1.146773
- Final training loss: 0.000204
- Final validation loss: 0.000200
- All eight displayed next-token predictions match the expected sequence.

These results demonstrate learning on a small synthetic repeating pattern. They are not evidence of general-purpose language understanding or large-scale language-model performance.

## Public API

Transformer components are exported through `tensorforge.nn`:

- `TokenEmbedding`
- `PositionalEncoding`
- `ScaledDotProductAttention`
- `MultiHeadAttention`
- `LayerNorm`
- `FeedForward`
- `TransformerDecoderBlock`
- `TransformerLanguageModel`

## Current Scope and Limitations

- The implementation is intended for small educational experiments, not production-scale language-model training.
- Positional encoding is fixed and sinusoidal rather than learned.
- The language model currently implements decoder-only causal self-attention.
- The framework does not yet provide a no-gradient execution mode.
- Attention uses explicit NumPy operations and is not optimized for large sequences.
- The synthetic training example does not establish performance on natural-language datasets.
- Tokenization, text generation utilities, checkpoint management, and large-scale training infrastructure are outside the current scope.

## Verification

Run the focused Transformer tests:

    python -m pytest tests/test_nn_embedding.py tests/test_nn_positional_encoding.py tests/test_nn_attention.py tests/test_nn_multi_head_attention.py tests/test_nn_layer_norm.py tests/test_nn_feed_forward.py tests/test_nn_transformer_block.py tests/test_nn_language_model.py tests/test_transformer_integration.py

Run the training example:

    python examples/train_transformer.py