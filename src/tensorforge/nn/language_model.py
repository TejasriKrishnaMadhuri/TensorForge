"""GPT-style causal transformer language model."""

from __future__ import annotations

from tensorforge.nn.embedding import TokenEmbedding
from tensorforge.nn.layer_norm import LayerNorm
from tensorforge.nn.linear import Linear
from tensorforge.nn.modules import Module
from tensorforge.nn.positional_encoding import PositionalEncoding
from tensorforge.nn.transformer_block import TransformerDecoderBlock
from tensorforge.tensor import Tensor


class TransformerLanguageModel(Module):
    """Decoder-only transformer returning next-token vocabulary logits."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        num_heads: int,
        num_layers: int,
        max_length: int = 512,
        feedforward_dim: int | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()

        if feedforward_dim is None:
            feedforward_dim = 4 * embedding_dim

        for name, value in (
            ("vocab_size", vocab_size),
            ("embedding_dim", embedding_dim),
            ("num_heads", num_heads),
            ("num_layers", num_layers),
            ("max_length", max_length),
            ("feedforward_dim", feedforward_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if embedding_dim % num_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible by num_heads."
            )

        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int)
        ):
            raise TypeError("seed must be an integer or None.")

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.max_length = max_length

        def layer_seed(offset: int) -> int | None:
            return None if seed is None else seed + offset

        self.token_embedding = TokenEmbedding(
            vocab_size,
            embedding_dim,
            seed=layer_seed(1),
        )
        self.position_encoding = PositionalEncoding(
            embedding_dim,
            max_length=max_length,
        )

        self._blocks: list[TransformerDecoderBlock] = []
        for index in range(num_layers):
            block = TransformerDecoderBlock(
                embedding_dim,
                num_heads,
                feedforward_dim,
                seed=layer_seed(100 * (index + 1)),
            )
            setattr(self, f"block_{index}", block)
            self._blocks.append(block)

        self.final_norm = LayerNorm(embedding_dim)
        self.output_projection = Linear(
            embedding_dim,
            vocab_size,
            seed=layer_seed(100 * (num_layers + 1)),
        )

    def forward(self, token_ids: Tensor) -> Tensor:
        """Return logits with shape (batch, sequence, vocabulary)."""
        if not isinstance(token_ids, Tensor):
            raise TypeError("token_ids must be a Tensor.")

        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape (batch, sequence)."
            )

        batch_size, sequence_length = token_ids.shape

        if batch_size == 0 or sequence_length == 0:
            raise ValueError("batch and sequence dimensions must be non-empty.")

        if sequence_length > self.max_length:
            raise ValueError("Input sequence exceeds max_length.")

        hidden = self.token_embedding(token_ids)
        hidden = self.position_encoding(hidden)

        for block in self._blocks:
            hidden = block(hidden)

        hidden = self.final_norm(hidden)
        return self.output_projection(hidden)