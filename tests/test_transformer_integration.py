import numpy as np

from tensorforge import Tensor
from tensorforge.data import DataLoader, TensorDataset
from tensorforge.engine import Trainer
from tensorforge.nn.language_model import TransformerLanguageModel
from tensorforge.nn.losses import CrossEntropyLoss
from tensorforge.optim import Adam


def test_transformer_learns_synthetic_next_token_pattern():
    vocab_size = 4
    sequence_length = 6
    sample_count = 32

    starts = np.arange(sample_count) % vocab_size
    positions = np.arange(sequence_length + 1)
    sequences = (starts[:, None] + positions[None, :]) % vocab_size

    inputs = Tensor(sequences[:, :-1].astype(np.int64))
    targets = Tensor(sequences[:, 1:].astype(np.int64))

    dataset = TensorDataset(inputs, targets)
    loader = DataLoader(dataset, batch_size=8, shuffle=True, seed=17)

    model = TransformerLanguageModel(
        vocab_size=vocab_size,
        embedding_dim=8,
        num_heads=2,
        num_layers=1,
        max_length=sequence_length,
        feedforward_dim=16,
        seed=17,
    )

    cross_entropy = CrossEntropyLoss()

    def loss_fn(logits, labels):
        batch, steps, classes = logits.shape
        return cross_entropy(
            logits.reshape(batch * steps, classes),
            labels.reshape(batch * steps),
        )

    trainer = Trainer(
        model=model,
        optimizer=Adam(model.parameters(), lr=0.01),
        loss_fn=loss_fn,
    )

    initial_loss = trainer.evaluate(loader)
    history = trainer.fit(loader, epochs=40)
    final_loss = history["train_loss"][-1]

    assert np.isfinite(initial_loss)
    assert np.isfinite(final_loss)
    assert final_loss < initial_loss * 0.5