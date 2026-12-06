"""Train a tiny causal transformer on a synthetic next-token task."""

import numpy as np

from tensorforge.data import DataLoader, TensorDataset
from tensorforge.engine import Trainer
from tensorforge.nn.language_model import TransformerLanguageModel
from tensorforge.nn.losses import CrossEntropyLoss
from tensorforge.optim import Adam
from tensorforge.tensor import Tensor


def make_sequences(sample_count: int, sequence_length: int):
    """Create shifted examples from a repeating four-token pattern."""
    starts = np.arange(sample_count) % 4
    positions = np.arange(sequence_length + 1)

    sequences = (starts[:, None] + positions[None, :]) % 4

    return (
        sequences[:, :-1].astype(np.int64),
        sequences[:, 1:].astype(np.int64),
    )


def main() -> None:
    vocab_size = 4
    sequence_length = 8

    train_inputs, train_targets = make_sequences(64, sequence_length)
    val_inputs, val_targets = make_sequences(16, sequence_length)

    train_dataset = TensorDataset(
        Tensor(train_inputs),
        Tensor(train_targets),
    )
    validation_dataset = TensorDataset(
        Tensor(val_inputs),
        Tensor(val_targets),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        seed=42,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=8,
    )

    model = TransformerLanguageModel(
        vocab_size=vocab_size,
        embedding_dim=8,
        num_heads=2,
        num_layers=1,
        max_length=sequence_length,
        feedforward_dim=16,
        seed=42,
    )

    cross_entropy = CrossEntropyLoss()

    def next_token_loss(logits: Tensor, targets: Tensor) -> Tensor:
        batch_size, steps, classes = logits.shape
        flat_logits = logits.reshape(batch_size * steps, classes)
        flat_targets = targets.reshape(batch_size * steps)
        return cross_entropy(flat_logits, flat_targets)

    optimizer = Adam(model.parameters(), lr=0.01)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=next_token_loss,
    )

    history = trainer.fit(
        train_loader,
        epochs=60,
        validation_loader=validation_loader,
    )

    print("TensorForge transformer next-token training")
    print(f"Training sequences:   {len(train_dataset)}")
    print(f"Validation sequences: {len(validation_dataset)}")
    print(f"Sequence length:      {sequence_length}")
    print(f"Vocabulary size:      {vocab_size}")
    print(f"Trainable parameters: {sum(p.size for p in model.parameters())}")
    print(f"Initial train loss:   {history['train_loss'][0]:.6f}")
    print(f"Final train loss:     {history['train_loss'][-1]:.6f}")
    print(f"Final validation loss: {history['validation_loss'][-1]:.6f}")

    sample = Tensor(np.array([[0, 1, 2, 3, 0, 1, 2, 3]]))
    model.eval()
    predictions = model(sample).numpy().argmax(axis=-1)

    print(f"Input tokens:         {sample.numpy()[0].tolist()}")
    print(f"Predicted next tokens: {predictions[0].tolist()}")


if __name__ == "__main__":
    main()