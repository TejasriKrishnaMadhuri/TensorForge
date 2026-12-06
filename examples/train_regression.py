"""End-to-end mini-batch regression training with TensorForge."""

import numpy as np

from tensorforge.data import DataLoader, TensorDataset
from tensorforge.engine import Trainer
from tensorforge.nn import Linear, MSELoss, Sequential
from tensorforge.optim import Adam
from tensorforge.tensor import Tensor


def main() -> None:
    # Generate a deterministic dataset for y = 3x + 1.5.
    x_values = np.linspace(-2.0, 2.0, 80).reshape(-1, 1)
    y_values = 3.0 * x_values + 1.5

    # Keep the final 16 samples for validation.
    train_dataset = TensorDataset(
        Tensor(x_values[:64]),
        Tensor(y_values[:64]),
    )
    validation_dataset = TensorDataset(
        Tensor(x_values[64:]),
        Tensor(y_values[64:]),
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

    model = Sequential(Linear(1, 1, seed=42))
    optimizer = Adam(model.parameters(), lr=0.03)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=MSELoss(),
    )

    history = trainer.fit(
        train_loader,
        epochs=80,
        validation_loader=validation_loader,
    )

    print("TensorForge regression training")
    print(f"Training samples:   {len(train_dataset)}")
    print(f"Validation samples: {len(validation_dataset)}")
    print(f"Epochs:             {len(history['train_loss'])}")
    print(f"Initial train loss: {history['train_loss'][0]:.6f}")
    print(f"Final train loss:   {history['train_loss'][-1]:.6f}")
    print(f"Final validation loss: {history['validation_loss'][-1]:.6f}")

    learned_weight = model[0].weight.item()
    learned_bias = model[0].bias.item()

    print(f"Learned weight: {learned_weight:.4f} (target: 3.0)")
    print(f"Learned bias:   {learned_bias:.4f} (target: 1.5)")


if __name__ == "__main__":
    main()