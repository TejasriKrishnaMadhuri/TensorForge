"""End-to-end neural network training tests."""

import numpy as np

from tensorforge.tensor import Tensor
from tensorforge.nn import Linear, Sequential, MSELoss, CrossEntropyLoss
from tensorforge.optim import SGD, Adam


def train_regression(optimizer_class):
    """Train a linear model on a deterministic regression dataset."""

    x_values = np.linspace(-1.0, 1.0, 32).reshape(-1, 1)
    y_values = 2.5 * x_values - 0.75

    inputs = Tensor(x_values)
    targets = Tensor(y_values)

    model = Sequential(Linear(1, 1, seed=42))
    criterion = MSELoss()

    optimizer = optimizer_class(
        model.parameters(),
        lr=0.05,
    )

    initial_loss = criterion(model(inputs), targets).item()

    for _ in range(250):
        optimizer.zero_grad()

        predictions = model(inputs)
        loss = criterion(predictions, targets)

        loss.backward()
        optimizer.step()

    final_loss = criterion(model(inputs), targets).item()

    return model, initial_loss, final_loss


def test_sgd_trains_linear_regression():
    model, initial_loss, final_loss = train_regression(SGD)

    assert np.isfinite(initial_loss)
    assert np.isfinite(final_loss)
    assert final_loss < initial_loss * 0.01

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert np.all(np.isfinite(parameter.grad.numpy()))


def test_adam_trains_linear_regression():
    model, initial_loss, final_loss = train_regression(Adam)

    assert np.isfinite(initial_loss)
    assert np.isfinite(final_loss)
    assert final_loss < initial_loss * 0.01

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert np.all(np.isfinite(parameter.grad.numpy()))


def test_adam_trains_multiclass_classifier():
    """Train a linear classifier on three linearly separable clusters."""

    x_values = np.array(
        [
            [2.0, 0.0],
            [1.5, 0.2],
            [2.0, 0.5],
            [-2.0, 0.0],
            [-1.5, 0.2],
            [-2.0, 0.5],
            [0.0, 2.0],
            [0.2, 1.5],
            [0.5, 2.0],
        ],
        dtype=np.float64,
    )

    target_values = np.array(
        [0, 0, 0, 1, 1, 1, 2, 2, 2],
        dtype=np.int64,
    )

    inputs = Tensor(x_values)
    targets = Tensor(target_values)

    model = Sequential(Linear(2, 3, seed=123))
    criterion = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=0.05)

    initial_loss = criterion(model(inputs), targets).item()

    for _ in range(300):
        optimizer.zero_grad()

        logits = model(inputs)
        loss = criterion(logits, targets)

        loss.backward()
        optimizer.step()

    final_logits = model(inputs)
    final_loss = criterion(final_logits, targets).item()

    predictions = np.argmax(final_logits.numpy(), axis=1)
    accuracy = np.mean(predictions == target_values)

    assert np.isfinite(initial_loss)
    assert np.isfinite(final_loss)
    assert final_loss < initial_loss
    assert accuracy >= 0.99

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert np.all(np.isfinite(parameter.grad.numpy()))