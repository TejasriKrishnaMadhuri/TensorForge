"""Tests for the TensorForge training engine."""

import numpy as np
import pytest

from tensorforge.data import DataLoader, TensorDataset
from tensorforge.engine import Trainer
from tensorforge.nn import Linear, MSELoss, Sequential
from tensorforge.optim import SGD
from tensorforge.tensor import Tensor


def make_loaders():
    x = np.linspace(-1.0, 1.0,  twenty := 20).reshape(-1, 1)
    y = 2.0 * x + 0.5

    dataset = TensorDataset(Tensor(x), Tensor(y))
    train_loader = DataLoader(dataset, batch_size=6, shuffle=False)

    return train_loader


def make_trainer():
    model = Sequential(Linear(1, 1, seed=42))
    optimizer = SGD(model.parameters(), lr=0.05)
    return Trainer(model, optimizer, MSELoss()), model


def test_train_epoch_reduces_loss():
    loader = make_loaders()
    trainer, _ = make_trainer()

    initial_loss = trainer.evaluate(loader)
    training_loss = trainer.train_epoch(loader)
    final_loss = trainer.evaluate(loader)

    assert np.isfinite(training_loss)
    assert final_loss < initial_loss


def test_fit_records_training_and_validation_history():
    loader = make_loaders()
    trainer, _ = make_trainer()

    history = trainer.fit(loader, epochs=5, validation_loader=loader)

    assert len(history["train_loss"]) == 5
    assert len(history["validation_loss"]) == 5
    assert all(np.isfinite(value) for value in history["train_loss"])
    assert all(np.isfinite(value) for value in history["validation_loss"])


def test_fit_without_validation_records_none():
    loader = make_loaders()
    trainer, _ = make_trainer()

    history = trainer.fit(loader, epochs=2)

    assert history["validation_loss"] == [None, None]


def test_evaluate_restores_previous_training_mode():
    loader = make_loaders()
    trainer, model = make_trainer()

    model.train(True)
    trainer.evaluate(loader)
    assert model.training is True

    model.eval()
    trainer.evaluate(loader)
    assert model.training is False


def test_evaluate_does_not_update_parameters():
    loader = make_loaders()
    trainer, model = make_trainer()

    before = [parameter.numpy() for parameter in model.parameters()]
    trainer.evaluate(loader)
    after = [parameter.numpy() for parameter in model.parameters()]

    for expected, actual in zip(before, after):
        np.testing.assert_array_equal(actual, expected)


def test_train_epoch_rejects_empty_loader():
    trainer, _ = make_trainer()
    empty_loader = DataLoader(
        TensorDataset(Tensor(np.empty((0, 1))), Tensor(np.empty((0, 1)))),
        batch_size=4,
    )

    with pytest.raises(ValueError, match="no samples"):
        trainer.train_epoch(empty_loader)


@pytest.mark.parametrize("epochs", [0, -1])
def test_fit_rejects_non_positive_epochs(epochs):
    trainer, _ = make_trainer()

    with pytest.raises(ValueError, match="positive"):
        trainer.fit(make_loaders(), epochs=epochs)


def test_fit_rejects_boolean_epochs():
    trainer, _ = make_trainer()

    with pytest.raises(TypeError, match="integer"):
        trainer.fit(make_loaders(), epochs=True)


def test_trainer_rejects_invalid_model():
    with pytest.raises(TypeError, match="model"):
        Trainer(object(), object(), MSELoss())


def test_trainer_rejects_invalid_optimizer():
    model = Sequential(Linear(1, 1))

    with pytest.raises(TypeError, match="optimizer"):
        Trainer(model, object(), MSELoss())


def test_trainer_rejects_non_callable_loss():
    model = Sequential(Linear(1, 1))
    optimizer = SGD(model.parameters())

    with pytest.raises(TypeError, match="callable"):
        Trainer(model, optimizer, object())

def test_root_package_exports():
    from tensorforge import Tensor as RootTensor
    from tensorforge import Trainer as RootTrainer

    assert RootTensor is Tensor
    assert RootTrainer is Trainer

from tensorforge.engine import accuracy
from tensorforge.nn import BCELoss, CrossEntropyLoss, Sigmoid


def test_accuracy_binary_classification():
    predictions = Tensor([0.9, 0.2, 0.8, 0.4])
    targets = Tensor([1, 0, 1, 1])

    assert accuracy(predictions, targets) == pytest.approx(0.75)


def test_accuracy_multiclass_classification():
    predictions = Tensor([
        [0.1, 0.8, 0.1],
        [0.7, 0.2, 0.1],
        [0.1, 0.2, 0.7],
    ])
    targets = Tensor([1, 0, 2])

    assert accuracy(predictions, targets) == pytest.approx(1.0)


def test_accuracy_rejects_empty_multiclass_batch():
    predictions = Tensor(np.empty((0, 3)))
    targets = Tensor(np.empty((0,), dtype=int))

    with pytest.raises(ValueError, match="empty tensors"):
        accuracy(predictions, targets)


def test_accuracy_rejects_invalid_binary_targets():
    with pytest.raises(ValueError, match="0 and 1"):
        accuracy(Tensor([0.8, 0.2]), Tensor([1, 2]))


def test_accuracy_rejects_invalid_multiclass_targets():
    predictions = Tensor([[0.1, 0.9], [0.8, 0.2]])

    with pytest.raises(ValueError, match="out of range"):
        accuracy(predictions, Tensor([1, 3]))


def test_trainer_records_binary_metrics():
    x = Tensor([[0.0], [1.0], [2.0], [3.0]])
    y = Tensor([[0.0], [1.0], [1.0], [1.0]])

    loader = DataLoader(
        TensorDataset(x, y),
        batch_size=3,
    )

    model = Sequential(Linear(1, 1, seed=42), Sigmoid())
    optimizer = SGD(model.parameters(), lr=0.01)

    trainer = Trainer(
        model,
        optimizer,
        BCELoss(),
        metrics={"accuracy": accuracy},
    )

    history = trainer.fit(loader, epochs=2, validation_loader=loader)

    assert len(history["train_metrics"]["accuracy"]) == 2
    assert len(history["validation_metrics"]["accuracy"]) == 2

    assert all(
        0.0 <= value <= 1.0
        for value in history["train_metrics"]["accuracy"]
    )


def test_trainer_records_multiclass_metrics():
    x = Tensor([
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [-1.0, -1.0],
    ])
    y = Tensor([0, 1, 0, 1])

    loader = DataLoader(
        TensorDataset(x, y),
        batch_size=3,
    )

    model = Sequential(Linear(2, 2, seed=42))
    optimizer = SGD(model.parameters(), lr=0.01)

    trainer = Trainer(
        model,
        optimizer,
        CrossEntropyLoss(),
        metrics={"accuracy": accuracy},
    )

    history = trainer.fit(loader, epochs=2, validation_loader=loader)

    assert len(history["train_metrics"]["accuracy"]) == 2
    assert len(history["validation_metrics"]["accuracy"]) == 2


def test_trainer_without_metrics_returns_empty_metric_history():
    loader = make_loaders()
    trainer, _ = make_trainer()

    history = trainer.fit(loader, epochs=2)

    assert history["train_metrics"] == {}
    assert history["validation_metrics"] == {}


def test_trainer_rejects_invalid_metrics():
    model = Sequential(Linear(1, 1))
    optimizer = SGD(model.parameters())

    with pytest.raises(TypeError, match="mapping"):
        Trainer(model, optimizer, MSELoss(), metrics=[accuracy])

    with pytest.raises(TypeError, match="callable"):
        Trainer(model, optimizer, MSELoss(), metrics={"accuracy": 42})


def test_metric_history_records_none_without_validation():
    x = Tensor([[0.0], [1.0]])
    y = Tensor([[0.0], [1.0]])

    loader = DataLoader(TensorDataset(x, y), batch_size=2)

    model = Sequential(Linear(1, 1, seed=42), Sigmoid())
    optimizer = SGD(model.parameters(), lr=0.01)

    trainer = Trainer(
        model,
        optimizer,
        BCELoss(),
        metrics={"accuracy": accuracy},
    )

    history = trainer.fit(loader, epochs=2)

    assert history["validation_metrics"]["accuracy"] == [None, None]