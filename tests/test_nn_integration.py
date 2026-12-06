import numpy as np

from tensorforge import Tensor
from tensorforge.nn import (
    Linear,
    Module,
    Parameter,
    ReLU,
    Sequential,
    Sigmoid,
    Tanh,
)


def test_all_nn_components_are_publicly_importable():
    assert issubclass(Linear, Module)
    assert issubclass(ReLU, Module)
    assert issubclass(Sigmoid, Module)
    assert issubclass(Tanh, Module)
    assert issubclass(Sequential, Module)
    assert issubclass(Parameter, Tensor)


def test_complete_model_forward_pass_and_output_shape():
    model = Sequential(
        Linear(3, 5, seed=10),
        ReLU(),
        Linear(5, 2, seed=20),
        Sigmoid(),
    )

    inputs = Tensor(
        [[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0],
         [0.0, 1.0, -1.0], [2.0, -2.0, 1.0]]
    )
    predictions = model(inputs)

    assert predictions.shape == (4, 2)
    assert np.all(predictions.numpy() >= 0.0)
    assert np.all(predictions.numpy() <= 1.0)


def test_complete_model_loss_and_gradient_flow():
    model = Sequential(
        Linear(3, 5, seed=30),
        ReLU(),
        Linear(5, 2, seed=40),
        Sigmoid(),
    )

    inputs = Tensor(
        [[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]],
        requires_grad=True,
    )

    predictions = model(inputs)
    loss = predictions.mean()
    loss.backward()

    assert loss.shape == ()
    assert inputs.grad is not None
    assert np.all(np.isfinite(inputs.grad.numpy()))

    parameters = list(model.parameters())
    assert len(parameters) == 4

    for parameter in parameters:
        assert parameter.grad is not None
        assert np.all(np.isfinite(parameter.grad.numpy()))


def test_complete_model_supports_multiple_training_iterations():
    model = Sequential(
        Linear(3, 4, seed=50),
        Tanh(),
        Linear(4, 1, seed=60),
    )

    inputs = Tensor([[1.0, 2.0, 3.0], [2.0, 1.0, 0.0]])

    for _ in range(3):
        model.zero_grad()
        loss = model(inputs).mean()
        loss.backward()

        for parameter in model.parameters():
            assert parameter.grad is not None
            assert np.all(np.isfinite(parameter.grad.numpy()))


def test_complete_model_handles_multi_dimensional_batches():
    model = Sequential(
        Linear(3, 4, seed=70),
        ReLU(),
        Linear(4, 2, seed=80),
    )

    inputs = Tensor(np.ones((2, 3, 3)))
    predictions = model(inputs)

    assert predictions.shape == (2, 3, 2)