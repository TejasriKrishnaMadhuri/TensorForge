import numpy as np
import pytest

from tensorforge.tensor import Tensor
from tensorforge.optim import Optimizer


def test_optimizer_is_base_class():
    optimizer = Optimizer([
        Tensor([1.0], requires_grad=True)
    ])

    assert isinstance(optimizer, Optimizer)


def test_optimizer_stores_parameters():
    first = Tensor([1.0], requires_grad=True)
    second = Tensor([2.0], requires_grad=True)

    optimizer = Optimizer([first, second])

    assert optimizer.parameters == (first, second)


def test_optimizer_removes_duplicate_parameters():
    parameter = Tensor([1.0], requires_grad=True)

    optimizer = Optimizer([parameter, parameter])

    assert optimizer.parameters == (parameter,)


def test_optimizer_accepts_parameter_generator():
    first = Tensor([1.0], requires_grad=True)
    second = Tensor([2.0], requires_grad=True)

    optimizer = Optimizer(
        parameter for parameter in (first, second)
    )

    assert optimizer.parameters == (first, second)


def test_optimizer_rejects_empty_parameters():
    with pytest.raises(ValueError):
        Optimizer([])


def test_optimizer_rejects_single_tensor():
    with pytest.raises(TypeError):
        Optimizer(Tensor([1.0], requires_grad=True))


def test_optimizer_rejects_non_tensor_parameters():
    with pytest.raises(TypeError):
        Optimizer([object()])


def test_optimizer_rejects_non_trainable_parameters():
    with pytest.raises(ValueError):
        Optimizer([Tensor([1.0])])


def test_optimizer_zero_grad_sets_none():
    parameter = Tensor([1.0, 2.0], requires_grad=True)
    parameter.grad = Tensor([3.0, 4.0])

    optimizer = Optimizer([parameter])
    optimizer.zero_grad()

    assert parameter.grad is None


def test_optimizer_zero_grad_preserves_zero_tensor():
    parameter = Tensor([1.0, 2.0], requires_grad=True)
    parameter.grad = Tensor([3.0, 4.0])

    optimizer = Optimizer([parameter])
    optimizer.zero_grad(set_to_none=False)

    np.testing.assert_array_equal(
        parameter.grad.numpy(),
        [0.0, 0.0],
    )


def test_optimizer_zero_grad_handles_missing_gradients():
    parameter = Tensor([1.0], requires_grad=True)

    optimizer = Optimizer([parameter])
    optimizer.zero_grad()

    assert parameter.grad is None


def test_optimizer_zero_grad_rejects_invalid_argument():
    optimizer = Optimizer([
        Tensor([1.0], requires_grad=True)
    ])

    with pytest.raises(TypeError):
        optimizer.zero_grad(set_to_none=1)


def test_base_optimizer_step_is_not_implemented():
    optimizer = Optimizer([
        Tensor([1.0], requires_grad=True)
    ])

    with pytest.raises(NotImplementedError):
        optimizer.step()
from tensorforge.optim import SGD


def test_sgd_basic_update():
    parameter = Tensor([1.0, 2.0], requires_grad=True)
    parameter.grad = Tensor([0.5, 1.0])

    SGD([parameter], lr=0.1).step()

    np.testing.assert_allclose(
        parameter.numpy(),
        [0.95, 1.9],
    )


def test_sgd_multiple_parameters():
    first = Tensor([1.0], requires_grad=True)
    second = Tensor([2.0], requires_grad=True)

    first.grad = Tensor([1.0])
    second.grad = Tensor([2.0])

    SGD([first, second], lr=0.1).step()

    assert first.item() == pytest.approx(0.9)
    assert second.item() == pytest.approx(1.8)


def test_sgd_skips_parameters_without_gradients():
    first = Tensor([1.0], requires_grad=True)
    second = Tensor([2.0], requires_grad=True)

    first.grad = Tensor([1.0])

    SGD([first, second], lr=0.1).step()

    assert first.item() == pytest.approx(0.9)
    assert second.item() == pytest.approx(2.0)


def test_sgd_with_momentum():
    parameter = Tensor([1.0], requires_grad=True)
    optimizer = SGD([parameter], lr=0.1, momentum=0.9)

    parameter.grad = Tensor([1.0])
    optimizer.step()

    assert parameter.item() == pytest.approx(0.9)

    parameter.grad = Tensor([1.0])
    optimizer.step()

    assert parameter.item() == pytest.approx(0.71)


def test_sgd_momentum_accumulates_changing_gradients():
    parameter = Tensor([1.0], requires_grad=True)
    optimizer = SGD([parameter], lr=0.1, momentum=0.5)

    parameter.grad = Tensor([2.0])
    optimizer.step()

    parameter.grad = Tensor([1.0])
    optimizer.step()

    assert parameter.item() == pytest.approx(0.60)


def test_sgd_weight_decay():
    parameter = Tensor([2.0], requires_grad=True)
    parameter.grad = Tensor([1.0])

    SGD(
        [parameter],
        lr=0.1,
        weight_decay=0.5,
    ).step()

    # Update = gradient + weight_decay * parameter = 2.0
    assert parameter.item() == pytest.approx(1.8)


def test_sgd_weight_decay_with_momentum():
    parameter = Tensor([2.0], requires_grad=True)
    optimizer = SGD(
        [parameter],
        lr=0.1,
        momentum=0.5,
        weight_decay=0.5,
    )

    parameter.grad = Tensor([1.0])
    optimizer.step()

    assert parameter.item() == pytest.approx(1.8)

    parameter.grad = Tensor([1.0])
    optimizer.step()

    # Second update uses 0.5 * 2.0 + (1.0 + 0.5 * 1.8) = 2.9
    assert parameter.item() == pytest.approx(1.51)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lr": 0},
        {"lr": -0.1},
        {"lr": float("inf")},
        {"momentum": -0.1},
        {"momentum": 1.0},
        {"weight_decay": -0.1},
        {"weight_decay": float("nan")},
    ],
)
def test_sgd_rejects_invalid_hyperparameters(kwargs):
    parameter = Tensor([1.0], requires_grad=True)

    with pytest.raises((TypeError, ValueError)):
        SGD([parameter], **kwargs)


def test_sgd_rejects_boolean_hyperparameters():
    parameter = Tensor([1.0], requires_grad=True)

    with pytest.raises(TypeError):
        SGD([parameter], lr=True)


def test_sgd_does_not_modify_stored_gradient():
    parameter = Tensor([1.0], requires_grad=True)
    parameter.grad = Tensor([2.0])

    SGD(
        [parameter],
        lr=0.1,
        weight_decay=0.5,
    ).step()

    np.testing.assert_array_equal(
        parameter.grad.numpy(),
        [2.0],
    )


def test_sgd_rejects_gradient_shape_mismatch():
    parameter = Tensor([1.0, 2.0], requires_grad=True)
    parameter.grad = Tensor([1.0])

    with pytest.raises(ValueError):
        SGD([parameter]).step()

def test_adam_first_step_matches_expected_update():
    from tensorforge.optim import Adam

    parameter = Tensor([1.0, 2.0], requires_grad=True)
    parameter.grad = Tensor([0.5, -0.5])

    optimizer = Adam([parameter], lr=0.1)
    optimizer.step()

    np.testing.assert_allclose(
        parameter.numpy(),
        [0.9, 2.1],
        atol=1e-7,
    )


def test_adam_second_step_updates_parameter():
    from tensorforge.optim import Adam

    parameter = Tensor([1.0], requires_grad=True)
    optimizer = Adam([parameter], lr=0.1)

    parameter.grad = Tensor([1.0])
    optimizer.step()
    first_value = parameter.item()

    parameter.grad = Tensor([1.0])
    optimizer.step()

    assert parameter.item() < first_value


def test_adam_bias_correction_on_first_step():
    from tensorforge.optim import Adam

    parameter = Tensor([0.0], requires_grad=True)
    parameter.grad = Tensor([2.0])

    optimizer = Adam([parameter], lr=0.01)
    optimizer.step()

    assert parameter.item() == pytest.approx(-0.01)


def test_adam_keeps_independent_parameter_states():
    from tensorforge.optim import Adam

    first = Tensor([1.0], requires_grad=True)
    second = Tensor([2.0], requires_grad=True)

    optimizer = Adam([first, second], lr=0.1)

    first.grad = Tensor([1.0])
    optimizer.step()

    first.grad = Tensor([1.0])
    second.grad = Tensor([1.0])
    optimizer.step()

    assert optimizer._state[id(first)]["step"] == 2
    assert optimizer._state[id(second)]["step"] == 1


def test_adam_skips_parameters_without_gradients():
    from tensorforge.optim import Adam

    parameter = Tensor([1.0], requires_grad=True)
    optimizer = Adam([parameter])

    optimizer.step()

    assert parameter.item() == pytest.approx(1.0)
    assert optimizer._state[id(parameter)]["step"] == 0


def test_adam_weight_decay():
    from tensorforge.optim import Adam

    parameter = Tensor([1.0], requires_grad=True)
    parameter.grad = Tensor([0.0])

    optimizer = Adam(
        [parameter],
        lr=0.1,
        weight_decay=0.1,
    )
    optimizer.step()

    assert parameter.item() < 1.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lr": 0},
        {"lr": -0.1},
        {"lr": float("inf")},
        {"betas": (1.0, 0.999)},
        {"betas": (0.9, -0.1)},
        {"betas": (0.9,)},
        {"eps": 0},
        {"eps": float("nan")},
        {"weight_decay": -0.1},
        {"weight_decay": float("inf")},
    ],
)
def test_adam_rejects_invalid_hyperparameters(kwargs):
    from tensorforge.optim import Adam

    parameter = Tensor([1.0], requires_grad=True)

    with pytest.raises((TypeError, ValueError)):
        Adam([parameter], **kwargs)


def test_adam_rejects_boolean_hyperparameters():
    from tensorforge.optim import Adam

    parameter = Tensor([1.0], requires_grad=True)

    with pytest.raises(TypeError):
        Adam([parameter], lr=True)

    with pytest.raises(TypeError):
        Adam([parameter], eps=True)


def test_adam_rejects_non_finite_gradients():
    from tensorforge.optim import Adam

    parameter = Tensor([1.0], requires_grad=True)
    parameter.grad = Tensor([np.inf])

    optimizer = Adam([parameter])

    with pytest.raises(ValueError):
        optimizer.step()
