import numpy as np
import pytest

from tensorforge import Tensor
from tensorforge.nn import MSELoss, Module


def test_mse_loss_is_a_module():
    assert isinstance(MSELoss(), Module)


def test_mse_loss_mean_forward():
    predictions = Tensor([1.0, 2.0, 3.0])
    targets = Tensor([0.0, 2.0, 5.0])

    loss = MSELoss()(predictions, targets)

    assert loss.shape == ()
    assert loss.item() == pytest.approx(5.0 / 3.0)


def test_mse_loss_sum_forward():
    predictions = Tensor([1.0, 2.0, 3.0])
    targets = Tensor([0.0, 2.0, 5.0])

    loss = MSELoss(reduction="sum")(predictions, targets)

    assert loss.item() == pytest.approx(5.0)


def test_mse_loss_mean_gradient():
    predictions = Tensor(
        [1.0, 2.0, 3.0],
        requires_grad=True,
    )
    targets = Tensor([0.0, 2.0, 5.0])

    MSELoss()(predictions, targets).backward()

    np.testing.assert_allclose(
        predictions.grad.numpy(),
        [2.0 / 3.0, 0.0, -4.0 / 3.0],
    )


def test_mse_loss_sum_gradient():
    predictions = Tensor(
        [1.0, 2.0, 3.0],
        requires_grad=True,
    )
    targets = Tensor([0.0, 2.0, 5.0])

    MSELoss(reduction="sum")(
        predictions,
        targets,
    ).backward()

    np.testing.assert_allclose(
        predictions.grad.numpy(),
        [2.0, 0.0, -4.0],
    )


def test_mse_loss_does_not_require_grad_without_trainable_input():
    predictions = Tensor([1.0, 2.0])
    targets = Tensor([0.0, 1.0])

    loss = MSELoss()(predictions, targets)

    assert not loss.requires_grad


def test_mse_loss_rejects_non_tensor_inputs():
    with pytest.raises(TypeError):
        MSELoss()([1.0], Tensor([0.0]))

    with pytest.raises(TypeError):
        MSELoss()(Tensor([1.0]), [0.0])


def test_mse_loss_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        MSELoss()(Tensor([1.0, 2.0]), Tensor([1.0]))


def test_mse_loss_rejects_empty_tensors():
    with pytest.raises(ValueError):
        MSELoss()(Tensor([]), Tensor([]))


def test_mse_loss_rejects_invalid_reduction():
    with pytest.raises(ValueError):
        MSELoss(reduction="none")


def test_mse_loss_supports_multidimensional_inputs():
    predictions = Tensor(
        [[1.0, 2.0], [3.0, 4.0]],
        requires_grad=True,
    )
    targets = Tensor([[0.0, 2.0], [5.0, 4.0]])

    loss = MSELoss()(predictions, targets)
    loss.backward()

    assert loss.item() == pytest.approx(1.25)

    np.testing.assert_allclose(
        predictions.grad.numpy(),
        [[0.5, 0.0], [-1.0, 0.0]],
    )


def test_mse_loss_accumulates_gradients():
    predictions = Tensor([2.0], requires_grad=True)
    targets = Tensor([0.0])
    criterion = MSELoss()

    criterion(predictions, targets).backward()
    criterion(predictions, targets).backward()

    np.testing.assert_allclose(
        predictions.grad.numpy(),
        [8.0],
    )

def test_bce_loss_forward():
    from tensorforge.nn import BCELoss

    predictions = Tensor([0.8, 0.2])
    targets = Tensor([1.0, 0.0])

    loss = BCELoss()(predictions, targets)

    expected = -(np.log(0.8) + np.log(0.8)) / 2.0
    assert loss.item() == pytest.approx(expected)


def test_bce_loss_sum_reduction():
    from tensorforge.nn import BCELoss

    predictions = Tensor([0.8, 0.2])
    targets = Tensor([1.0, 0.0])

    loss = BCELoss(reduction="sum")(predictions, targets)

    assert loss.item() == pytest.approx(-2.0 * np.log(0.8))


def test_bce_loss_gradient():
    from tensorforge.nn import BCELoss

    predictions = Tensor([0.8, 0.2], requires_grad=True)
    targets = Tensor([1.0, 0.0])

    BCELoss()(predictions, targets).backward()

    np.testing.assert_allclose(
        predictions.grad.numpy(),
        [-0.625, 0.625],
    )


def test_bce_loss_extreme_probabilities_are_finite():
    from tensorforge.nn import BCELoss

    predictions = Tensor(
        [0.0, 1.0],
        requires_grad=True,
    )
    targets = Tensor([1.0, 0.0])

    loss = BCELoss()(predictions, targets)

    assert np.isfinite(loss.item())

    loss.backward()

    assert np.all(np.isfinite(predictions.grad.numpy()))


def test_bce_loss_rejects_invalid_probabilities():
    from tensorforge.nn import BCELoss

    with pytest.raises(ValueError):
        BCELoss()(Tensor([-0.1]), Tensor([0.0]))

    with pytest.raises(ValueError):
        BCELoss()(Tensor([1.1]), Tensor([1.0]))


def test_bce_loss_rejects_invalid_targets():
    from tensorforge.nn import BCELoss

    with pytest.raises(ValueError):
        BCELoss()(Tensor([0.5]), Tensor([1.5]))


def test_bce_loss_rejects_shape_mismatch():
    from tensorforge.nn import BCELoss

    with pytest.raises(ValueError):
        BCELoss()(Tensor([0.5, 0.6]), Tensor([1.0]))


def test_bce_loss_rejects_non_finite_values():
    from tensorforge.nn import BCELoss

    with pytest.raises(ValueError):
        BCELoss()(Tensor([np.nan]), Tensor([1.0]))

    with pytest.raises(ValueError):
        BCELoss()(Tensor([0.5]), Tensor([np.inf]))


def test_bce_loss_rejects_invalid_epsilon():
    from tensorforge.nn import BCELoss

    with pytest.raises(ValueError):
        BCELoss(epsilon=0.0)

    with pytest.raises(ValueError):
        BCELoss(epsilon=0.5)

def test_cross_entropy_forward():
    from tensorforge.nn import CrossEntropyLoss

    logits = Tensor([[2.0, 1.0, 0.1]])
    targets = Tensor([0])

    loss = CrossEntropyLoss()(logits, targets)

    expected = np.log(
        np.exp(2.0) + np.exp(1.0) + np.exp(0.1)
    ) - 2.0

    assert loss.item() == pytest.approx(expected)


def test_cross_entropy_mean_reduction():
    from tensorforge.nn import CrossEntropyLoss

    logits = Tensor([[2.0, 1.0], [1.0, 2.0]])
    targets = Tensor([0, 1])

    loss = CrossEntropyLoss(reduction="mean")(logits, targets)

    assert loss.item() == pytest.approx(
        np.log(1.0 + np.exp(-1.0))
    )


def test_cross_entropy_sum_reduction():
    from tensorforge.nn import CrossEntropyLoss

    logits = Tensor([[2.0, 1.0], [1.0, 2.0]])
    targets = Tensor([0, 1])

    loss = CrossEntropyLoss(reduction="sum")(logits, targets)

    assert loss.item() == pytest.approx(
        2.0 * np.log(1.0 + np.exp(-1.0))
    )


def test_cross_entropy_gradient():
    from tensorforge.nn import CrossEntropyLoss

    logits = Tensor([[2.0, 1.0, 0.0]], requires_grad=True)
    targets = Tensor([0])

    CrossEntropyLoss()(logits, targets).backward()

    shifted = np.array([2.0, 1.0, 0.0]) - 2.0
    probabilities = np.exp(shifted) / np.exp(shifted).sum()
    expected = probabilities.copy()
    expected[0] -= 1.0

    np.testing.assert_allclose(
        logits.grad.numpy()[0],
        expected,
        rtol=1e-6,
        atol=1e-7,
    )


def test_cross_entropy_extreme_logits_are_stable():
    from tensorforge.nn import CrossEntropyLoss

    logits = Tensor(
        [[10000.0, 9999.0, -10000.0]],
        requires_grad=True,
    )
    targets = Tensor([1])

    loss = CrossEntropyLoss()(logits, targets)

    assert np.isfinite(loss.item())

    loss.backward()

    assert np.all(np.isfinite(logits.grad.numpy()))


def test_cross_entropy_rejects_invalid_shapes():
    from tensorforge.nn import CrossEntropyLoss

    with pytest.raises(ValueError):
        CrossEntropyLoss()(Tensor([1.0, 2.0]), Tensor([0]))

    with pytest.raises(ValueError):
        CrossEntropyLoss()(Tensor([[1.0, 2.0]]), Tensor([[0]]))


def test_cross_entropy_rejects_invalid_targets():
    from tensorforge.nn import CrossEntropyLoss

    logits = Tensor([[1.0, 2.0]])

    with pytest.raises(ValueError):
        CrossEntropyLoss()(logits, Tensor([2]))

    with pytest.raises(ValueError):
        CrossEntropyLoss()(logits, Tensor([-1]))

    with pytest.raises(ValueError):
        CrossEntropyLoss()(logits, Tensor([0.5]))


def test_cross_entropy_rejects_non_finite_logits():
    from tensorforge.nn import CrossEntropyLoss

    with pytest.raises(ValueError):
        CrossEntropyLoss()(Tensor([[np.nan, 1.0]]), Tensor([0]))


def test_cross_entropy_rejects_invalid_reduction():
    from tensorforge.nn import CrossEntropyLoss

    with pytest.raises(ValueError):
        CrossEntropyLoss(reduction="none")


def test_cross_entropy_gradient_accumulation():
    from tensorforge.nn import CrossEntropyLoss

    logits = Tensor([[1.0, 2.0]], requires_grad=True)
    targets = Tensor([1])
    loss_fn = CrossEntropyLoss()

    loss_fn(logits, targets).backward()
    first_gradient = logits.grad.numpy().copy()

    loss_fn(logits, targets).backward()

    np.testing.assert_allclose(
        logits.grad.numpy(),
        2.0 * first_gradient,
    )
