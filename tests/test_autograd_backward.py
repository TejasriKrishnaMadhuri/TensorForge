import numpy as np
import pytest

from tensorforge import Tensor


def test_backward_simple_chain():
    x = Tensor(2.0, requires_grad=True)
    y = x * x + 3.0 * x

    y.backward()

    assert np.isclose(x.grad.item(), 7.0)


def test_backward_shared_computation():
    x = Tensor(3.0, requires_grad=True)
    a = x * x
    b = x * 2.0
    y = a + b

    y.backward()

    assert np.isclose(x.grad.item(), 8.0)


def test_backward_longer_graph():
    x = Tensor(2.0, requires_grad=True)
    y = ((x + 1.0) * (x + 2.0))

    y.backward()

    assert np.isclose(x.grad.item(), 7.0)


def test_backward_broadcasting():
    matrix = Tensor(np.ones((2, 3)), requires_grad=True)
    vector = Tensor([1.0, 2.0, 3.0], requires_grad=True)

    output = matrix + vector
    output.backward(Tensor(np.ones((2, 3))))

    np.testing.assert_array_equal(matrix.grad.data, np.ones((2, 3)))
    np.testing.assert_array_equal(vector.grad.data, [2.0, 2.0, 2.0])


def test_backward_requires_explicit_gradient_for_non_scalar():
    x = Tensor([1.0, 2.0], requires_grad=True)

    with pytest.raises(RuntimeError, match="gradient must be supplied"):
        x.backward()


def test_backward_accepts_explicit_gradient():
    x = Tensor([2.0, 3.0], requires_grad=True)
    y = x * x

    y.backward(np.array([1.0, 2.0]))

    np.testing.assert_allclose(x.grad.data, [4.0, 12.0])


def test_backward_rejects_wrong_gradient_shape():
    x = Tensor([2.0, 3.0], requires_grad=True)
    y = x * x

    with pytest.raises(ValueError, match="does not match"):
        y.backward(np.array([1.0]))


def test_backward_accumulates_leaf_gradients_across_calls():
    x = Tensor(3.0, requires_grad=True)

    first = x * x
    first.backward()

    second = x * 2.0
    second.backward()

    assert np.isclose(x.grad.item(), 8.0)


def test_backward_rejects_tensor_without_gradients():
    x = Tensor(2.0)

    with pytest.raises(RuntimeError, match="does not require"):
        x.backward()


def test_backward_with_tensor_gradient_seed():
    x = Tensor([2.0, 4.0], requires_grad=True)
    y = x * 3.0

    y.backward(Tensor([2.0, 1.0]))

    np.testing.assert_allclose(x.grad.data, [6.0, 3.0])