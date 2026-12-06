import numpy as np

from tensorforge import Tensor


def test_addition_backward():
    x = Tensor(2.0, requires_grad=True)
    y = x + 3.0
    y.grad = Tensor(1.0)
    y._backward()
    assert x.grad.item() == 1.0


def test_subtraction_backward():
    x = Tensor(5.0, requires_grad=True)
    y = 10.0 - x
    y.grad = Tensor(1.0)
    y._backward()
    assert x.grad.item() == -1.0


def test_multiplication_backward():
    x = Tensor(4.0, requires_grad=True)
    y = x * 3.0
    y.grad = Tensor(1.0)
    y._backward()
    assert x.grad.item() == 3.0


def test_division_backward():
    x = Tensor(8.0, requires_grad=True)
    y = x / 2.0
    y.grad = Tensor(1.0)
    y._backward()
    assert x.grad.item() == 0.5


def test_power_backward():
    x = Tensor(3.0, requires_grad=True)
    y = x ** 2
    y.grad = Tensor(1.0)
    y._backward()
    assert x.grad.item() == 6.0


def test_tensor_exponent_backward():
    x = Tensor(2.0, requires_grad=True)
    exponent = Tensor(3.0, requires_grad=True)
    y = x ** exponent
    y.grad = Tensor(1.0)
    y._backward()

    assert np.isclose(x.grad.item(), 12.0)
    assert np.isclose(exponent.grad.item(), 8.0 * np.log(2.0))


def test_broadcasting_backward():
    matrix = Tensor(np.ones((2, 3)), requires_grad=True)
    vector = Tensor(np.array([1.0, 2.0, 3.0]), requires_grad=True)

    output = matrix + vector
    output.grad = Tensor(np.ones((2, 3)))
    output._backward()

    np.testing.assert_array_equal(matrix.grad.data, np.ones((2, 3)))
    np.testing.assert_array_equal(vector.grad.data, [2.0, 2.0, 2.0])


def test_shared_tensor_gradient_accumulation():
    x = Tensor(2.0, requires_grad=True)
    output = x * x + 3.0 * x

    output.grad = Tensor(1.0)
    output._backward()

    intermediate = output._parents[0]
    intermediate.grad = Tensor(1.0)
    intermediate._backward()

    other_intermediate = output._parents[1]
    other_intermediate.grad = Tensor(1.0)
    other_intermediate._backward()

    assert x.grad.item() == 7.0


def test_operation_graph_metadata():
    x = Tensor(2.0, requires_grad=True)
    y = Tensor(3.0, requires_grad=True)
    output = x * y

    assert output.requires_grad
    assert output._op == "multiply"
    assert output._parents == (x, y)


def test_constant_operation_does_not_create_graph():
    x = Tensor(2.0)
    output = x + 3.0

    assert not output.requires_grad
    assert output._parents == ()