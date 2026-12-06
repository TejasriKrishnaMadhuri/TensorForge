import numpy as np
from tensorforge import Tensor


def test_numpy_left_add_preserves_gradient():
    x = Tensor([1., 2., 3.], requires_grad=True)
    (np.array([4., 5., 6.]) + x).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [1., 1., 1.])


def test_numpy_left_subtract_preserves_gradient():
    x = Tensor([1., 2., 3.], requires_grad=True)
    (np.array([4., 5., 6.]) - x).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [-1., -1., -1.])


def test_numpy_left_multiply_preserves_gradient():
    x = Tensor([1., 2., 3.], requires_grad=True)
    (np.array([4., 5., 6.]) * x).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [4., 5., 6.])


def test_numpy_left_division_preserves_gradient():
    x = Tensor([2., 4., 5.], requires_grad=True)
    (np.array([8., 12., 20.]) / x).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [-2., -0.75, -0.8])


def test_numpy_left_power_preserves_gradient():
    x = Tensor([2., 3.], requires_grad=True)
    (np.array([2., 4.]) ** x).sum().backward()
    expected = np.array([4. * np.log(2.), 64. * np.log(4.)])
    np.testing.assert_allclose(x.grad.numpy(), expected)


def test_numpy_negative_preserves_gradient():
    x = Tensor([1., -2., 3.], requires_grad=True)
    np.negative(x).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [-1., -1., -1.])


def test_numpy_left_matmul_preserves_gradient():
    matrix = np.array([[1., 2.], [3., 4.]])
    x = Tensor([5., 6.], requires_grad=True)
    (np.matmul(matrix, x)).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [4., 6.])


def test_numpy_right_matmul_preserves_gradient():
    x = Tensor([5., 6.], requires_grad=True)
    matrix = np.array([[1., 2.], [3., 4.]])
    np.matmul(x, matrix).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [3., 7.])


def test_numpy_left_add_broadcast_accumulates_gradient():
    x = Tensor([[1.], [2.]], requires_grad=True)
    (np.array([[10., 20., 30.]]) + x).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [[3.], [3.]])
def test_unary_negation_direct_backward():
    x = Tensor([1., -2., 3.], requires_grad=True)
    (-x).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [-1., -1., -1.])


def test_unary_negation_nonuniform_gradient():
    x = Tensor([1., 2., 3.], requires_grad=True)
    (-x).backward(np.array([2., 3., 4.]))
    np.testing.assert_allclose(x.grad.numpy(), [-2., -3., -4.])