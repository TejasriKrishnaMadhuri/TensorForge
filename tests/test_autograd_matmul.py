import numpy as np
import pytest

from tensorforge import Tensor


def test_matrix_matrix_gradients():
    left = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    right = Tensor([[2.0, 1.0], [1.0, 3.0]], requires_grad=True)

    (left @ right).sum().backward()

    np.testing.assert_allclose(left.grad.numpy(), [[3.0, 4.0], [3.0, 4.0]])
    np.testing.assert_allclose(right.grad.numpy(), [[4.0, 4.0], [6.0, 6.0]])


def test_vector_dot_gradients():
    left = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    right = Tensor([4.0, 5.0, 6.0], requires_grad=True)

    (left @ right).backward()

    np.testing.assert_allclose(left.grad.numpy(), [4.0, 5.0, 6.0])
    np.testing.assert_allclose(right.grad.numpy(), [1.0, 2.0, 3.0])


def test_matrix_vector_gradients():
    matrix = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    vector = Tensor([2.0, 3.0], requires_grad=True)

    (matrix @ vector).sum().backward()

    np.testing.assert_allclose(matrix.grad.numpy(), [[2.0, 3.0], [2.0, 3.0]])
    np.testing.assert_allclose(vector.grad.numpy(), [4.0, 6.0])


def test_vector_matrix_gradients():
    vector = Tensor([1.0, 2.0], requires_grad=True)
    matrix = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)

    (vector @ matrix).sum().backward()

    np.testing.assert_allclose(vector.grad.numpy(), [6.0, 15.0])
    np.testing.assert_allclose(
        matrix.grad.numpy(),
        [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
    )


def test_batched_matmul_broadcast_gradients():
    left = Tensor(np.ones((2, 2, 3)), requires_grad=True)
    right = Tensor(np.ones((3, 4)), requires_grad=True)

    (left @ right).sum().backward()

    np.testing.assert_allclose(left.grad.numpy(), np.full((2, 2, 3), 4.0))
    np.testing.assert_allclose(right.grad.numpy(), np.full((3, 4), 4.0))


def test_matmul_with_constant_numpy_operand():
    left = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    right = np.array([[2.0, 1.0], [1.0, 3.0]])

    (left @ right).sum().backward()

    np.testing.assert_allclose(left.grad.numpy(), [[3.0, 4.0], [3.0, 4.0]])


def test_matmul_does_not_require_grad_for_constant_operands():
    left = Tensor([[1.0, 2.0]], requires_grad=False)
    right = Tensor([[3.0], [4.0]], requires_grad=False)

    result = left @ right

    assert result.requires_grad is False
    assert result._parents == ()