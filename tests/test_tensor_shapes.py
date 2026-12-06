import numpy as np
import pytest

from tensorforge import Tensor


def test_matrix_multiplication():
    left = Tensor([[1, 2], [3, 4]])
    right = Tensor([[5, 6], [7, 8]])
    result = left @ right
    np.testing.assert_array_equal(result.data, [[19, 22], [43, 50]])


def test_matrix_vector_multiplication():
    matrix = Tensor([[1, 2, 3], [4, 5, 6]])
    vector = Tensor([1, 2, 3])
    result = matrix @ vector
    np.testing.assert_array_equal(result.data, [14, 32])


def test_matrix_multiplication_shape():
    result = Tensor(np.ones((2, 3))) @ Tensor(np.ones((3, 4)))
    assert result.shape == (2, 4)


def test_sum_reductions():
    tensor = Tensor([[1, 2, 3], [4, 5, 6]])
    assert tensor.sum().item() == 21
    np.testing.assert_array_equal(tensor.sum(axis=0).data, [5, 7, 9])
    assert tensor.sum(axis=1, keepdims=True).shape == (2, 1)


def test_mean_reductions():
    tensor = Tensor([[1.0, 2.0], [3.0, 4.0]])
    assert tensor.mean().item() == 2.5
    np.testing.assert_allclose(tensor.mean(axis=0).data, [2.0, 3.0])


def test_max_and_min_reductions():
    tensor = Tensor([[1, 8], [3, 4]])
    assert tensor.max().item() == 8
    assert tensor.min().item() == 1
    np.testing.assert_array_equal(tensor.max(axis=1).data, [8, 4])
    np.testing.assert_array_equal(tensor.min(axis=0).data, [1, 4])


def test_reshape_accepts_dimensions_and_tuple():
    tensor = Tensor([1, 2, 3, 4, 5, 6])
    assert tensor.reshape(2, 3).shape == (2, 3)
    assert tensor.reshape((3, 2)).shape == (3, 2)


def test_flatten():
    tensor = Tensor([[1, 2], [3, 4]])
    np.testing.assert_array_equal(tensor.flatten().data, [1, 2, 3, 4])
    assert tensor.flatten().shape == (4,)


def test_transpose_and_T():
    tensor = Tensor([[1, 2, 3], [4, 5, 6]])
    expected = [[1, 4], [2, 5], [3, 6]]
    assert tensor.T.shape == (3, 2)
    np.testing.assert_array_equal(tensor.T.data, expected)
    np.testing.assert_array_equal(tensor.transpose(1, 0).data, expected)


def test_operations_preserve_requires_grad_metadata():
    tensor = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    assert (tensor @ tensor).requires_grad is True
    assert tensor.sum().requires_grad is True
    assert tensor.mean().requires_grad is True
    assert tensor.reshape(4).requires_grad is True
    assert tensor.T.requires_grad is True


def test_invalid_matrix_multiplication_shape_raises_error():
    with pytest.raises(ValueError):
        Tensor([[1, 2, 3]]) @ Tensor([[1, 2, 3]])


def test_invalid_reshape_raises_error():
    with pytest.raises(ValueError):
        Tensor([1, 2, 3, 4]).reshape(3, 2)
