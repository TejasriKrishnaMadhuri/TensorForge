import numpy as np
import pytest

from tensorforge import Tensor


def test_tensor_addition():
    result = Tensor([1, 2, 3]) + Tensor([4, 5, 6])
    np.testing.assert_array_equal(result.data, [5, 7, 9])


def test_tensor_subtraction_and_reverse_subtraction():
    tensor = Tensor([5, 8, 10])
    np.testing.assert_array_equal((tensor - 2).data, [3, 6, 8])
    np.testing.assert_array_equal((20 - tensor).data, [15, 12, 10])


def test_tensor_multiplication_and_reverse_multiplication():
    tensor = Tensor([2, 3, 4])
    np.testing.assert_array_equal((tensor * 3).data, [6, 9, 12])
    np.testing.assert_array_equal((3 * tensor).data, [6, 9, 12])


def test_tensor_division():
    result = Tensor([10.0, 20.0]) / 2
    np.testing.assert_allclose(result.data, [5.0, 10.0])


def test_reverse_division():
    result = 12 / Tensor([2.0, 3.0])
    np.testing.assert_allclose(result.data, [6.0, 4.0])


def test_tensor_power_and_negation():
    tensor = Tensor([2.0, 3.0])
    np.testing.assert_allclose((tensor ** 2).data, [4.0, 9.0])
    np.testing.assert_allclose((-tensor).data, [-2.0, -3.0])


def test_tensor_broadcasting():
    matrix = Tensor([[1, 2, 3], [4, 5, 6]])
    vector = Tensor([10, 20, 30])
    result = matrix + vector
    assert result.shape == (2, 3)
    np.testing.assert_array_equal(result.data, [[11, 22, 33], [14, 25, 36]])


def test_incompatible_broadcasting_raises_error():
    with pytest.raises(ValueError):
        Tensor([[1, 2, 3], [4, 5, 6]]) + Tensor([1, 2])


def test_arithmetic_propagates_requires_grad_metadata():
    left = Tensor([1.0, 2.0], requires_grad=True)
    right = Tensor([3.0, 4.0])
    assert (left + right).requires_grad is True
    assert (right * right).requires_grad is False
