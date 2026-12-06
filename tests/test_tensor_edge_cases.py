import numpy as np
import pytest

from tensorforge import Tensor


def test_empty_tensor_metadata():
    tensor = Tensor(np.empty((0, 3)))
    assert tensor.shape == (0, 3)
    assert tensor.size == 0
    assert tensor.ndim == 2


def test_empty_tensor_sum():
    tensor = Tensor(np.empty((0, 3)))
    result = tensor.sum(axis=0)
    np.testing.assert_array_equal(result.data, np.zeros(3))


def test_scalar_arithmetic():
    tensor = Tensor(4.0)
    assert (tensor + 2).item() == 6.0
    assert (tensor * 3).item() == 12.0
    assert (tensor - 1).item() == 3.0


def test_dtype_preservation_for_integer_addition():
    tensor = Tensor(np.array([1, 2, 3], dtype=np.int32))
    result = tensor + 2
    assert result.dtype == np.dtype("int32")
    np.testing.assert_array_equal(result.data, [3, 4, 5])


def test_float_division_by_zero_matches_numpy():
    tensor = Tensor([1.0, 0.0])
    with np.errstate(divide="ignore", invalid="ignore"):
        result = tensor / 0.0
    assert np.isinf(result.data[0])
    assert np.isnan(result.data[1])


def test_invalid_reshape_raises_value_error():
    tensor = Tensor([1, 2, 3, 4])
    with pytest.raises(ValueError):
        tensor.reshape(3, 2)


def test_incompatible_matrix_multiplication_raises_value_error():
    left = Tensor(np.ones((2, 3)))
    right = Tensor(np.ones((4, 2)))
    with pytest.raises(ValueError):
        left @ right


def test_invalid_transpose_axes_raise_value_error():
    tensor = Tensor(np.ones((2, 3)))
    with pytest.raises(ValueError):
        tensor.transpose(0, 0)


def test_complex_tensor_arithmetic():
    tensor = Tensor(np.array([1 + 2j, 3 + 4j]))
    result = tensor * 2
    np.testing.assert_array_equal(result.data, [2 + 4j, 6 + 8j])


def test_tensor_operations_match_numpy():
    source = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    tensor = Tensor(source)

    np.testing.assert_allclose((tensor + 2).data, source + 2)
    np.testing.assert_allclose((tensor * 3).data, source * 3)
    np.testing.assert_allclose(tensor.sum(axis=1).data, source.sum(axis=1))
    np.testing.assert_allclose(tensor.mean(axis=2).data, source.mean(axis=2))
    np.testing.assert_allclose(tensor.transpose(2, 0, 1).data,
                               source.transpose(2, 0, 1))

def test_reverse_matrix_multiplication_with_numpy_array():
    matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
    tensor = Tensor([[2.0], [3.0]])

    result = matrix @ tensor

    assert isinstance(result, Tensor)
    np.testing.assert_allclose(result.data, matrix @ tensor.data)


def test_reverse_matrix_multiplication_propagates_requires_grad():
    matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
    tensor = Tensor([[2.0], [3.0]], requires_grad=True)

    result = matrix @ tensor

    assert result.requires_grad is True
    np.testing.assert_allclose(result.data, [[8.0], [18.0]])

def test_numpy_left_arithmetic_dispatch():
    array = np.array([10.0, 20.0])
    tensor = Tensor([2.0, 4.0])

    results = [
        array + tensor,
        array - tensor,
        array * tensor,
        array / tensor,
        array ** tensor,
    ]

    expected = [
        array + tensor.data,
        array - tensor.data,
        array * tensor.data,
        array / tensor.data,
        array ** tensor.data,
    ]

    for result, reference in zip(results, expected):
        assert isinstance(result, Tensor)
        np.testing.assert_allclose(result.data, reference)


def test_numpy_left_arithmetic_propagates_requires_grad():
    array = np.array([2.0, 3.0])
    tensor = Tensor([4.0, 5.0], requires_grad=True)

    for result in (array + tensor, array * tensor, array @ tensor.reshape(2, 1)):
        assert isinstance(result, Tensor)
        assert result.requires_grad