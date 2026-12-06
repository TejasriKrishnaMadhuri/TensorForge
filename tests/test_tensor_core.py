import numpy as np
import pytest

from tensorforge import Tensor


def test_tensor_construction_and_metadata():
    tensor = Tensor([[1, 2, 3], [4, 5, 6]])
    assert tensor.shape == (2, 3)
    assert tensor.ndim == 2
    assert tensor.size == 6
    assert tensor.dtype == np.dtype("int64")


def test_tensor_scalar():
    tensor = Tensor(3.5)
    assert tensor.shape == ()
    assert tensor.ndim == 0
    assert tensor.size == 1
    assert tensor.item() == 3.5


def test_tensor_owns_input_storage_by_default():
    source = np.array([1.0, 2.0, 3.0])
    tensor = Tensor(source)
    source[0] = 99.0
    assert tensor.item() if tensor.shape == () else tensor.data[0] == 1.0


def test_numpy_returns_a_copy_by_default():
    tensor = Tensor([1, 2, 3])
    result = tensor.numpy()
    result[0] = 99
    assert tensor.data[0] == 1


def test_tensor_can_be_created_from_another_tensor():
    original = Tensor([1, 2, 3])
    duplicate = Tensor(original)
    duplicate.data[0] = 99
    assert original.data[0] == 1


def test_requires_grad_metadata():
    tensor = Tensor([1.0, 2.0], requires_grad=True)
    assert tensor.requires_grad is True
    assert tensor.grad is None


def test_rejects_non_numeric_data():
    with pytest.raises(TypeError):
        Tensor(["not", "numeric"])

def test_tensor_len_returns_first_dimension():
    assert len(Tensor([1, 2, 3])) == 3


def test_tensor_len_returns_first_dimension_for_multidimensional_tensor():
    assert len(Tensor([[1, 2], [3, 4], [5, 6]])) == 3


def test_tensor_len_rejects_scalar_tensor():
    import pytest

    with pytest.raises(TypeError, match="scalar"):
        len(Tensor(5))
