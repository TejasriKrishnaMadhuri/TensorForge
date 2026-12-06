"""Tests for automatic differentiation utilities."""

import numpy as np
import pytest

from tensorforge.autograd.utils import unbroadcast


def test_unbroadcast_matrix_to_vector():
    gradient = np.ones((2, 3))
    result = unbroadcast(gradient, (3,))
    np.testing.assert_array_equal(result, [2, 2, 2])


def test_unbroadcast_matrix_to_scalar():
    gradient = np.ones((2, 3))
    result = unbroadcast(gradient, ())
    np.testing.assert_array_equal(result, 6.0)


def test_unbroadcast_singleton_dimension():
    gradient = np.ones((4, 3))
    result = unbroadcast(gradient, (1, 3))
    np.testing.assert_array_equal(result, [[4, 4, 4]])


def test_unbroadcast_preserves_matching_shape():
    gradient = np.arange(6).reshape(2, 3)
    result = unbroadcast(gradient, (2, 3))
    np.testing.assert_array_equal(result, gradient)


def test_unbroadcast_rejects_incompatible_shape():
    with pytest.raises(ValueError):
        unbroadcast(np.ones((2, 3)), (4,))