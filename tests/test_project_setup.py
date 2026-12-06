from pathlib import Path
import numpy as np
import tensorforge


def test_tensorforge_package_imports():
    assert tensorforge.__file__ is not None
    assert Path(tensorforge.__file__).resolve().parent.name == "tensorforge"


def test_numpy_array_operations():
    values = np.array([1, 2, 3])
    result = values * 2
    np.testing.assert_array_equal(result, np.array([2, 4, 6]))
