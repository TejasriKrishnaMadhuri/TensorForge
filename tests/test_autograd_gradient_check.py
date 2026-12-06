import numpy as np

from tensorforge import Tensor


def assert_gradients_match_finite_differences(function, *values):
    """Compare analytical gradients with central finite differences."""
    epsilon = 1e-6
    tensors = [
        Tensor(value.copy(), requires_grad=True)
        for value in values
    ]

    output = function(*tensors)
    assert output.size == 1, "Gradient-check objective must be scalar."
    output.backward()

    for argument_index, original in enumerate(values):
        numerical = np.zeros_like(original, dtype=np.float64)

        for index in np.ndindex(original.shape):
            positive = original.copy()
            negative = original.copy()

            positive[index] += epsilon
            negative[index] -= epsilon

            positive_args = [
                Tensor(positive if i == argument_index else value)
                for i, value in enumerate(values)
            ]
            negative_args = [
                Tensor(negative if i == argument_index else value)
                for i, value in enumerate(values)
            ]

            positive_value = function(*positive_args).item()
            negative_value = function(*negative_args).item()

            numerical[index] = (
                positive_value - negative_value
            ) / (2.0 * epsilon)

        assert tensors[argument_index].grad is not None
        np.testing.assert_allclose(
            tensors[argument_index].grad.numpy(),
            numerical,
            rtol=2e-5,
            atol=2e-6,
        )


def test_gradient_check_composite_arithmetic():
    x = np.array([0.7, 1.2, 2.1])
    y = np.array([1.4, 2.3, 3.2])

    def objective(a, b):
        return ((a * b) + (a ** 2) / (b + 3.0)).sum()

    assert_gradients_match_finite_differences(objective, x, y)


def test_gradient_check_broadcasting():
    x = np.array([[0.5], [1.5]])
    y = np.array([[0.8, 1.2, 1.7]])

    def objective(a, b):
        return ((a + b) ** 2).sum()

    assert_gradients_match_finite_differences(objective, x, y)


def test_gradient_check_matrix_multiplication():
    a = np.array([
        [0.5, 1.2, 0.8],
        [1.1, 0.7, 1.4],
    ])
    b = np.array([
        [0.9, 1.3],
        [1.5, 0.6],
        [0.8, 1.7],
    ])
    weights = Tensor(np.array([
        [0.7, 1.1],
        [1.3, 0.8],
    ]))

    def objective(left, right):
        return ((left @ right) * weights).sum()

    assert_gradients_match_finite_differences(objective, a, b)


def test_gradient_check_reductions():
    x = np.array([
        [0.5, 1.2, 2.0],
        [1.1, 0.8, 1.7],
    ])

    def objective(a):
        return (a.mean(axis=1, keepdims=True) ** 2).sum()

    assert_gradients_match_finite_differences(objective, x)


def test_gradient_check_shape_operations():
    x = np.array([
        [0.5, 1.2],
        [1.1, 0.8],
        [1.7, 2.3],
    ])
    weights = Tensor(np.array([
        [0.7, 1.1, 1.4],
        [1.3, 0.8, 1.6],
    ]))

    def objective(a):
        return (a.reshape(3, 2).transpose(1, 0) * weights).sum()

    assert_gradients_match_finite_differences(objective, x)