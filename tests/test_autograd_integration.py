import numpy as np

from tensorforge import Tensor


def test_mixed_graph_with_shared_branches():
    x = Tensor([1.0, 2.0], requires_grad=True)
    matrix = Tensor([[2.0, 1.0], [1.0, 3.0]])

    branch_a = x * x
    branch_b = x @ matrix
    output = branch_a.sum() + branch_b.sum()

    output.backward()

    np.testing.assert_allclose(x.grad.numpy(), [5.0, 8.0])


def test_broadcasting_reduction_and_nonlinear_graph():
    x = Tensor([[1.0], [2.0]], requires_grad=True)
    bias = Tensor([[0.5, 1.0, 1.5]], requires_grad=True)

    output = ((x + bias) ** 2).mean()
    output.backward()

    np.testing.assert_allclose(
        x.grad.numpy(),
        [[2.0], [3.0]],
    )
    np.testing.assert_allclose(
        bias.grad.numpy(),
        [[1.3333333333333333, 1.6666666666666667, 2.0]],
    )


def test_shape_matmul_and_mean_graph():
    x = Tensor(
        [[1.0, 2.0], [3.0, 4.0]],
        requires_grad=True,
    )
    weights = Tensor([[2.0, 1.0], [1.0, 3.0]])

    output = x.reshape(4).reshape(2, 2).transpose() @ weights
    output.mean().backward()

    np.testing.assert_allclose(
        x.grad.numpy(),
        [[0.75, 0.75], [1.0, 1.0]],
    )


def test_multiple_paths_accumulate_into_shared_leaf():
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)

    first = (x * 2.0).sum()
    second = (x ** 2).mean()
    third = (x + 4.0).sum()

    output = first + second + third
    output.backward()

    expected = np.array([2.0, 2.0, 2.0])
    expected += np.array([2.0, 4.0, 6.0]) / 3.0
    expected += np.array([1.0, 1.0, 1.0])

    np.testing.assert_allclose(x.grad.numpy(), expected)

def test_repeated_backward_on_same_graph_accumulates_leaf_gradients():
    x = Tensor(3.0, requires_grad=True)
    output = x * x

    output.backward()
    assert np.isclose(x.grad.item(), 6.0)

    output.backward()
    assert np.isclose(x.grad.item(), 12.0)

    # The intermediate output gradient must be reset and reseeded.
    assert np.isclose(output.grad.item(), 1.0)


def test_reused_shared_subgraph_accumulates_correctly():
    x = Tensor(2.0, requires_grad=True)
    shared = x * x
    output = shared + shared * 3.0

    output.backward()

    # d(shared + 3*shared)/dx = 4*x*2?
    # More directly: output = 4*x^2, so derivative = 8*x.
    assert np.isclose(x.grad.item(), 16.0)