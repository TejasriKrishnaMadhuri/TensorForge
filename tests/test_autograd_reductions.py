import numpy as np
from tensorforge import Tensor


def test_mean_all_elements_gradient():
    x = Tensor([[1., 2., 3.], [4., 5., 6.]], requires_grad=True)
    x.mean().backward()
    np.testing.assert_allclose(x.grad.numpy(), np.full((2, 3), 1. / 6.))


def test_mean_axis_zero_gradient():
    x = Tensor([[1., 2., 3.], [4., 5., 6.]], requires_grad=True)
    x.mean(axis=0).backward(np.array([2., 4., 6.]))
    np.testing.assert_allclose(x.grad.numpy(), [[1., 2., 3.], [1., 2., 3.]])


def test_mean_axis_one_keepdims_gradient():
    x = Tensor([[1., 2., 3.], [4., 5., 6.]], requires_grad=True)
    x.mean(axis=1, keepdims=True).backward(np.array([[2.], [3.]]))
    np.testing.assert_allclose(x.grad.numpy(), [[2./3]*3, [1.]*3])


def test_mean_tuple_axes_gradient():
    x = Tensor(np.ones((2, 3, 4)), requires_grad=True)
    x.mean(axis=(0, 2)).backward(np.array([2., 5., 7.]))
    expected = np.broadcast_to(
        np.array([2., 5., 7.])[None, :, None] / 8,
        (2, 3, 4),
    )
    np.testing.assert_allclose(x.grad.numpy(), expected)


def test_mean_negative_axis_gradient():
    x = Tensor(np.ones((2, 3, 4)), requires_grad=True)
    x.mean(axis=-1).backward(np.ones((2, 3)))
    np.testing.assert_allclose(x.grad.numpy(), np.full((2, 3, 4), 0.25))


def test_mean_axis_empty_tuple_gradient():
    x = Tensor([[1., 2.], [3., 4.]], requires_grad=True)
    x.mean(axis=()).backward(np.ones((2, 2)))
    np.testing.assert_allclose(x.grad.numpy(), np.ones((2, 2)))
def test_max_global_ties_split_gradient_equally():
    x = Tensor([[1., 4., 4.], [2., 4., 0.]], requires_grad=True)
    x.max().backward()
    expected = np.array([[0., 1./3, 1./3], [0., 1./3, 0.]])
    np.testing.assert_allclose(x.grad.numpy(), expected)


def test_min_axis_ties_split_nonuniform_gradient():
    x = Tensor([[1., 1., 3.], [0., 2., 0.]], requires_grad=True)
    x.min(axis=1).backward(np.array([3., 4.]))
    expected = np.array([[1.5, 1.5, 0.], [2., 0., 2.]])
    np.testing.assert_allclose(x.grad.numpy(), expected)


def test_max_axis_keepdims_gradient():
    x = Tensor([[1., 5., 5.], [4., 2., 3.]], requires_grad=True)
    x.max(axis=1, keepdims=True).backward(np.array([[6.], [8.]]))
    expected = np.array([[0., 3., 3.], [8., 0., 0.]])
    np.testing.assert_allclose(x.grad.numpy(), expected)


def test_min_tuple_axes_gradient():
    x = Tensor(np.ones((2, 3, 2)), requires_grad=True)
    x.min(axis=(0, 2)).backward(np.array([4., 8., 12.]))
    expected = np.broadcast_to(
        np.array([1., 2., 3.])[None, :, None],
        (2, 3, 2),
    )
    np.testing.assert_allclose(x.grad.numpy(), expected)


def test_max_negative_axis_gradient():
    x = Tensor(np.array([[1., 3., 2.], [4., 2., 4.]]), requires_grad=True)
    x.max(axis=-1).backward(np.array([2., 6.]))
    expected = np.array([[0., 2., 0.], [3., 0., 3.]])
    np.testing.assert_allclose(x.grad.numpy(), expected)


def test_min_axis_empty_tuple_gradient_is_identity():
    x = Tensor([[1., 2.], [3., 4.]], requires_grad=True)
    x.min(axis=()).backward(np.array([[2., 3.], [4., 5.]]))
    np.testing.assert_allclose(x.grad.numpy(), [[2., 3.], [4., 5.]])
def test_reshape_backward_restores_original_shape():
    x = Tensor(np.arange(6., dtype=float).reshape(2, 3), requires_grad=True)
    x.reshape(3, 2).backward(np.arange(6., dtype=float).reshape(3, 2))
    np.testing.assert_allclose(x.grad.numpy(), np.arange(6.).reshape(2, 3))


def test_reshape_accepts_tuple_shape_and_inferred_dimension():
    x = Tensor(np.arange(6., dtype=float).reshape(2, 3), requires_grad=True)
    x.reshape((3, -1)).backward(np.ones((3, 2)))
    np.testing.assert_allclose(x.grad.numpy(), np.ones((2, 3)))


def test_flatten_backward_restores_original_shape():
    x = Tensor(np.arange(24., dtype=float).reshape(2, 3, 4), requires_grad=True)
    x.flatten().backward(np.arange(24., dtype=float))
    np.testing.assert_allclose(
        x.grad.numpy(), np.arange(24., dtype=float).reshape(2, 3, 4)
    )


def test_transpose_default_backward_restores_original_axes():
    x = Tensor(np.arange(24., dtype=float).reshape(2, 3, 4), requires_grad=True)
    seed = np.arange(24., dtype=float).reshape(4, 3, 2)
    x.transpose().backward(seed)
    np.testing.assert_allclose(x.grad.numpy(), np.transpose(seed))


def test_transpose_permutation_backward_uses_inverse_permutation():
    x = Tensor(np.arange(24., dtype=float).reshape(2, 3, 4), requires_grad=True)
    seed = np.arange(24., dtype=float).reshape(3, 4, 2)
    x.transpose(1, 2, 0).backward(seed)
    np.testing.assert_allclose(
        x.grad.numpy(), np.transpose(seed, axes=(2, 0, 1))
    )


def test_transpose_tuple_axes_and_T_property_backward():
    x = Tensor(np.arange(6., dtype=float).reshape(2, 3), requires_grad=True)
    x.transpose((1, 0)).backward(np.array([[1., 2.], [3., 4.], [5., 6.]]))
    np.testing.assert_allclose(
        x.grad.numpy(), np.array([[1., 3., 5.], [2., 4., 6.]])
    )

    y = Tensor(np.arange(6., dtype=float).reshape(2, 3), requires_grad=True)
    y.T.backward(np.ones((3, 2)))
    np.testing.assert_allclose(y.grad.numpy(), np.ones((2, 3)))