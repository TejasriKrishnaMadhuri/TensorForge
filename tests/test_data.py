"""Tests for TensorForge dataset and data-loader utilities."""

import numpy as np
import pytest

from tensorforge.tensor import Tensor
from tensorforge.data import TensorDataset, DataLoader


def make_dataset(size=10):
    features = Tensor(np.arange(size * 2).reshape(size, 2))
    targets = Tensor(np.arange(size))
    return TensorDataset(features, targets)


def test_dataset_length():
    assert len(make_dataset(10)) == 10


def test_dataset_returns_tensor_samples():
    sample = make_dataset()[2]

    assert len(sample) == 2
    assert isinstance(sample[0], Tensor)
    assert isinstance(sample[1], Tensor)
    np.testing.assert_array_equal(sample[0].numpy(), [4, 5])
    assert sample[1].item() == 2


def test_dataset_supports_negative_indices():
    sample = make_dataset()[ -1 ]

    np.testing.assert_array_equal(sample[0].numpy(), [18, 19])
    assert sample[1].item() == 9


@pytest.mark.parametrize("index", [-11, 10])
def test_dataset_rejects_out_of_range_indices(index):
    with pytest.raises(IndexError):
        make_dataset()[index]


@pytest.mark.parametrize("index", [True, 1.5, "1"])
def test_dataset_rejects_invalid_indices(index):
    with pytest.raises(TypeError):
        make_dataset()[index]


def test_dataset_requires_at_least_one_tensor():
    with pytest.raises(ValueError):
        TensorDataset()


def test_dataset_rejects_non_tensor_components():
    with pytest.raises(TypeError):
        TensorDataset(Tensor([1, 2]), [3, 4])


def test_dataset_rejects_scalar_tensors():
    with pytest.raises(ValueError):
        TensorDataset(Tensor(1.0))


def test_dataset_requires_matching_sample_counts():
    with pytest.raises(ValueError):
        TensorDataset(Tensor([1, 2]), Tensor([1, 2, 3]))


def test_dataloader_produces_expected_batches():
    loader = DataLoader(make_dataset(10), batch_size=4)

    batches = list(loader)

    assert len(loader) == 3
    assert [len(batch[0]) for batch in batches] == [4, 4, 2]
    assert [len(batch[1]) for batch in batches] == [4, 4, 2]


def test_dataloader_preserves_feature_target_alignment():
    loader = DataLoader(make_dataset(10), batch_size=3)

    for features, targets in loader:
        np.testing.assert_array_equal(
            features.numpy()[:, 0] // 2,
            targets.numpy(),
        )


def test_dataloader_drop_last():
    loader = DataLoader(make_dataset(10), batch_size=4, drop_last=True)

    batches = list(loader)

    assert len(loader) == 2
    assert [len(batch[0]) for batch in batches] == [4, 4]


def test_dataloader_handles_empty_dataset():
    loader = DataLoader(make_dataset(0), batch_size=4)

    assert len(loader) == 0
    assert list(loader) == []


def test_dataloader_shuffle_preserves_all_samples():
    loader = DataLoader(make_dataset(20), batch_size=5, shuffle=True, seed=42)

    observed = np.concatenate(
        [targets.numpy() for _, targets in loader]
    )

    np.testing.assert_array_equal(np.sort(observed), np.arange(20))


def test_dataloader_seed_is_reproducible():
    first = DataLoader(make_dataset(30), batch_size=30, shuffle=True, seed=123)
    second = DataLoader(make_dataset(30), batch_size=30, shuffle=True, seed=123)

    np.testing.assert_array_equal(
        next(iter(first))[1].numpy(),
        next(iter(second))[1].numpy(),
    )


def test_dataloader_shuffle_advances_between_epochs():
    loader = DataLoader(make_dataset(50), batch_size=50, shuffle=True, seed=123)

    first = next(iter(loader))[1].numpy()
    second = next(iter(loader))[1].numpy()

    assert not np.array_equal(first, second)


@pytest.mark.parametrize("batch_size", [0, -1])
def test_dataloader_rejects_non_positive_batch_size(batch_size):
    with pytest.raises(ValueError):
        DataLoader(make_dataset(), batch_size=batch_size)


@pytest.mark.parametrize("batch_size", [True, 1.5, "4"])
def test_dataloader_rejects_invalid_batch_size(batch_size):
    with pytest.raises(TypeError):
        DataLoader(make_dataset(), batch_size=batch_size)


def test_dataloader_rejects_invalid_dataset():
    with pytest.raises(TypeError):
        DataLoader([1, 2, 3])


def test_dataloader_rejects_invalid_shuffle():
    with pytest.raises(TypeError):
        DataLoader(make_dataset(), shuffle=1)


def test_dataloader_rejects_invalid_drop_last():
    with pytest.raises(TypeError):
        DataLoader(make_dataset(), drop_last=1)


@pytest.mark.parametrize("seed", [True, 1.5, "42"])
def test_dataloader_rejects_invalid_seed(seed):
    with pytest.raises(TypeError):
        DataLoader(make_dataset(), seed=seed)


def test_dataloader_supports_multiple_tensors():
    dataset = TensorDataset(
        Tensor(np.arange(8)),
        Tensor(np.arange(8) + 10),
        Tensor(np.arange(8) + 20),
    )

    batches = list(DataLoader(dataset, batch_size=4))

    assert len(batches) == 2
    assert len(batches[0]) == 3
    np.testing.assert_array_equal(batches[0][2].numpy(), [20, 21, 22, 23])