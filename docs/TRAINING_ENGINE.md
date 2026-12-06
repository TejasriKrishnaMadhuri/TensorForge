# TensorForge Training Engine

## Overview

TensorForge provides a mini-batch data pipeline and a training engine for models built with its Module abstraction.

## TensorDataset

`TensorDataset(*tensors)` combines one or more tensors into a dataset.

- Requires at least one Tensor.
- Rejects scalar tensors.
- Requires matching sample counts.
- Supports integer indexing and negative indices.
- Returns a tuple containing the selected sample tensors.

## DataLoader

`DataLoader(dataset, batch_size=32, shuffle=False, drop_last=False, seed=None)` creates mini-batches.

- Supports configurable batch sizes.
- Supports optional shuffling.
- Supports reproducible shuffling with a seed.
- Supports dropping an incomplete final batch.
- Provides the number of batches through `len(loader)`.

## Trainer

`Trainer(model, optimizer, loss_fn, metrics=None)` coordinates training and evaluation.

### train_epoch

Runs one training epoch and returns the sample-weighted average loss.

### evaluate

Runs evaluation and returns the sample-weighted average loss. The model's previous training/evaluation mode is restored afterward.

### fit

`fit(train_loader, epochs, validation_loader=None)` runs multiple epochs and returns a history dictionary containing:

- `train_loss`
- `validation_loss`
- `train_metrics`
- `validation_metrics`

Validation entries are `None` when no validation loader is supplied.

## Accuracy Metric

`accuracy(predictions, targets)` supports:

- Binary classification using probability predictions and matching binary targets.
- Multiclass classification using `(batch, classes)` logits and integer class targets.

## Example

Run the end-to-end regression example from the repository root:

    python examples/train_regression.py

It trains a linear model to approximate `y = 3x + 1.5` using mini-batches, Adam and a validation dataset.

## Current Scope and Limitations

- Evaluation currently builds an autograd graph; a no-gradient execution mode is not yet implemented.
- Accuracy supports binary and multiclass classification, not multilabel classification.
- The training engine expects re-iterable data loaders.
- The framework is educational and experimental.

## Verification

Run the complete test suite:

    python -m pytest

Run the regression example:

    python examples/train_regression.py