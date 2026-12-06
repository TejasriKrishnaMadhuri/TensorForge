"""Training and evaluation loops for TensorForge."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from numbers import Real

from tensorforge.nn.modules import Module
from tensorforge.optim.optimizer import Optimizer
from tensorforge.tensor import Tensor


Metric = Callable[[Tensor, Tensor], float | int | Tensor]


class Trainer:
    """Coordinate mini-batch training, validation, and metric tracking."""

    def __init__(
        self,
        model: Module,
        optimizer: Optimizer,
        loss_fn,
        metrics: Mapping[str, Metric] | None = None,
    ) -> None:
        if not isinstance(model, Module):
            raise TypeError("model must be a Module.")

        if not isinstance(optimizer, Optimizer):
            raise TypeError("optimizer must be an Optimizer.")

        if not callable(loss_fn):
            raise TypeError("loss_fn must be callable.")

        if metrics is not None:
            if not isinstance(metrics, Mapping):
                raise TypeError("metrics must be a mapping or None.")

            for name, metric in metrics.items():
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("Metric names must be non-empty strings.")

                if not callable(metric):
                    raise TypeError(f"Metric '{name}' must be callable.")

        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.metrics = dict(metrics or {})

    @staticmethod
    def _validate_batch(batch: object) -> tuple[Tensor, Tensor]:
        if not isinstance(batch, (tuple, list)) or len(batch) != 2:
            raise TypeError(
                "Each batch must contain exactly (features, targets)."
            )

        features, targets = batch

        if not isinstance(features, Tensor) or not isinstance(targets, Tensor):
            raise TypeError("Batch features and targets must be Tensors.")

        if features.ndim == 0 or targets.ndim == 0:
            raise ValueError("Batch tensors must have a sample dimension.")

        if len(features) == 0:
            raise ValueError("Empty batches are not supported.")

        if len(features) != len(targets):
            raise ValueError(
                "Batch features and targets must have matching sample counts."
            )

        return features, targets

    @staticmethod
    def _scalar_value(value, description: str) -> float:
        if isinstance(value, Tensor):
            if value.ndim != 0:
                raise TypeError(f"{description} must be scalar.")
            value = value.item()

        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{description} must be a real scalar.")

        result = float(value)

        if not math.isfinite(result):
            raise ValueError(f"{description} must be finite.")

        return result

    def _run_epoch(
        self,
        data_loader,
        training: bool,
    ) -> tuple[float, dict[str, float]]:
        previous_mode = self.model.training

        if training:
            self.model.train(True)
        else:
            self.model.eval()

        total_loss = 0.0
        total_samples = 0
        metric_totals = {name: 0.0 for name in self.metrics}

        try:
            for batch in data_loader:
                features, targets = self._validate_batch(batch)

                if training:
                    self.optimizer.zero_grad()

                predictions = self.model(features)
                loss = self.loss_fn(predictions, targets)

                loss_value = self._scalar_value(loss, "Loss")

                batch_size = len(features)

                batch_metrics = {}
                for name, metric in self.metrics.items():
                    batch_metrics[name] = self._scalar_value(
                        metric(predictions, targets),
                        f"Metric '{name}'",
                    )

                if training:
                    loss.backward()
                    self.optimizer.step()

                total_loss += loss_value * batch_size
                total_samples += batch_size

                for name, value in batch_metrics.items():
                    metric_totals[name] += value * batch_size

        finally:
            self.model.train(previous_mode)

        if total_samples == 0:
            mode = "training" if training else "evaluation"
            raise ValueError(f"{mode.capitalize()} loader produced no samples.")

        mean_loss = total_loss / total_samples
        mean_metrics = {
            name: total / total_samples
            for name, total in metric_totals.items()
        }

        return mean_loss, mean_metrics

    def train_epoch(self, train_loader) -> float:
        """Run one training epoch and return sample-weighted mean loss."""

        loss, _ = self._run_epoch(train_loader, training=True)
        return loss

    def evaluate(self, data_loader) -> float:
        """Evaluate mean loss without updating model parameters."""

        loss, _ = self._run_epoch(data_loader, training=False)
        return loss

    def fit(
        self,
        train_loader,
        epochs: int,
        validation_loader=None,
    ) -> dict:
        """Train for multiple epochs and return loss and metric history."""

        if isinstance(epochs, bool) or not isinstance(epochs, int):
            raise TypeError("epochs must be an integer.")

        if epochs <= 0:
            raise ValueError("epochs must be positive.")

        history = {
            "train_loss": [],
            "validation_loss": [],
            "train_metrics": {
                name: [] for name in self.metrics
            },
            "validation_metrics": {
                name: [] for name in self.metrics
            },
        }

        for _ in range(epochs):
            train_loss, train_metrics = self._run_epoch(
                train_loader,
                training=True,
            )

            history["train_loss"].append(train_loss)

            for name, value in train_metrics.items():
                history["train_metrics"][name].append(value)

            if validation_loader is None:
                history["validation_loss"].append(None)

                for name in self.metrics:
                    history["validation_metrics"][name].append(None)
            else:
                validation_loss, validation_metrics = self._run_epoch(
                    validation_loader,
                    training=False,
                )

                history["validation_loss"].append(validation_loss)

                for name, value in validation_metrics.items():
                    history["validation_metrics"][name].append(value)

        return history