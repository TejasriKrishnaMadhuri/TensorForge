"""Small, reproducible CPU benchmarks for TensorForge."""

from __future__ import annotations

import platform
import statistics
import time

import numpy as np

from tensorforge.tensor import Tensor
from tensorforge.nn import (
    Linear,
    ScaledDotProductAttention,
    TransformerLanguageModel,
)


WARMUP_RUNS = 2
REPEATS = 5
ITERATIONS = 5


def benchmark(name, operation, iterations=ITERATIONS):
    """Measure repeated operation latency and report median/minimum."""
    for _ in range(WARMUP_RUNS):
        operation()

    measurements = []

    for _ in range(REPEATS):
        start = time.perf_counter()

        for _ in range(iterations):
            operation()

        elapsed = time.perf_counter() - start
        measurements.append(elapsed / iterations * 1000.0)

    median_ms = statistics.median(measurements)
    minimum_ms = min(measurements)

    print(
        f"{name:<34}"
        f"median: {median_ms:>10.4f} ms"
        f"   min: {minimum_ms:>10.4f} ms"
    )


def main():
    rng = np.random.default_rng(42)

    print("=" * 76)
    print("TensorForge CPU Benchmark")
    print("=" * 76)
    print(f"Python:       {platform.python_version()}")
    print(f"Platform:     {platform.platform()}")
    print(f"NumPy:        {np.__version__}")
    print(f"Warm-ups:     {WARMUP_RUNS}")
    print(f"Repeats:      {REPEATS}")
    print(f"Iterations:   {ITERATIONS}")
    print()

    left = Tensor(rng.normal(size=(64, 64)))
    right = Tensor(rng.normal(size=(64, 64)))

    benchmark("Tensor addition", lambda: left + right)
    benchmark("Matrix multiplication", lambda: left @ right)

    def backward_pass():
        values = Tensor(rng.normal(size=(64, 64)), requires_grad=True)
        loss = (values * values).mean()
        loss.backward()

    benchmark("Autograd backward", backward_pass)

    linear = Linear(32, 64)
    linear_input = Tensor(rng.normal(size=(16, 32)))

    benchmark("Linear forward", lambda: linear(linear_input))

    attention = ScaledDotProductAttention(causal=True)
    query = Tensor(rng.normal(size=(2, 2, 16, 8)))
    key = Tensor(rng.normal(size=(2, 2, 16, 8)))
    value = Tensor(rng.normal(size=(2, 2, 16, 8)))

    benchmark(
        "Scaled dot-product attention",
        lambda: attention(query, key, value),
    )

    model = TransformerLanguageModel(
        vocab_size=32,
        embedding_dim=16,
        num_heads=2,
        num_layers=1,
        max_length=16,
        feedforward_dim=32,
        seed=42,
    )
    tokens = Tensor(rng.integers(0, 32, size=(2, 16)))

    benchmark(
        "Transformer forward",
        lambda: model(tokens),
        iterations=3,
    )

    print()
    print("Notes:")
    print("- Measurements are local CPU timings, not cross-framework comparisons.")
    print("- Results depend on hardware, operating system, and system load.")
    print("- Small workloads emphasize framework and Python overhead.")
    print("- No GPU acceleration or production optimization is claimed.")


if __name__ == "__main__":
    main()