# TensorForge CPU Benchmarks

## Overview

TensorForge includes a lightweight benchmark suite measuring tensor operations, automatic differentiation, neural-network components, attention, and Transformer forward execution.

These measurements establish a local performance baseline. They do not claim superiority over established deep-learning frameworks.

## Environment

| Property | Value |
|---|---|
| Operating system | Windows 11 (10.0.26300) |
| Python | 3.12.16 |
| NumPy | 2.5.5 |
| Execution device | CPU |
| Random seed | 42 |

## Methodology

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe benchmarks\benchmark_tensorforge.py
```

Each operation uses:
- 2 warm-up runs
- 5 measurement rounds
- 5 iterations per round (3 for Transformer forward)
- Median and minimum per-operation latency
- time.perf_counter() for elapsed-time measurement

The reported median is the median of the per-round average latencies.

## Workloads and Results

Measurements from the recorded execution:

| Operation | Workload | Median latency | Minimum latency |
|---|---|---:|---:|
| Tensor addition | 64 x 64 | 0.0106 ms | 0.0106 ms |
| Matrix multiplication | 64 x 64 | 0.0655 ms | 0.0616 ms |
| Autograd backward | 64 x 64 | 0.2943 ms | 0.2819 ms |
| Linear forward | 16 x 32 to 16 x 64 | 0.0498 ms | 0.0408 ms |
| Scaled dot-product attention | B=2, H=2, T=16, Dh=8 | 0.1190 ms | 0.1140 ms |
| Transformer forward | B=2, T=16, V=32 | 1.6136 ms | 1.3451 ms |


## Interpretation

- Basic tensor operations complete quickly for these small workloads.
- Backward propagation takes longer because it constructs and traverses an autograd graph.
- Attention and Transformer measurements include framework operations and Python overhead.
- Transformer timing covers forward execution only, not training or backward propagation.

## Limitations

- Results represent one Windows CPU environment and one execution session.
- System load, processor characteristics, Python, and NumPy versions affect measurements.
- Small tensor sizes emphasize Python and framework overhead.
- No comparison against PyTorch, TensorFlow, or other frameworks is performed.
- GPU performance, memory consumption, large-scale throughput, and large-model behavior are not measured.
- These measurements are baselines, not performance guarantees.

## Reproducibility

The benchmark uses a fixed NumPy random seed and reports its runtime configuration. Re-run the script on the target machine to obtain updated measurements.

Benchmark implementation: `benchmarks/benchmark_tensorforge.py`.
