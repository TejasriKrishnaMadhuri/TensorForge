# TensorForge

A lightweight deep-learning framework built from scratch in Python, using NumPy for numerical computation. TensorForge implements tensor operations, reverse-mode automatic differentiation, neural-network components, optimizers, a training engine, and a small GPT-style Transformer language model.

## Features

### Tensor engine and automatic differentiation
- NumPy-backed Tensor objects with arithmetic, broadcasting, matrix multiplication, reductions, and shape transformations.
- Reverse-mode automatic differentiation with computational graphs, gradient accumulation, and backward propagation.
- NumPy ufunc interoperability.

### Neural-network components
- Parameter and Module abstractions with parameter registration and train/evaluation modes.
- Linear layers, Sequential containers, ReLU, Sigmoid, Tanh, and GELU.
- Mean Squared Error, Binary Cross-Entropy, and Cross-Entropy losses.
- Token embeddings, sinusoidal positional encoding, LayerNorm, and feed-forward networks.
- Scaled dot-product causal attention and multi-head attention.
- Pre-LayerNorm Transformer decoder blocks and a configurable Transformer language model.

### Optimization and training
- SGD with momentum and weight decay.
- Adam with bias correction and per-parameter optimizer state.
- TensorDataset and mini-batch DataLoader with deterministic shuffling.
- Training and validation loops, loss history, and accuracy metrics.

## Requirements

- Python 3.12 or newer
- NumPy 2.0 or newer
- pytest 9 or newer for development and testing
- Streamlit 1.40 or newer for the optional Playground dashboard

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"

# Optional dashboard dependency
python -m pip install -e ".[dashboard]"
```



## TensorForge Playground

Launch the interactive Streamlit dashboard from the repository root:

```powershell
python -m streamlit run app/streamlit_app.py
```

The Playground contains six sections:

- **Overview** - framework capabilities and implementation stack.
- **Tensor Laboratory** - tensor operations, broadcasting, and gradients.
- **Training Laboratory** - regression and Transformer training.
- **Model Explorer** - architecture, module, and parameter inspection.
- **Benchmark Centre** - six live CPU benchmarks.
- **Technical Overview** - architecture and implementation details.

The dashboard executes the actual TensorForge implementation. Training and benchmark results are generated at runtime.
## Examples

Train a regression model:

```powershell
python examples/train_regression.py
```

Train a small Transformer language model on a synthetic next-token pattern:

```powershell
python examples/train_transformer.py
```

The Transformer example demonstrates next-token training on a small synthetic repeating sequence. It is an educational demonstration, not a general-purpose language model.

## Tests

Run the complete test suite:

```powershell
python -m pytest -v
```

The latest recorded full-suite result is 414 passing tests.

## Benchmarks

Run the CPU benchmark suite:

```powershell
python benchmarks/benchmark_tensorforge.py
```

The suite measures tensor addition, matrix multiplication, autograd backward propagation, Linear forward execution, causal attention, and Transformer forward execution.

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the recorded measurements, methodology, and limitations.

## Documentation

- [Training Engine](docs/TRAINING_ENGINE.md)
- [Transformer Architecture and Training](docs/TRANSFORMER.md)
- [CPU Benchmarks](docs/BENCHMARKS.md)

## Project Structure

```text
TensorForge/
|-- app/                Streamlit Playground
|-- src/tensorforge/    Framework implementation
|-- tests/              Automated test suite
|-- examples/           Regression and Transformer examples
|-- benchmarks/         CPU benchmark suite
|-- docs/               Technical documentation
|-- pyproject.toml      Package and development configuration
|-- README.md
```

## Scope and Limitations

TensorForge is an educational framework intended to demonstrate the internal mechanics of deep-learning systems. It uses NumPy for numerical operations and currently targets CPU execution.

It is not a production replacement for established frameworks. It does not currently provide GPU acceleration, distributed training, a general-purpose tokenizer, or a production-scale language-model training pipeline.

## License

TensorForge is distributed under the MIT License. See [LICENSE](LICENSE).

## Development Status

The tensor engine, reverse-mode automatic differentiation, neural-network components, losses, optimizers, data pipeline, training engine, Transformer components, decoder language model, integration examples, and CPU benchmarks have been implemented.

The Streamlit Playground includes six sections, an architecture-flow overview, interactive gradient visualization, and neural-network architecture views. The complete automated test suite passes with 414 tests, and the dashboard has been launched and visually reviewed.
