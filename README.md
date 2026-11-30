# Laucaa

**Local AI Computation & Architecture Atelier**

A pure-Python toolkit for understanding, implementing, and experimenting with the fundamental building blocks of neural networks — designed from the ground up to run productively on modest hardware (CPU-only, 16 GB RAM).

> Zero budget. Zero cloud. Maximum transparency.

---

## Why Laucaa exists

Modern AI libraries are powerful but often opaque. Laucaa takes the opposite approach:

- Implement core components **from first principles**
- Keep every operation readable and inspectable
- Stay lightweight enough to run comfortably on integrated graphics / low-power CPUs
- Serve as both an educational tool and a research sandbox

It is intentionally **not** another high-level framework wrapper. It is a place to open the black box.

## Features (v0.1)

- Clean, modular neural network building blocks (`Linear`, `ReLU`, `Sequential`, etc.)
- Manual forward + backward implementations for educational clarity
- Cross-entropy and MSE losses
- SGD (with momentum) and Adam optimizers
- Lightweight data utilities and `DataLoader`
- Simple but complete training loop (`fit`)
- Working example that trains a real MLP on the two-moons dataset in seconds
- Minimal dependencies (NumPy only for core functionality)

## Quick Start

### Requirements

- Python ≥ 3.10
- NumPy ≥ 1.24

### Installation

```bash
git clone https://github.com/aryasep-a/Laucaa.git
cd Laucaa
pip install -e .
```

Or with optional visualization support:

```bash
pip install -e ".[viz]"
```

### Run the example

```bash
python examples/train_mlp_moons.py
```

You should see a small MLP train to high accuracy on the two-moons dataset within a few seconds on a typical laptop CPU.

### Minimal code example

```python
from laucaa import Sequential, Linear, ReLU, make_moons, DataLoader, fit

X, y = make_moons(n_samples=300, noise=0.1, random_state=0)
model = Sequential(
    Linear(2, 32),
    ReLU(),
    Linear(32, 2),
)
loader = DataLoader(X, y, batch_size=32)
history = fit(model, loader, epochs=30, lr=0.05, verbose=True)
```

## Project Structure

```
Laucaa/
├── laucaa/
│   ├── core/          # Tensor helpers & initializers
│   ├── nn/            # Modules and losses
│   ├── optim/         # Optimizers
│   ├── data/          # Dataset utilities & DataLoader
│   └── utils/         # Training helpers
├── examples/          # Runnable examples
├── tests/             # Unit tests
├── docs/              # Architecture & design notes
└── pyproject.toml
```

## Design Philosophy

1. **Transparency first** — Prefer explicit, readable code over clever abstractions.
2. **Resource-aware** — Everything must remain usable on the target hardware profile (Intel i3-class CPU, 16 GB RAM, integrated graphics).
3. **Educational value** — Implementations are written so a reader can understand the mathematics and computation graph.
4. **Extensible foundation** — Clean module boundaries so future work (more layers, automatic differentiation, optional PyTorch backend, experiment tracking, etc.) can be added without rewriting the core.
5. **Zero external cost** — No paid APIs, no mandatory cloud services, no heavy proprietary dependencies.

## Testing

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## Roadmap (high level)

### Short term
- More activation functions and layer types (Dropout, BatchNorm, LayerNorm)
- Convolutional layers (educational implementation)
- Better visualization utilities
- Additional classic datasets and benchmarks that stay small

### Medium term
- Optional automatic differentiation engine
- Simple experiment tracking (JSON / local files)
- Model serialization
- Optional PyTorch / JAX interop layer for hybrid workflows

### Longer term
- Small-scale transformer components (attention, etc.) for study
- Distributed / multi-process experiment runner (still local)
- Curriculum-style tutorials that teach modern AI from the inside out

## Target Environment

This project was explicitly designed and verified against:

- **CPU**: Intel Core i3-1215U (6 cores / 8 threads)
- **RAM**: 16 GB
- **GPU**: Intel UHD Graphics (integrated only)
- **OS**: Windows 64-bit (also works on Linux/macOS)
- **Budget**: $0

## License

MIT License. See `LICENSE` for details.

---

**Laucaa** is a living atelier — a place to think clearly about how intelligence is computed, one transparent layer at a time.
