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

## Features (v0.1.1)

- Clean, modular neural network building blocks (`Linear`, `ReLU`, `Sigmoid`, `Tanh`, `Softmax`, `Sequential`)
- Correct manual forward + backward implementations (including proper Softmax VJP)
- Numerically stable Cross-Entropy loss (log-sum-exp formulation)
- MSE loss
- SGD (with momentum) and Adam optimizers
- Dataset generators (`make_moons`, `make_classification`) with local RNG and proper sample counting
- `DataLoader` with validation
- Sample-weighted training / evaluation metric aggregation
- Working example that trains a real MLP on the two-moons dataset
- Expanded mathematical unit tests and numerical gradient checks
- GitHub Actions CI for Python 3.10 and 3.13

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

Development dependencies:

```bash
pip install -e ".[dev]"
```

### Run the example

```bash
python examples/train_mlp_moons.py
```

### Minimal code example

```python
from laucaa import Sequential, Linear, ReLU, make_moons, DataLoader, fit

X, y = make_moons(n_samples=300, noise=0.1, random_state=0)
model = Sequential(
    Linear(2, 32),
    ReLU(),
    Linear(32, 2),
)
loader = DataLoader(X, y, batch_size=32, random_state=0)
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
├── tests/             # Unit and mathematical tests
├── docs/              # Architecture & design notes
├── .github/workflows/ # CI
└── pyproject.toml
```

## Design Philosophy

1. **Transparency first** — Prefer explicit, readable code over clever abstractions.
2. **Mathematical correctness** — Forward and backward passes are verified against finite differences where applicable.
3. **Resource-aware** — Everything remains usable on modest hardware (Intel i3-class CPU, 16 GB RAM, integrated graphics).
4. **Educational value** — Implementations are written so a reader can understand the mathematics and computation graph.
5. **Extensible foundation** — Clean module boundaries for future work.
6. **Zero external cost** — No paid APIs, no mandatory cloud services.

## Testing

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

CI runs the full suite on Python 3.10 and 3.13 on every push and pull request to `main`.

## Current Limitations

- Manual differentiation only (no automatic differentiation engine yet)
- No convolutional, recurrent, or attention layers
- No model serialization
- Synthetic / small datasets only
- Single-device CPU execution

## License

MIT License. See `LICENSE` for details.

---

**Laucaa** is a living atelier — a place to think clearly about how intelligence is computed, one transparent layer at a time.
