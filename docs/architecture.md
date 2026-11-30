# Laucaa Architecture

## Overview

Laucaa is organized as a small, layered pure-Python package. The design prioritizes readability, mathematical correctness, and educational value while remaining practical for real experimentation on constrained hardware.

## Package Layout

```
laucaa/
├── core/           # Low-level helpers (array creation, initializers)
├── nn/             # Neural network modules and losses
│   ├── modules.py  # Linear, activations, Softmax, Sequential
│   └── losses.py   # CrossEntropyLoss (stable), MSELoss
├── optim/          # Optimizers (SGD, Adam)
├── data/           # Dataset generators and DataLoader
└── utils/          # Training loops and metrics
```

## Core Abstractions

### Module Interface

Every learnable or computational component follows the contract of `Module`:

- `forward(x)` — compute output
- `backward(grad_output)` — compute gradient w.r.t. input and accumulate parameter gradients
- `parameters()` — return list of parameter objects
- `zero_grad()` / `train()` / `eval()`

### Softmax Backward

The Softmax layer implements the correct vector-Jacobian product:

```
grad_input = s * (grad_output - sum(grad_output * s, axis=-1, keepdims=True))
```

This is verified against finite-difference numerical gradients.

### Cross-Entropy

`CrossEntropyLoss` computes the loss directly from logits using the log-sum-exp trick for numerical stability. The gradient is the standard `(softmax - one_hot) / batch_size`.

### Metric Aggregation

Training and evaluation loops accumulate loss and accuracy with sample weighting so that a smaller final batch does not receive equal weight to a full batch.

### Randomness

Dataset generators and `DataLoader` use `np.random.default_rng` and do not mutate NumPy’s global random state.

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| NumPy only (core) | Maximum portability and minimal install friction |
| Manual backward | Educational clarity + zero extra dependencies |
| Local RNG | Reproducibility without global side effects |
| Sample-weighted metrics | Correct epoch statistics with uneven batches |
| Explicit validation | Fail early with clear messages |

## Resource Profile

The example MLP (2→32→32→2) trains comfortably in well under 1 GB of RAM and finishes in a few seconds on an Intel i3-1215U class CPU.
