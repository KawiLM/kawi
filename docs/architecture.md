# Laucaa Architecture

## Overview

Laucaa is organized as a small, layered pure-Python package. The design prioritizes readability and educational value while remaining practical for real experimentation on constrained hardware.

## Package Layout

```
laucaa/
├── core/           # Low-level helpers (array creation, initializers)
├── nn/             # Neural network modules and losses
│   ├── modules.py  # Linear, activations, Sequential
│   └── losses.py   # CrossEntropyLoss, MSELoss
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

### Manual Differentiation

v0.1 uses **manual reverse-mode differentiation**. Each module implements its own `backward` method. This is intentional for educational clarity and zero extra dependencies.

### Data Flow in Training

```
DataLoader → batch (X, y)
     ↓
model.forward(X) → logits
     ↓
loss_fn.forward(logits, y) → scalar loss
     ↓
loss_fn.backward() → grad_logits
     ↓
model.backward(grad_logits) → parameter .grad attributes filled
     ↓
optimizer.step() → parameters updated
```

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| NumPy only (core) | Maximum portability and minimal install friction |
| Manual backward | Educational clarity + zero extra dependencies |
| Simple Module API | Easy to extend with new layers |
| No GPU code in v0.1 | Target hardware has only integrated graphics |
| Synthetic + small data first | Guarantees the examples always run offline and quickly |

## Resource Profile

The example MLP (2→32→32→2) trains comfortably in well under 1 GB of RAM and finishes in a few seconds on an Intel i3-1215U class CPU.
