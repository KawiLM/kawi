#!/usr/bin/env python3
"""
Example: Train a small MLP on the classic two-moons dataset.

This runs entirely on CPU with NumPy and finishes in a few seconds
on modest hardware.
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from laucaa import (
    Sequential,
    Linear,
    ReLU,
    make_moons,
    DataLoader,
    fit,
)


def main():
    print("=" * 60)
    print("Laucaa Example — MLP on Two Moons")
    print("=" * 60)

    X, y = make_moons(n_samples=400, noise=0.15, random_state=42)
    n_train = 320
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]

    print(f"Train samples: {len(X_train)} | Val samples: {len(X_val)}")
    print(f"Feature shape: {X_train.shape[1]} | Classes: {len(np.unique(y))}")

    model = Sequential(
        Linear(2, 32),
        ReLU(),
        Linear(32, 32),
        ReLU(),
        Linear(32, 2),
    )

    print("\nModel architecture:")
    print("  Linear(2 → 32) → ReLU → Linear(32 → 32) → ReLU → Linear(32 → 2)")

    train_loader = DataLoader(X_train, y_train, batch_size=32, shuffle=True)
    val_loader = DataLoader(X_val, y_val, batch_size=64, shuffle=False)

    print("\nTraining...")
    history = fit(
        model,
        train_loader,
        val_loader=val_loader,
        epochs=40,
        lr=0.05,
        optimizer_name="sgd",
        verbose=True,
    )

    final_train_acc = history["train_acc"][-1]
    final_val_acc = history["val_acc"][-1]
    print("\n" + "=" * 60)
    print(f"Final train accuracy: {final_train_acc:.4f}")
    print(f"Final val accuracy:   {final_val_acc:.4f}")
    print("=" * 60)

    if final_val_acc > 0.90:
        print("✓ Example completed successfully — model learned the moons.")
    else:
        print("⚠ Accuracy lower than expected.")

    return history


if __name__ == "__main__":
    main()
