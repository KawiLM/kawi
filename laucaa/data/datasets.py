"""
Lightweight dataset utilities.
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, Iterator, Optional


def make_moons(
    n_samples: int = 200,
    noise: float = 0.1,
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a classic two interleaving half-circles dataset.

    Handles odd n_samples by giving the remainder to the second class.
    Uses a local RNG; does not modify NumPy's global random state.
    """
    if not isinstance(n_samples, int) or n_samples < 2:
        raise ValueError(f"n_samples must be an integer >= 2, got {n_samples}")
    if noise < 0:
        raise ValueError(f"noise must be non-negative, got {noise}")

    rng = np.random.default_rng(random_state)

    n1 = n_samples // 2
    n2 = n_samples - n1

    theta1 = np.linspace(0, np.pi, n1, endpoint=True)
    theta2 = np.linspace(0, np.pi, n2, endpoint=True)

    x1 = np.stack([np.cos(theta1), np.sin(theta1)], axis=1)
    x2 = np.stack([1 - np.cos(theta2), 1 - np.sin(theta2) - 0.5], axis=1)

    X = np.vstack([x1, x2]).astype(np.float32)
    y = np.array([0] * n1 + [1] * n2, dtype=np.int64)

    if noise > 0:
        X += noise * rng.standard_normal(size=X.shape).astype(np.float32)

    idx = rng.permutation(n_samples)
    return X[idx], y[idx]


def make_classification(
    n_samples: int = 300,
    n_features: int = 2,
    n_classes: int = 2,
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate isotropic Gaussian blobs for multi-class classification.

    Handles remainders when n_samples is not divisible by n_classes.
    Uses a local RNG; does not modify NumPy's global random state.
    """
    if not isinstance(n_samples, int) or n_samples < n_classes:
        raise ValueError(
            f"n_samples must be an integer >= n_classes ({n_classes}), got {n_samples}"
        )
    if not isinstance(n_features, int) or n_features < 1:
        raise ValueError(f"n_features must be a positive integer, got {n_features}")
    if not isinstance(n_classes, int) or n_classes < 2:
        raise ValueError(f"n_classes must be an integer >= 2, got {n_classes}")

    rng = np.random.default_rng(random_state)

    base = n_samples // n_classes
    remainder = n_samples % n_classes
    counts = [base + (1 if c < remainder else 0) for c in range(n_classes)]

    X_list = []
    y_list = []
    for c, count in enumerate(counts):
        mean = rng.standard_normal(n_features) * 2.0
        cov = np.eye(n_features) * 0.5
        pts = rng.multivariate_normal(mean, cov, size=count).astype(np.float32)
        X_list.append(pts)
        y_list.append(np.full(count, c, dtype=np.int64))

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    idx = rng.permutation(n_samples)
    return X[idx], y[idx]


class DataLoader:
    """Minimal batch iterator with basic validation."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int = 32,
        shuffle: bool = True,
        random_state: Optional[int] = None,
    ):
        if not isinstance(X, np.ndarray) or not isinstance(y, np.ndarray):
            raise TypeError("X and y must be numpy.ndarray")
        if len(X) != len(y):
            raise ValueError(f"X and y must have the same length, got {len(X)} and {len(y)}")
        if len(X) == 0:
            raise ValueError("Dataset cannot be empty")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size}")

        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.n = len(X)
        self._rng = np.random.default_rng(random_state)

    def __iter__(self) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        indices = np.arange(self.n)
        if self.shuffle:
            self._rng.shuffle(indices)
        for start in range(0, self.n, self.batch_size):
            end = min(start + self.batch_size, self.n)
            batch_idx = indices[start:end]
            yield self.X[batch_idx], self.y[batch_idx]

    def __len__(self) -> int:
        return (self.n + self.batch_size - 1) // self.batch_size
