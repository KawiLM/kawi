"""
Lightweight dataset utilities.
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, Iterator, Optional


def make_moons(n_samples: int = 200, noise: float = 0.1, random_state: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    if random_state is not None:
        np.random.seed(random_state)
    n = n_samples // 2
    theta = np.linspace(0, np.pi, n)
    x1 = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    x2 = np.stack([1 - np.cos(theta), 1 - np.sin(theta) - 0.5], axis=1)
    X = np.vstack([x1, x2]).astype(np.float32)
    y = np.array([0] * n + [1] * n, dtype=np.int64)
    X += noise * np.random.randn(*X.shape).astype(np.float32)
    idx = np.random.permutation(n_samples)
    return X[idx], y[idx]


def make_classification(
    n_samples: int = 300,
    n_features: int = 2,
    n_classes: int = 2,
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if random_state is not None:
        np.random.seed(random_state)
    X = []
    y = []
    samples_per_class = n_samples // n_classes
    for c in range(n_classes):
        mean = np.random.randn(n_features) * 2.0
        cov = np.eye(n_features) * 0.5
        pts = np.random.multivariate_normal(mean, cov, samples_per_class).astype(np.float32)
        X.append(pts)
        y.append(np.full(samples_per_class, c, dtype=np.int64))
    X = np.vstack(X)
    y = np.concatenate(y)
    idx = np.random.permutation(len(y))
    return X[idx], y[idx]


class DataLoader:
    def __init__(self, X: np.ndarray, y: np.ndarray, batch_size: int = 32, shuffle: bool = True):
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.n = len(X)

    def __iter__(self) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        indices = np.arange(self.n)
        if self.shuffle:
            np.random.shuffle(indices)
        for start in range(0, self.n, self.batch_size):
            end = min(start + self.batch_size, self.n)
            batch_idx = indices[start:end]
            yield self.X[batch_idx], self.y[batch_idx]

    def __len__(self) -> int:
        return (self.n + self.batch_size - 1) // self.batch_size
