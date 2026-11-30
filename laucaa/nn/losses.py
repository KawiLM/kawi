"""
Common loss functions with manual backward passes.
"""

from __future__ import annotations

import numpy as np


class CrossEntropyLoss:
    """
    Cross-entropy loss for multi-class classification.
    Combines LogSoftmax + NLL for numerical stability.
    """

    def __init__(self):
        self._cache = {}

    def __call__(self, logits: np.ndarray, targets: np.ndarray) -> float:
        return self.forward(logits, targets)

    def forward(self, logits: np.ndarray, targets: np.ndarray) -> float:
        batch_size = logits.shape[0]
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        log_probs = np.log(probs + 1e-12)

        correct_log_probs = log_probs[np.arange(batch_size), targets]
        loss = -np.mean(correct_log_probs)

        self._cache["probs"] = probs
        self._cache["targets"] = targets
        self._cache["batch_size"] = batch_size
        return float(loss)

    def backward(self) -> np.ndarray:
        probs = self._cache["probs"]
        targets = self._cache["targets"]
        batch_size = self._cache["batch_size"]

        grad = probs.copy()
        grad[np.arange(batch_size), targets] -= 1.0
        grad /= batch_size
        return grad


class MSELoss:
    def __init__(self):
        self._cache = {}

    def __call__(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        return self.forward(predictions, targets)

    def forward(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        diff = predictions - targets
        loss = np.mean(diff ** 2)
        self._cache["diff"] = diff
        self._cache["n"] = predictions.size
        return float(loss)

    def backward(self) -> np.ndarray:
        return (2.0 / self._cache["n"]) * self._cache["diff"]
