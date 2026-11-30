"""
Common loss functions with manual backward passes.
"""

from __future__ import annotations

import numpy as np
from typing import Optional


class CrossEntropyLoss:
    """
    Numerically stable multi-class cross-entropy loss.

    Computes loss directly from logits using the log-sum-exp trick:
        loss = mean( logsumexp(logits) - logits[targets] )

    Gradient w.r.t. logits is (softmax(logits) - one_hot(targets)) / batch_size.
    """

    def __init__(self):
        self._cache = {}

    def __call__(self, logits: np.ndarray, targets: np.ndarray) -> float:
        return self.forward(logits, targets)

    def forward(self, logits: np.ndarray, targets: np.ndarray) -> float:
        if logits.ndim != 2:
            raise ValueError(f"logits must be 2D (batch, num_classes), got shape {logits.shape}")
        if targets.ndim != 1:
            raise ValueError(f"targets must be 1D integer class indices, got shape {targets.shape}")
        batch_size, num_classes = logits.shape
        if targets.shape[0] != batch_size:
            raise ValueError(
                f"targets length {targets.shape[0]} does not match batch size {batch_size}"
            )
        if not np.issubdtype(targets.dtype, np.integer):
            raise TypeError(f"targets must be integer dtype, got {targets.dtype}")
        if np.any(targets < 0) or np.any(targets >= num_classes):
            raise ValueError(
                f"targets contain invalid class indices; valid range is [0, {num_classes})"
            )

        # Numerically stable log-softmax via log-sum-exp
        max_logits = np.max(logits, axis=1, keepdims=True)
        shifted = logits - max_logits
        log_sum_exp = max_logits.squeeze(1) + np.log(np.sum(np.exp(shifted), axis=1))
        log_probs = logits - log_sum_exp[:, None]

        correct_log_probs = log_probs[np.arange(batch_size), targets]
        loss = -np.mean(correct_log_probs)

        probs = np.exp(log_probs)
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
    """Mean Squared Error loss."""

    def __init__(self):
        self._cache = {}

    def __call__(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        return self.forward(predictions, targets)

    def forward(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        if predictions.shape != targets.shape:
            raise ValueError(
                f"predictions shape {predictions.shape} does not match targets shape {targets.shape}"
            )
        diff = predictions - targets
        loss = np.mean(diff ** 2)
        self._cache["diff"] = diff
        self._cache["n"] = predictions.size
        return float(loss)

    def backward(self) -> np.ndarray:
        return (2.0 / self._cache["n"]) * self._cache["diff"]
