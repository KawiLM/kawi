"""
Basic optimizers implemented from first principles.
"""

from __future__ import annotations

import numpy as np
from typing import List, Any


def _check_positive_finite(name: str, value: float) -> None:
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value}")


def _check_nonneg_finite(name: str, value: float) -> None:
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative finite number, got {value}")


class SGD:
    """
    Stochastic Gradient Descent with optional momentum and weight decay.

    Weight decay is applied as an L2 penalty added to the gradient:
        grad ← grad + weight_decay * param
    before the momentum / parameter update.
    """

    def __init__(
        self,
        parameters: List[Any],
        lr: float = 0.01,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ):
        if not parameters:
            raise ValueError("parameters list cannot be empty")
        _check_positive_finite("lr", lr)
        if not np.isfinite(momentum) or not (0.0 <= momentum < 1.0):
            raise ValueError(f"momentum must be in [0, 1) and finite, got {momentum}")
        _check_nonneg_finite("weight_decay", weight_decay)

        self.parameters = parameters
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.velocities = [np.zeros_like(p.data) for p in parameters]

    def step(self):
        for i, p in enumerate(self.parameters):
            if p.grad is None:
                continue
            g = p.grad
            if self.weight_decay > 0.0:
                g = g + self.weight_decay * p.data
            if self.momentum > 0:
                self.velocities[i] = self.momentum * self.velocities[i] - self.lr * g
                p.data += self.velocities[i]
            else:
                p.data -= self.lr * g

    def zero_grad(self):
        for p in self.parameters:
            p.grad = None


class Adam:
    """
    Adam optimizer (Kingma & Ba, 2014) with optional weight decay.

    Weight decay is applied as an L2 penalty added to the gradient before
    the moment updates.
    """

    def __init__(
        self,
        parameters: List[Any],
        lr: float = 0.001,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        if not parameters:
            raise ValueError("parameters list cannot be empty")
        _check_positive_finite("lr", lr)
        if len(betas) != 2:
            raise ValueError(f"betas must be a 2-tuple, got {betas}")
        b1, b2 = betas
        if not np.isfinite(b1) or not (0.0 <= b1 < 1.0):
            raise ValueError(f"betas[0] must be in [0, 1) and finite, got {b1}")
        if not np.isfinite(b2) or not (0.0 <= b2 < 1.0):
            raise ValueError(f"betas[1] must be in [0, 1) and finite, got {b2}")
        _check_positive_finite("eps", eps)
        _check_nonneg_finite("weight_decay", weight_decay)

        self.parameters = parameters
        self.lr = float(lr)
        self.beta1, self.beta2 = float(b1), float(b2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in parameters]
        self.v = [np.zeros_like(p.data) for p in parameters]

    def step(self):
        self.t += 1
        for i, p in enumerate(self.parameters):
            if p.grad is None:
                continue
            g = p.grad
            if self.weight_decay > 0.0:
                g = g + self.weight_decay * p.data
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g ** 2)

            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def zero_grad(self):
        for p in self.parameters:
            p.grad = None
