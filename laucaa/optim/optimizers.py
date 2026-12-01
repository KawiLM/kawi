"""
Basic optimizers implemented from first principles.
"""

from __future__ import annotations

import numpy as np
from typing import Any, Dict, List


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

    By default weight decay is applied only to parameters with ndim >= 2
    (i.e. weight matrices, not biases). Pass decay_on_bias=True to also
    decay 1-D parameters.
    """

    def __init__(
        self,
        parameters: List[Any],
        lr: float = 0.01,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        decay_on_bias: bool = False,
    ):
        if not parameters:
            raise ValueError("parameters list cannot be empty")
        _check_positive_finite("lr", lr)
        if not np.isfinite(momentum) or not (0.0 <= momentum < 1.0):
            raise ValueError(f"momentum must be in [0, 1) and finite, got {momentum}")
        _check_nonneg_finite("weight_decay", weight_decay)

        self.parameters = list(parameters)
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.decay_on_bias = bool(decay_on_bias)
        self.velocities = [np.zeros_like(p.data) for p in self.parameters]

    def _should_decay(self, p) -> bool:
        if self.weight_decay <= 0.0:
            return False
        if self.decay_on_bias:
            return True
        return p.data.ndim >= 2

    def step(self):
        for i, p in enumerate(self.parameters):
            if p.grad is None:
                continue
            g = p.grad
            if self._should_decay(p):
                g = g + self.weight_decay * p.data
            if self.momentum > 0:
                self.velocities[i] = self.momentum * self.velocities[i] - self.lr * g
                p.data += self.velocities[i]
            else:
                p.data -= self.lr * g

    def zero_grad(self):
        for p in self.parameters:
            p.grad = None

    def state_dict(self) -> Dict[str, np.ndarray]:
        sd: Dict[str, np.ndarray] = {
            "lr": np.array(self.lr),
            "momentum": np.array(self.momentum),
            "weight_decay": np.array(self.weight_decay),
            "decay_on_bias": np.array(int(self.decay_on_bias)),
        }
        for i, v in enumerate(self.velocities):
            sd[f"velocity_{i}"] = v.copy()
        return sd

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> None:
        if "lr" in state:
            self.lr = float(state["lr"])
        if "momentum" in state:
            self.momentum = float(state["momentum"])
        if "weight_decay" in state:
            self.weight_decay = float(state["weight_decay"])
        if "decay_on_bias" in state:
            self.decay_on_bias = bool(int(state["decay_on_bias"]))
        for i in range(len(self.velocities)):
            key = f"velocity_{i}"
            if key in state:
                if state[key].shape != self.velocities[i].shape:
                    raise ValueError(
                        f"velocity_{i} shape mismatch: got {state[key].shape}, "
                        f"expected {self.velocities[i].shape}"
                    )
                self.velocities[i] = np.array(state[key], copy=True)


class Adam:
    """
    Adam optimizer (Kingma & Ba, 2014) with optional weight decay.

    Weight decay is applied as an L2 penalty added to the gradient before
    the moment updates. By default only parameters with ndim >= 2 are decayed.
    """

    def __init__(
        self,
        parameters: List[Any],
        lr: float = 0.001,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        decay_on_bias: bool = False,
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

        self.parameters = list(parameters)
        self.lr = float(lr)
        self.beta1, self.beta2 = float(b1), float(b2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.decay_on_bias = bool(decay_on_bias)
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in self.parameters]
        self.v = [np.zeros_like(p.data) for p in self.parameters]

    def _should_decay(self, p) -> bool:
        if self.weight_decay <= 0.0:
            return False
        if self.decay_on_bias:
            return True
        return p.data.ndim >= 2

    def step(self):
        self.t += 1
        for i, p in enumerate(self.parameters):
            if p.grad is None:
                continue
            g = p.grad
            if self._should_decay(p):
                g = g + self.weight_decay * p.data
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g ** 2)

            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def zero_grad(self):
        for p in self.parameters:
            p.grad = None

    def state_dict(self) -> Dict[str, np.ndarray]:
        sd: Dict[str, np.ndarray] = {
            "lr": np.array(self.lr),
            "beta1": np.array(self.beta1),
            "beta2": np.array(self.beta2),
            "eps": np.array(self.eps),
            "weight_decay": np.array(self.weight_decay),
            "decay_on_bias": np.array(int(self.decay_on_bias)),
            "t": np.array(self.t),
        }
        for i, (m, v) in enumerate(zip(self.m, self.v)):
            sd[f"m_{i}"] = m.copy()
            sd[f"v_{i}"] = v.copy()
        return sd

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> None:
        for attr in ("lr", "beta1", "beta2", "eps", "weight_decay"):
            if attr in state:
                setattr(self, attr, float(state[attr]))
        if "decay_on_bias" in state:
            self.decay_on_bias = bool(int(state["decay_on_bias"]))
        if "t" in state:
            self.t = int(state["t"])
        for i in range(len(self.m)):
            for prefix, store in (("m_", self.m), ("v_", self.v)):
                key = f"{prefix}{i}"
                if key in state:
                    if state[key].shape != store[i].shape:
                        raise ValueError(
                            f"{key} shape mismatch: got {state[key].shape}, "
                            f"expected {store[i].shape}"
                        )
                    store[i] = np.array(state[key], copy=True)
