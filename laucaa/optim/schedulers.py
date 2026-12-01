"""
Learning-rate schedulers.
"""

from __future__ import annotations

from typing import Any


class StepLR:
    """
    Decays the learning rate of each parameter group by gamma every
    step_size epochs.

    When last_epoch = -1, sets initial lr as lr.

    Parameters
    ----------
    optimizer : object with .lr attribute (SGD or Adam)
        Wrapped optimizer.
    step_size : int
        Period of learning rate decay (in epochs / calls to step()).
    gamma : float
        Multiplicative factor of learning rate decay. Default: 0.1.
    """

    def __init__(self, optimizer: Any, step_size: int, gamma: float = 0.1):
        if not hasattr(optimizer, "lr"):
            raise TypeError("optimizer must expose a mutable .lr attribute")
        if not isinstance(step_size, int) or step_size < 1:
            raise ValueError(f"step_size must be a positive integer, got {step_size}")
        if not (0.0 < gamma <= 1.0) or not (gamma == gamma):  # finite check via NaN
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")

        self.optimizer = optimizer
        self.step_size = int(step_size)
        self.gamma = float(gamma)
        self.last_epoch = 0
        self.base_lr = float(optimizer.lr)

    def step(self) -> None:
        """Advance the scheduler by one epoch and update optimizer.lr."""
        self.last_epoch += 1
        if self.last_epoch % self.step_size == 0:
            self.optimizer.lr = self.base_lr * (self.gamma ** (self.last_epoch // self.step_size))

    def state_dict(self) -> dict:
        return {
            "last_epoch": self.last_epoch,
            "base_lr": self.base_lr,
            "step_size": self.step_size,
            "gamma": self.gamma,
        }

    def load_state_dict(self, state: dict) -> None:
        self.last_epoch = int(state["last_epoch"])
        self.base_lr = float(state["base_lr"])
        self.step_size = int(state["step_size"])
        self.gamma = float(state["gamma"])
        # Restore current lr
        self.optimizer.lr = self.base_lr * (self.gamma ** (self.last_epoch // self.step_size))
