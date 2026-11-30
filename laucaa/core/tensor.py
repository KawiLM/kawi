"""
Minimal educational tensor utilities built on NumPy.
"""

from __future__ import annotations

import numpy as np
from typing import Union, Tuple

ArrayLike = Union[np.ndarray, float, int, list]


def to_array(x: ArrayLike, dtype=np.float32) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x.astype(dtype, copy=False)
    return np.asarray(x, dtype=dtype)


def zeros(shape: Tuple[int, ...], dtype=np.float32) -> np.ndarray:
    return np.zeros(shape, dtype=dtype)


def ones(shape: Tuple[int, ...], dtype=np.float32) -> np.ndarray:
    return np.ones(shape, dtype=dtype)


def randn(*shape: int, dtype=np.float32) -> np.ndarray:
    return np.random.randn(*shape).astype(dtype)


def xavier_uniform(shape: Tuple[int, ...], gain: float = 1.0) -> np.ndarray:
    fan_in = shape[0] if len(shape) >= 2 else 1
    fan_out = shape[1] if len(shape) >= 2 else 1
    limit = gain * np.sqrt(6.0 / (fan_in + fan_out))
    return np.random.uniform(-limit, limit, size=shape).astype(np.float32)


def kaiming_uniform(shape: Tuple[int, ...], a: float = 0.0) -> np.ndarray:
    fan_in = shape[0] if len(shape) >= 2 else 1
    bound = np.sqrt(6.0 / ((1 + a**2) * fan_in))
    return np.random.uniform(-bound, bound, size=shape).astype(np.float32)
