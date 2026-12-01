"""
Gradient clipping utilities.
"""

from __future__ import annotations

import numpy as np
from typing import List, Optional

from laucaa.nn.modules import Parameter


def clip_grad_norm(
    parameters: List[Parameter],
    max_norm: float,
    norm_type: float = 2.0,
    eps: float = 1e-6,
) -> float:
    """
    Clip gradient norm of an iterable of parameters.

    The norm is computed over all gradients as a single concatenated vector,
    then every gradient is scaled by the same coefficient so that the total
    norm equals max_norm (if it exceeded max_norm).

    Parameters
    ----------
    parameters : list of Parameter
        Parameters whose .grad attributes will be clipped in-place.
    max_norm : float
        Maximum allowed total norm.
    norm_type : float
        Type of the used p-norm (default 2.0). Only p=2 is fully supported
        for the global vector norm calculation; other values use the
        corresponding np.linalg.norm.
    eps : float
        Small constant added to the total norm for numerical stability.

    Returns
    -------
    float
        The total norm of the gradients *before* clipping.
    """
    if max_norm <= 0 or not np.isfinite(max_norm):
        raise ValueError(f"max_norm must be positive and finite, got {max_norm}")
    if norm_type <= 0 or not np.isfinite(norm_type):
        raise ValueError(f"norm_type must be positive and finite, got {norm_type}")

    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0

    # Compute global norm
    if norm_type == 2.0:
        total_norm = float(np.sqrt(sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads)))
    else:
        total_norm = float(
            np.linalg.norm(
                np.concatenate([g.ravel().astype(np.float64) for g in grads]),
                ord=norm_type,
            )
        )

    clip_coef = max_norm / (total_norm + eps)
    if clip_coef < 1.0:
        for g in grads:
            g *= clip_coef

    return total_norm
