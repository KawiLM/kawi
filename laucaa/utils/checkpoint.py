"""
Simple model checkpoint utilities (NumPy .npy based).
"""

from __future__ import annotations

import numpy as np
from typing import Any, Dict, Optional
from pathlib import Path
from laucaa.nn.modules import Module


def save_checkpoint(
    path: str,
    model: Module,
    *,
    epoch: Optional[int] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Save model parameters (and optional metadata) to a .npy file.

    The file stores a Python dict with at least the key "model_state".
    """
    payload: Dict[str, Any] = {"model_state": model.state_dict()}
    if epoch is not None:
        payload["epoch"] = int(epoch)
    if extra is not None:
        payload["extra"] = extra
    out = path if path.endswith(".npy") else path + ".npy"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.save(out, payload, allow_pickle=True)


def load_checkpoint(
    path: str,
    model: Module,
    *,
    strict: bool = True,
) -> Dict[str, Any]:
    """
    Load a checkpoint previously written by save_checkpoint into `model`.

    Returns the full payload dict (may contain epoch, extra).
    """
    p = path if path.endswith(".npy") else path + ".npy"
    payload = np.load(p, allow_pickle=True).item()
    if not isinstance(payload, dict) or "model_state" not in payload:
        raise ValueError(f"Checkpoint {path!r} does not contain a valid 'model_state'")
    model.load_state_dict(payload["model_state"], strict=strict)
    return payload
