"""
Safe model + optimizer checkpoint utilities.

Uses NumPy .npz archives only (no pickle). Arbitrary code execution
via untrusted files is therefore not possible through this module.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from laucaa.nn.modules import Module

PathLike = Union[str, Path]


def _as_path(path: PathLike) -> Path:
    return Path(path)


def save_checkpoint(
    path: PathLike,
    model: Module,
    *,
    optimizer: Any = None,
    epoch: Optional[int] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Save model parameters (and optionally optimizer state + metadata)
    to a NumPy .npz archive. No pickle is used.

    Layout inside the archive
    -------------------------
    model/<name>          : parameter arrays
    optim/<name>          : optimizer state arrays (if provided)
    meta.json             : UTF-8 JSON with epoch, extra, and bookkeeping

    Returns the path that was written.
    """
    path = _as_path(path)
    if path.suffix != ".npz":
        path = path.with_suffix(path.suffix + ".npz") if path.suffix else path.with_suffix(".npz")

    arrays: Dict[str, np.ndarray] = {}

    for k, v in model.state_dict().items():
        arrays[f"model/{k}"] = np.asarray(v)

    if optimizer is not None:
        if not hasattr(optimizer, "state_dict"):
            raise TypeError(
                f"optimizer of type {type(optimizer).__name__} does not implement state_dict()"
            )
        for k, v in optimizer.state_dict().items():
            arrays[f"optim/{k}"] = np.asarray(v)

    meta: Dict[str, Any] = {}
    if epoch is not None:
        meta["epoch"] = int(epoch)
    if extra is not None:
        json.dumps(extra)
        meta["extra"] = extra
    meta["laucaa_checkpoint_version"] = 1
    arrays["meta.json"] = np.asarray(json.dumps(meta))

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return path


def load_checkpoint(
    path: PathLike,
    model: Module,
    *,
    optimizer: Any = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """
    Load a checkpoint written by save_checkpoint.

    Restores model parameters and, if an optimizer is supplied and the
    archive contains optim/* keys, restores optimizer state as well.

    Returns a dict with keys that may include "epoch", "extra", and
    "laucaa_checkpoint_version".
    """
    path = _as_path(path)
    if path.suffix != ".npz" and path.with_suffix(".npz").exists():
        path = path.with_suffix(".npz")

    with np.load(path, allow_pickle=False) as data:
        keys = list(data.keys())

        model_sd: Dict[str, np.ndarray] = {}
        for k in keys:
            if k.startswith("model/"):
                model_sd[k[len("model/"):]] = data[k]
        if not model_sd:
            raise ValueError(f"Checkpoint {path} contains no model/* entries")
        model.load_state_dict(model_sd, strict=strict)

        if optimizer is not None:
            optim_sd: Dict[str, np.ndarray] = {}
            for k in keys:
                if k.startswith("optim/"):
                    optim_sd[k[len("optim/"):]] = data[k]
            if optim_sd:
                if not hasattr(optimizer, "load_state_dict"):
                    raise TypeError(
                        f"optimizer of type {type(optimizer).__name__} "
                        "does not implement load_state_dict()"
                    )
                optimizer.load_state_dict(optim_sd)

        meta: Dict[str, Any] = {}
        if "meta.json" in data:
            meta = json.loads(str(data["meta.json"]))

    return meta
