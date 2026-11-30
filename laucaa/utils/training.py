"""
Simple training loop utilities with correct sample-weighted metric aggregation.
"""

from __future__ import annotations

import numpy as np
from typing import Dict, Optional
from laucaa.nn.modules import Module
from laucaa.nn.losses import CrossEntropyLoss
from laucaa.optim.optimizers import SGD, Adam
from laucaa.data.datasets import DataLoader


def accuracy(logits: np.ndarray, targets: np.ndarray) -> float:
    """Fraction of correct predictions in a batch."""
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D, got shape {logits.shape}")
    if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
        raise ValueError("targets must be 1D with length equal to batch size")
    preds = np.argmax(logits, axis=1)
    return float(np.mean(preds == targets))


def train_one_epoch(
    model: Module,
    loader: DataLoader,
    loss_fn: CrossEntropyLoss,
    optimizer,
) -> Dict[str, float]:
    """
    Train for one epoch.

    Metrics are aggregated with sample weighting so that a smaller final
    batch does not receive equal weight to a full batch.
    """
    model.train()
    total_loss_sum = 0.0
    total_correct = 0
    total_samples = 0

    for Xb, yb in loader:
        batch_size = len(yb)
        logits = model(Xb)
        loss = loss_fn(logits, yb)

        optimizer.zero_grad()
        grad = loss_fn.backward()
        model.backward(grad)
        optimizer.step()

        total_loss_sum += loss * batch_size
        total_correct += int(np.sum(np.argmax(logits, axis=1) == yb))
        total_samples += batch_size

    if total_samples == 0:
        return {"loss": 0.0, "accuracy": 0.0}

    return {
        "loss": total_loss_sum / total_samples,
        "accuracy": total_correct / total_samples,
    }


def evaluate(
    model: Module,
    loader: DataLoader,
    loss_fn: CrossEntropyLoss,
) -> Dict[str, float]:
    """
    Evaluate model.

    Metrics are aggregated with sample weighting.
    """
    model.eval()
    total_loss_sum = 0.0
    total_correct = 0
    total_samples = 0

    for Xb, yb in loader:
        batch_size = len(yb)
        logits = model(Xb)
        loss = loss_fn(logits, yb)

        total_loss_sum += loss * batch_size
        total_correct += int(np.sum(np.argmax(logits, axis=1) == yb))
        total_samples += batch_size

    if total_samples == 0:
        return {"loss": 0.0, "accuracy": 0.0}

    return {
        "loss": total_loss_sum / total_samples,
        "accuracy": total_correct / total_samples,
    }


def fit(
    model: Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    epochs: int = 20,
    lr: float = 0.01,
    optimizer_name: str = "sgd",
    verbose: bool = True,
) -> Dict[str, list]:
    """
    High-level training helper.

    Parameters
    ----------
    optimizer_name : str
        Supported values (case-insensitive): "sgd", "adam".
        Any other value raises ValueError.
    """
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"epochs must be a positive integer, got {epochs}")
    if lr <= 0 or not np.isfinite(lr):
        raise ValueError(f"lr must be a positive finite number, got {lr}")

    loss_fn = CrossEntropyLoss()
    params = model.parameters()
    if not params:
        raise ValueError("Model has no parameters to optimize")

    name = optimizer_name.lower().strip()
    if name == "sgd":
        optimizer = SGD(params, lr=lr, momentum=0.9)
    elif name == "adam":
        optimizer = Adam(params, lr=lr)
    else:
        raise ValueError(
            f"Unsupported optimizer_name {optimizer_name!r}. "
            f"Supported values: 'sgd', 'adam'."
        )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, loss_fn, optimizer)
        history["train_loss"].append(train_metrics["loss"])
        history["train_acc"].append(train_metrics["accuracy"])

        if val_loader is not None:
            val_metrics = evaluate(model, val_loader, loss_fn)
            history["val_loss"].append(val_metrics["loss"])
            history["val_acc"].append(val_metrics["accuracy"])
        else:
            val_metrics = {"loss": None, "accuracy": None}

        if verbose:
            msg = (
                f"Epoch {epoch:3d}/{epochs} | "
                f"train_loss={train_metrics['loss']:.4f} "
                f"acc={train_metrics['accuracy']:.4f}"
            )
            if val_metrics["loss"] is not None:
                msg += (
                    f" | val_loss={val_metrics['loss']:.4f} "
                    f"acc={val_metrics['accuracy']:.4f}"
                )
            print(msg)

    return history
