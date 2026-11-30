"""
Simple training loop utilities.
"""

from __future__ import annotations

import numpy as np
from typing import Dict, Optional
from laucaa.nn.modules import Module
from laucaa.nn.losses import CrossEntropyLoss
from laucaa.optim.optimizers import SGD, Adam
from laucaa.data.datasets import DataLoader


def accuracy(logits: np.ndarray, targets: np.ndarray) -> float:
    preds = np.argmax(logits, axis=1)
    return float(np.mean(preds == targets))


def train_one_epoch(
    model: Module,
    loader: DataLoader,
    loss_fn: CrossEntropyLoss,
    optimizer,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0

    for Xb, yb in loader:
        logits = model(Xb)
        loss = loss_fn(logits, yb)

        optimizer.zero_grad()
        grad = loss_fn.backward()
        model.backward(grad)
        optimizer.step()

        total_loss += loss
        total_acc += accuracy(logits, yb)
        n_batches += 1

    return {
        "loss": total_loss / max(n_batches, 1),
        "accuracy": total_acc / max(n_batches, 1),
    }


def evaluate(
    model: Module,
    loader: DataLoader,
    loss_fn: CrossEntropyLoss,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0

    for Xb, yb in loader:
        logits = model(Xb)
        loss = loss_fn(logits, yb)
        total_loss += loss
        total_acc += accuracy(logits, yb)
        n_batches += 1

    return {
        "loss": total_loss / max(n_batches, 1),
        "accuracy": total_acc / max(n_batches, 1),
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
    loss_fn = CrossEntropyLoss()
    params = model.parameters()

    if optimizer_name.lower() == "adam":
        optimizer = Adam(params, lr=lr)
    else:
        optimizer = SGD(params, lr=lr, momentum=0.9)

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
            msg = f"Epoch {epoch:3d}/{epochs} | train_loss={train_metrics['loss']:.4f} acc={train_metrics['accuracy']:.4f}"
            if val_metrics["loss"] is not None:
                msg += f" | val_loss={val_metrics['loss']:.4f} acc={val_metrics['accuracy']:.4f}"
            print(msg)

    return history
