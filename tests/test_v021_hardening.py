"""Additional tests for v0.2.1 hardening."""
from __future__ import annotations
import numpy as np
import pytest
from laucaa.nn.modules import Linear, ReLU, Dropout, Sequential
from laucaa.nn.losses import CrossEntropyLoss
from laucaa.optim.optimizers import SGD, Adam
from laucaa.utils.checkpoint import save_checkpoint, load_checkpoint

def numerical_gradient(f, x, eps=1e-5):
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        old = float(x[idx])
        try:
            x[idx] = old + eps
            fp = f(x)
            x[idx] = old - eps
            fm = f(x)
            grad[idx] = (fp - fm) / (2 * eps)
        finally:
            x[idx] = old
        it.iternext()
    return grad


# Stronger Dropout verification
# ---------------------------------------------------------------------------

def test_dropout_numerical_gradient():
    """Finite-difference check of Dropout backward (training mode)."""
    rng = np.random.default_rng(42)
    drop = Dropout(p=0.7, rng=rng)
    x = rng.standard_normal((4, 5)).astype(np.float64)
    drop.train()
    out = drop.forward(x)
    mask = drop._cache["mask"].copy()

    upstream = rng.standard_normal(out.shape).astype(np.float64)
    analytic = drop.backward(upstream)

    def scalar_fn(inp):
        return float(np.sum((inp * mask) * upstream))

    numeric = numerical_gradient(scalar_fn, x.copy(), eps=1e-6)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-6)


def test_dropout_expected_value_preservation():
    """E[Dropout(x)] ≈ x when averaged over many masks (inverted dropout)."""
    rng = np.random.default_rng(0)
    drop = Dropout(p=0.5, rng=rng)
    drop.train()
    x = np.ones((1000, 50), dtype=np.float64)
    outs = [drop(x) for _ in range(200)]
    mean_out = np.mean(outs, axis=0)
    np.testing.assert_allclose(mean_out.mean(), 1.0, atol=0.05)


def test_dropout_reproducible_with_local_rng():
    x = np.ones((8, 4), dtype=np.float32)
    d1 = Dropout(0.5, rng=np.random.default_rng(123))
    d2 = Dropout(0.5, rng=np.random.default_rng(123))
    d1.train(); d2.train()
    np.testing.assert_array_equal(d1(x), d2(x))


# Weight decay selectivity
# ---------------------------------------------------------------------------

def test_sgd_weight_decay_skips_bias_by_default():
    layer = Linear(2, 2)
    layer.weight.data = np.ones((2, 2), dtype=np.float32)
    layer.bias.data = np.ones(2, dtype=np.float32)
    layer.weight.grad = np.zeros_like(layer.weight.data)
    layer.bias.grad = np.zeros_like(layer.bias.data)
    opt = SGD(layer.parameters(), lr=0.1, weight_decay=0.5)
    opt.step()
    expected_w = 1.0 * (1.0 - 0.1 * 0.5)
    np.testing.assert_allclose(layer.weight.data, expected_w, atol=1e-6)
    np.testing.assert_allclose(layer.bias.data, 1.0, atol=1e-6)


def test_sgd_weight_decay_on_bias_when_requested():
    layer = Linear(2, 2)
    layer.weight.data = np.ones((2, 2), dtype=np.float32)
    layer.bias.data = np.ones(2, dtype=np.float32)
    layer.weight.grad = np.zeros_like(layer.weight.data)
    layer.bias.grad = np.zeros_like(layer.bias.data)
    opt = SGD(layer.parameters(), lr=0.1, weight_decay=0.5, decay_on_bias=True)
    opt.step()
    expected = 1.0 * (1.0 - 0.1 * 0.5)
    np.testing.assert_allclose(layer.weight.data, expected, atol=1e-6)
    np.testing.assert_allclose(layer.bias.data, expected, atol=1e-6)


# Checkpoint with optimizer state + path objects + no pickle
# ---------------------------------------------------------------------------

def test_checkpoint_roundtrip_with_optimizer(tmp_path):
    from pathlib import Path

    rng = np.random.default_rng(5)
    model = Sequential(Linear(3, 4, rng=rng), ReLU(), Linear(4, 2, rng=rng))
    opt = SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-4)

    x = rng.standard_normal((8, 3)).astype(np.float32)
    y = rng.integers(0, 2, size=8)
    logits = model(x)
    loss_fn = CrossEntropyLoss()
    loss = loss_fn(logits, y)
    model.zero_grad()
    grad = loss_fn.backward()
    model.backward(grad)
    opt.step()

    path = tmp_path / "exp" / "ckpt"
    saved = save_checkpoint(path, model, optimizer=opt, epoch=7, extra={"lr": 0.05})
    assert saved.suffix == ".npz"
    assert saved.exists()

    model2 = Sequential(Linear(3, 4), ReLU(), Linear(4, 2))
    opt2 = SGD(model2.parameters(), lr=0.01)
    meta = load_checkpoint(saved, model2, optimizer=opt2)

    assert meta["epoch"] == 7
    assert meta["extra"]["lr"] == 0.05
    for a, b in zip(model.parameters(), model2.parameters()):
        np.testing.assert_array_equal(a.data, b.data)
    assert abs(opt2.lr - 0.05) < 1e-12
    assert abs(opt2.momentum - 0.9) < 1e-12
    for v1, v2 in zip(opt.velocities, opt2.velocities):
        np.testing.assert_array_equal(v1, v2)


def test_checkpoint_no_pickle(tmp_path):
    """Archive must be loadable with allow_pickle=False."""
    model = Sequential(Linear(2, 2), Linear(2, 2))
    path = save_checkpoint(tmp_path / "safe", model, epoch=1)
    with np.load(path, allow_pickle=False) as data:
        assert any(k.startswith("model/") for k in data.keys())
