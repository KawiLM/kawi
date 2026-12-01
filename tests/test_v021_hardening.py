"""Additional tests for v0.2.1/v0.2.2 hardening."""
from __future__ import annotations
import numpy as np
import pytest
from laucaa.nn.modules import Linear, ReLU, Dropout, Sequential
from laucaa.nn.losses import CrossEntropyLoss
from laucaa.optim.optimizers import SGD, Adam
from laucaa.utils.checkpoint import save_checkpoint, load_checkpoint
from laucaa.data.datasets import make_moons, DataLoader
from laucaa.utils.training import train_one_epoch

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


def test_dropout_numerical_gradient():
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


def test_checkpoint_roundtrip_with_optimizer(tmp_path):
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
    assert saved.suffix == ".npz" and saved.exists()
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
    model = Sequential(Linear(2, 2), Linear(2, 2))
    path = save_checkpoint(tmp_path / "safe", model, epoch=1)
    with np.load(path, allow_pickle=False) as data:
        assert any(k.startswith("model/") for k in data.keys())


def test_checkpoint_resume_matches_uninterrupted_training(tmp_path):
    """Interrupted+resumed training must match uninterrupted training."""
    X, y = make_moons(n_samples=40, noise=0.05, random_state=0)
    loader = DataLoader(X, y, batch_size=10, shuffle=False)

    def make_model_and_opt(seed):
        r = np.random.default_rng(seed)
        model = Sequential(Linear(2, 8, rng=r), ReLU(), Linear(8, 2, rng=r))
        opt = Adam(model.parameters(), lr=0.05, weight_decay=1e-4)
        return model, opt

    loss_fn = CrossEntropyLoss()

    model_a, opt_a = make_model_and_opt(7)
    for _ in range(6):
        train_one_epoch(model_a, loader, loss_fn, opt_a)

    model_b, opt_b = make_model_and_opt(7)
    for _ in range(3):
        train_one_epoch(model_b, loader, loss_fn, opt_b)
    ckpt = save_checkpoint(tmp_path / "mid", model_b, optimizer=opt_b, epoch=3)

    model_c, opt_c = make_model_and_opt(123)
    load_checkpoint(ckpt, model_c, optimizer=opt_c)
    for _ in range(3):
        train_one_epoch(model_c, loader, loss_fn, opt_c)

    for pa, pc in zip(model_a.parameters(), model_c.parameters()):
        np.testing.assert_allclose(pa.data, pc.data, rtol=1e-6, atol=1e-7)
    assert opt_a.t == opt_c.t
    for ma, mc in zip(opt_a.m, opt_c.m):
        np.testing.assert_allclose(ma, mc, rtol=1e-6, atol=1e-7)
    for va, vc in zip(opt_a.v, opt_c.v):
        np.testing.assert_allclose(va, vc, rtol=1e-6, atol=1e-7)


def test_optimizer_load_state_dict_strict_mismatches():
    layer = Linear(2, 2)
    opt = SGD(layer.parameters(), lr=0.01, momentum=0.9)
    sd = opt.state_dict()

    layer2 = Linear(3, 3)
    opt2 = SGD(layer2.parameters(), lr=0.01)
    with pytest.raises(ValueError, match="mismatch"):
        opt2.load_state_dict(sd, strict=True)

    bad = {k: v for k, v in sd.items() if k != "velocity_0"}
    with pytest.raises(ValueError, match="missing"):
        opt.load_state_dict(bad, strict=True)

    adam = Adam(layer.parameters(), lr=0.001)
    asd = adam.state_dict()
    bad_a = {k: v for k, v in asd.items() if k != "t"}
    with pytest.raises(ValueError, match="missing required key 't'"):
        adam.load_state_dict(bad_a, strict=True)
