"""Mathematical correctness, validation, and integration tests for Laucaa."""

from __future__ import annotations

import numpy as np
import pytest
from laucaa.nn.modules import Linear, ReLU, Sigmoid, Tanh, Softmax, Dropout, Sequential, Parameter
from laucaa.nn.losses import CrossEntropyLoss, MSELoss
from laucaa.optim.optimizers import SGD, Adam
from laucaa.data.datasets import make_moons, make_classification, DataLoader
from laucaa.utils.training import fit, train_one_epoch, evaluate


def numerical_gradient(f, x, eps=1e-5):
    """Central-difference numerical gradient of a scalar function f at x. Always restores the original array."""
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


def test_softmax_forward_sums_to_one():
    sm = Softmax()
    x = np.random.randn(8, 5).astype(np.float32)
    out = sm(x)
    assert out.shape == x.shape
    np.testing.assert_allclose(out.sum(axis=-1), 1.0, atol=1e-6)


def test_softmax_backward_correctness():
    sm = Softmax()
    x = np.random.randn(4, 6).astype(np.float64) * 0.5
    out = sm.forward(x)
    upstream = np.random.randn(*out.shape).astype(np.float64)
    analytic = sm.backward(upstream)
    def scalar_fn(inp):
        s = Softmax()
        o = s.forward(inp)
        return float(np.sum(o * upstream))
    numeric = numerical_gradient(scalar_fn, x.copy(), eps=1e-6)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-5)


def test_softmax_backward_ones_upstream():
    sm = Softmax()
    x = np.random.randn(3, 4).astype(np.float32)
    sm.forward(x)
    grad = sm.backward(np.ones_like(x))
    np.testing.assert_allclose(grad, 0.0, atol=1e-6)


def test_relu_forward_backward():
    relu = ReLU()
    x = np.array([[-2.0, -1e-8, 0.0, 1e-8, 3.0]], dtype=np.float32)
    out = relu(x)
    expected = np.array([[0.0, 0.0, 0.0, 1e-8, 3.0]], dtype=np.float32)
    np.testing.assert_allclose(out, expected)
    grad = relu.backward(np.ones_like(out))
    expected_grad = np.array([[0.0, 0.0, 0.0, 1.0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(grad, expected_grad)


def test_sigmoid_derivative():
    sig = Sigmoid()
    x = np.array([[-10.0, -1.0, 0.0, 1.0, 10.0]], dtype=np.float64)
    out = sig.forward(x)
    analytic = sig.backward(np.ones_like(out))
    def f(inp):
        s = Sigmoid()
        return float(np.sum(s.forward(inp)))
    numeric = numerical_gradient(f, x.copy(), eps=1e-6)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-5)


def test_tanh_derivative():
    th = Tanh()
    x = np.array([[-2.0, -0.5, 0.0, 0.5, 2.0]], dtype=np.float64)
    out = th.forward(x)
    analytic = th.backward(np.ones_like(out))
    def f(inp):
        t = Tanh()
        return float(np.sum(t.forward(inp)))
    numeric = numerical_gradient(f, x.copy(), eps=1e-6)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-5)


def test_linear_weight_and_bias_gradients():
    np.random.seed(0)
    layer = Linear(3, 2)
    layer.weight.data = np.array([[0.1, -0.2], [0.3, 0.4], [-0.5, 0.6]], dtype=np.float64)
    layer.bias.data = np.array([0.05, -0.1], dtype=np.float64)
    x = np.array([[1.0, 2.0, 3.0], [0.5, -1.0, 0.0]], dtype=np.float64)
    upstream = np.array([[0.7, -0.3], [1.2, 0.4]], dtype=np.float64)
    out = layer.forward(x)
    layer.backward(upstream)
    analytic_w = layer.weight.grad.copy()
    analytic_b = layer.bias.grad.copy()
    def loss_w(w_flat):
        layer.weight.data = w_flat.reshape(3, 2)
        o = layer.forward(x)
        return float(np.sum(o * upstream))
    numeric_w = numerical_gradient(loss_w, layer.weight.data.copy().ravel(), eps=1e-6).reshape(3, 2)
    np.testing.assert_allclose(analytic_w, numeric_w, rtol=1e-4, atol=1e-5)
    def loss_b(b):
        layer.bias.data = b.copy()
        o = layer.forward(x)
        return float(np.sum(o * upstream))
    numeric_b = numerical_gradient(loss_b, layer.bias.data.copy(), eps=1e-6)
    np.testing.assert_allclose(analytic_b, numeric_b, rtol=1e-4, atol=1e-5)


def test_linear_input_gradient():
    np.random.seed(1)
    layer = Linear(4, 3)
    layer.weight.data = np.random.randn(4, 3).astype(np.float64) * 0.1
    layer.bias.data = np.random.randn(3).astype(np.float64) * 0.1
    x = np.random.randn(2, 4).astype(np.float64)
    upstream = np.random.randn(2, 3).astype(np.float64)
    analytic = layer.backward(upstream) if False else (layer.forward(x) or layer.backward(upstream))
    def loss_x(inp):
        o = layer.forward(inp)
        return float(np.sum(o * upstream))
    numeric = numerical_gradient(loss_x, x.copy(), eps=1e-6)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-5)


def test_linear_forward_shape_and_validation():
    layer = Linear(4, 8)
    x = np.random.randn(16, 4).astype(np.float32)
    assert layer(x).shape == (16, 8)
    with pytest.raises(ValueError):
        layer(np.random.randn(16, 5).astype(np.float32))
    with pytest.raises(ValueError):
        Linear(0, 5)


def test_cross_entropy_numerical_gradient_float64():
    loss_fn = CrossEntropyLoss()
    logits = np.array([[1.2, -0.5, 0.3], [0.1, 2.0, -1.5], [-0.8, 0.4, 1.1]], dtype=np.float64)
    targets = np.array([0, 1, 2], dtype=np.int64)
    loss_fn.forward(logits, targets)
    analytic = loss_fn.backward()
    def scalar_loss(logit_arr):
        return loss_fn.forward(logit_arr, targets)
    numeric = numerical_gradient(scalar_loss, logits.copy(), eps=1e-6)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-5)


def test_cross_entropy_basic():
    loss_fn = CrossEntropyLoss()
    logits = np.array([[2.0, 0.5, 0.1], [0.1, 0.2, 3.0]], dtype=np.float32)
    targets = np.array([0, 2], dtype=np.int64)
    loss = loss_fn(logits, targets)
    assert loss > 0
    grad = loss_fn.backward()
    np.testing.assert_allclose(grad.sum(axis=1), 0.0, atol=1e-6)


def test_cross_entropy_empty_batch():
    with pytest.raises(ValueError, match="batch size"):
        CrossEntropyLoss()(np.empty((0, 3)), np.empty(0, dtype=np.int64))


def test_cross_entropy_nan_logits():
    with pytest.raises(ValueError, match="NaN or Inf"):
        CrossEntropyLoss()(np.array([[1.0, np.nan], [0.0, 1.0]]), np.array([0, 1], dtype=np.int64))


def test_mse_forward_backward():
    loss_fn = MSELoss()
    pred = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    target = np.array([[1.5, 2.5], [2.5, 3.5]], dtype=np.float32)
    loss = loss_fn(pred, target)
    np.testing.assert_allclose(loss, np.mean((pred - target) ** 2))
    grad = loss_fn.backward()
    np.testing.assert_allclose(grad, 2.0 * (pred - target) / pred.size)


def test_sgd_step():
    layer = Linear(3, 2)
    x = np.random.randn(4, 3).astype(np.float32)
    out = layer(x)
    loss_fn = CrossEntropyLoss()
    loss = loss_fn(out, np.array([0, 1, 0, 1], dtype=np.int64))
    layer.backward(loss_fn.backward())
    old = layer.weight.data.copy()
    SGD(layer.parameters(), lr=0.1).step()
    assert not np.allclose(layer.weight.data, old)


def test_adam_step():
    layer = Linear(3, 2)
    x = np.random.randn(4, 3).astype(np.float32)
    out = layer(x)
    loss_fn = CrossEntropyLoss()
    loss = loss_fn(out, np.array([0, 1, 0, 1], dtype=np.int64))
    layer.backward(loss_fn.backward())
    old = layer.weight.data.copy()
    Adam(layer.parameters(), lr=0.01).step()
    assert not np.allclose(layer.weight.data, old)


def test_optimizer_validation():
    layer = Linear(2, 2)
    with pytest.raises(ValueError):
        SGD(layer.parameters(), lr=-0.1)
    with pytest.raises(ValueError):
        Adam(layer.parameters(), betas=(0.9, 1.0))


def test_fit_invalid_optimizer_name():
    X, y = make_moons(n_samples=20, random_state=0)
    model = Sequential(Linear(2, 4), Linear(4, 2))
    loader = DataLoader(X, y, batch_size=10, shuffle=False)
    with pytest.raises(ValueError, match="Unsupported optimizer_name"):
        fit(model, loader, epochs=1, optimizer_name="rmsprop", verbose=False)


def test_make_moons_odd_samples():
    X, y = make_moons(n_samples=5, random_state=0)
    assert len(X) == 5 and set(y) == {0, 1}


def test_global_rng_isolation_make_moons():
    np.random.seed(999)
    state_before = np.random.get_state()
    _ = make_moons(n_samples=30, noise=0.1, random_state=42)
    state_after = np.random.get_state()
    assert state_before[0] == state_after[0]
    np.testing.assert_array_equal(state_before[1], state_after[1])


def test_dataloader_uneven_batches():
    X = np.random.randn(10, 2).astype(np.float32)
    y = np.arange(10)
    batches = list(DataLoader(X, y, batch_size=3, shuffle=False))
    assert len(batches) == 4 and len(batches[-1][0]) == 1


def test_end_to_end_training():
    X, y = make_moons(n_samples=80, noise=0.1, random_state=0)
    model = Sequential(Linear(2, 16), ReLU(), Linear(16, 2))
    loader = DataLoader(X, y, batch_size=16, shuffle=True, random_state=0)
    history = fit(model, loader, epochs=15, lr=0.1, verbose=False)
    assert history["train_acc"][-1] > 0.8


def test_sequential_empty():
    with pytest.raises(ValueError):
        Sequential()


def test_dropout_train_vs_eval():
    rng = np.random.default_rng(0)
    drop = Dropout(p=0.5, rng=rng)
    x = np.ones((32, 16), dtype=np.float32)
    drop.train()
    out_train = drop(x)
    assert np.any(out_train == 0.0)
    nonzero = out_train[out_train != 0]
    np.testing.assert_allclose(nonzero, 2.0, atol=1e-6)
    drop.eval()
    np.testing.assert_array_equal(drop(x), x)


def test_dropout_backward():
    rng = np.random.default_rng(1)
    drop = Dropout(p=0.5, rng=rng)
    x = np.random.randn(8, 4).astype(np.float32)
    drop.train()
    out = drop.forward(x)
    grad = drop.backward(np.ones_like(out))
    np.testing.assert_allclose(grad, drop._cache["mask"])


def test_linear_state_dict_roundtrip():
    rng = np.random.default_rng(0)
    layer = Linear(3, 2, rng=rng)
    sd = layer.state_dict()
    original_w = layer.weight.data.copy()
    layer.weight.data += 1.0
    layer.load_state_dict(sd)
    np.testing.assert_array_equal(layer.weight.data, original_w)


def test_sequential_state_dict_roundtrip():
    rng = np.random.default_rng(7)
    model = Sequential(Linear(4, 8, rng=rng), ReLU(), Dropout(0.5, rng=rng), Linear(8, 2, rng=rng))
    sd = model.state_dict()
    assert "0.weight" in sd and "3.weight" in sd
    model2 = Sequential(Linear(4, 8), ReLU(), Dropout(0.5), Linear(8, 2))
    model2.load_state_dict(sd)
    for a, b in zip(model.parameters(), model2.parameters()):
        np.testing.assert_array_equal(a.data, b.data)
