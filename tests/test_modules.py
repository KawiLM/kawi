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
    """
    Central-difference numerical gradient of a scalar function f at x.
    Always restores the original array, even if f raises.
    """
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
    grad_input = layer.backward(upstream)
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
    out = layer.forward(x)
    analytic = layer.backward(upstream)

    def loss_x(inp):
        o = layer.forward(inp)
        return float(np.sum(o * upstream))

    numeric = numerical_gradient(loss_x, x.copy(), eps=1e-6)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-5)


def test_linear_forward_shape_and_validation():
    layer = Linear(4, 8)
    x = np.random.randn(16, 4).astype(np.float32)
    out = layer(x)
    assert out.shape == (16, 8)
    with pytest.raises(ValueError):
        layer(np.random.randn(16, 5).astype(np.float32))
    with pytest.raises(ValueError):
        Linear(0, 5)
    with pytest.raises(ValueError):
        Linear(5, -1)


def test_cross_entropy_numerical_gradient_float64():
    loss_fn = CrossEntropyLoss()
    logits = np.array(
        [[1.2, -0.5, 0.3], [0.1, 2.0, -1.5], [-0.8, 0.4, 1.1]],
        dtype=np.float64,
    )
    targets = np.array([0, 1, 2], dtype=np.int64)
    loss = loss_fn.forward(logits, targets)
    analytic = loss_fn.backward()

    def scalar_loss(logit_arr):
        return loss_fn.forward(logit_arr, targets)

    numeric = numerical_gradient(scalar_loss, logits.copy(), eps=1e-6)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-5)


def test_cross_entropy_numerical_gradient_float32():
    loss_fn = CrossEntropyLoss()
    rng = np.random.default_rng(42)
    logits = rng.standard_normal((5, 4)).astype(np.float32)
    targets = rng.integers(0, 4, size=5).astype(np.int64)
    loss = loss_fn.forward(logits, targets)
    analytic = loss_fn.backward()

    def scalar_loss(logit_arr):
        return loss_fn.forward(logit_arr.astype(np.float32), targets)

    numeric = numerical_gradient(scalar_loss, logits.astype(np.float64).copy(), eps=1e-4)
    np.testing.assert_allclose(analytic, numeric.astype(np.float32), rtol=5e-2, atol=1e-3)


def test_cross_entropy_difficult_logits():
    loss_fn = CrossEntropyLoss()
    logits = np.array(
        [[20.0, -20.0, 0.0], [-15.0, 15.0, -5.0], [5.0, 5.0, 5.0]],
        dtype=np.float64,
    )
    targets = np.array([0, 1, 2], dtype=np.int64)
    loss = loss_fn.forward(logits, targets)
    analytic = loss_fn.backward()
    assert np.all(np.isfinite(analytic))

    def scalar_loss(logit_arr):
        return loss_fn.forward(logit_arr, targets)

    numeric = numerical_gradient(scalar_loss, logits.copy(), eps=1e-5)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-3, atol=1e-4)


def test_cross_entropy_basic():
    loss_fn = CrossEntropyLoss()
    logits = np.array([[2.0, 0.5, 0.1], [0.1, 0.2, 3.0]], dtype=np.float32)
    targets = np.array([0, 2], dtype=np.int64)
    loss = loss_fn(logits, targets)
    assert loss > 0
    grad = loss_fn.backward()
    assert grad.shape == logits.shape
    np.testing.assert_allclose(grad.sum(axis=1), 0.0, atol=1e-6)


def test_cross_entropy_empty_batch():
    loss_fn = CrossEntropyLoss()
    with pytest.raises(ValueError, match="batch size"):
        loss_fn(np.empty((0, 3)), np.empty(0, dtype=np.int64))


def test_cross_entropy_nan_logits():
    loss_fn = CrossEntropyLoss()
    logits = np.array([[1.0, np.nan], [0.0, 1.0]], dtype=np.float64)
    targets = np.array([0, 1], dtype=np.int64)
    with pytest.raises(ValueError, match="NaN or Inf"):
        loss_fn(logits, targets)


def test_cross_entropy_invalid_targets():
    loss_fn = CrossEntropyLoss()
    logits = np.random.randn(4, 3).astype(np.float32)
    with pytest.raises(ValueError):
        loss_fn(logits, np.array([0, 1, 2, 3], dtype=np.int64))
    with pytest.raises(ValueError):
        loss_fn(logits, np.array([0, -1, 1, 2], dtype=np.int64))


def test_mse_forward_backward():
    loss_fn = MSELoss()
    pred = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    target = np.array([[1.5, 2.5], [2.5, 3.5]], dtype=np.float32)
    loss = loss_fn(pred, target)
    expected = np.mean((pred - target) ** 2)
    np.testing.assert_allclose(loss, expected)
    grad = loss_fn.backward()
    expected_grad = 2.0 * (pred - target) / pred.size
    np.testing.assert_allclose(grad, expected_grad)


def test_mse_empty():
    loss_fn = MSELoss()
    with pytest.raises(ValueError, match="non-empty"):
        loss_fn(np.empty(0), np.empty(0))


def test_sgd_step():
    layer = Linear(3, 2)
    x = np.random.randn(4, 3).astype(np.float32)
    out = layer(x)
    loss_fn = CrossEntropyLoss()
    targets = np.array([0, 1, 0, 1], dtype=np.int64)
    loss = loss_fn(out, targets)
    grad = loss_fn.backward()
    layer.backward(grad)
    old_weight = layer.weight.data.copy()
    opt = SGD(layer.parameters(), lr=0.1)
    opt.step()
    assert not np.allclose(layer.weight.data, old_weight)


def test_adam_step():
    layer = Linear(3, 2)
    x = np.random.randn(4, 3).astype(np.float32)
    out = layer(x)
    loss_fn = CrossEntropyLoss()
    targets = np.array([0, 1, 0, 1], dtype=np.int64)
    loss = loss_fn(out, targets)
    grad = loss_fn.backward()
    layer.backward(grad)
    old_weight = layer.weight.data.copy()
    opt = Adam(layer.parameters(), lr=0.01)
    opt.step()
    assert not np.allclose(layer.weight.data, old_weight)


def test_optimizer_validation():
    layer = Linear(2, 2)
    with pytest.raises(ValueError):
        SGD(layer.parameters(), lr=-0.1)
    with pytest.raises(ValueError):
        SGD(layer.parameters(), lr=np.nan)
    with pytest.raises(ValueError):
        SGD(layer.parameters(), lr=np.inf)
    with pytest.raises(ValueError):
        SGD(layer.parameters(), momentum=1.5)
    with pytest.raises(ValueError):
        Adam(layer.parameters(), lr=0.0)
    with pytest.raises(ValueError):
        Adam(layer.parameters(), betas=(0.9, 1.0))
    with pytest.raises(ValueError):
        Adam(layer.parameters(), eps=-1e-8)
    with pytest.raises(ValueError):
        Adam(layer.parameters(), eps=np.nan)


def test_fit_invalid_optimizer_name():
    """Unsupported optimizer_name must raise ValueError (not silently fall back)."""
    X, y = make_moons(n_samples=20, random_state=0)
    model = Sequential(Linear(2, 4), Linear(4, 2))
    loader = DataLoader(X, y, batch_size=10, shuffle=False)
    with pytest.raises(ValueError, match="Unsupported optimizer_name"):
        fit(model, loader, epochs=1, optimizer_name="rmsprop", verbose=False)
    with pytest.raises(ValueError, match="Unsupported optimizer_name"):
        fit(model, loader, epochs=1, optimizer_name="SGDX", verbose=False)


def test_make_moons_odd_samples():
    X, y = make_moons(n_samples=5, random_state=0)
    assert len(X) == 5
    assert len(y) == 5
    assert set(y) == {0, 1}


def test_global_rng_isolation_make_moons():
    np.random.seed(999)
    state_before = np.random.get_state()
    _ = make_moons(n_samples=30, noise=0.1, random_state=42)
    state_after = np.random.get_state()
    assert state_before[0] == state_after[0]
    np.testing.assert_array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]


def test_global_rng_isolation_make_classification():
    np.random.seed(777)
    state_before = np.random.get_state()
    _ = make_classification(n_samples=40, n_features=3, n_classes=3, random_state=7)
    state_after = np.random.get_state()
    assert state_before[0] == state_after[0]
    np.testing.assert_array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]


def test_make_moons_reproducibility():
    X1, y1 = make_moons(n_samples=20, random_state=42)
    X2, y2 = make_moons(n_samples=20, random_state=42)
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(y1, y2)


def test_make_classification_remainder():
    X, y = make_classification(n_samples=10, n_classes=3, random_state=0)
    assert len(X) == 10
    assert len(y) == 10
    assert y.min() >= 0 and y.max() < 3


def test_make_classification_invalid():
    with pytest.raises(ValueError):
        make_classification(n_samples=1, n_classes=2)
    with pytest.raises(ValueError):
        make_classification(n_samples=10, n_classes=1)


def test_dataloader_uneven_batches():
    X = np.random.randn(10, 2).astype(np.float32)
    y = np.arange(10)
    loader = DataLoader(X, y, batch_size=3, shuffle=False)
    batches = list(loader)
    assert len(batches) == 4
    assert len(batches[-1][0]) == 1


def test_dataloader_validation():
    X = np.random.randn(5, 2).astype(np.float32)
    y = np.arange(5)
    with pytest.raises(ValueError):
        DataLoader(X, y, batch_size=0)
    with pytest.raises(ValueError):
        DataLoader(X, y[:3], batch_size=2)


def test_metric_aggregation_exact():
    X = np.zeros((5, 2), dtype=np.float32)
    y = np.array([0, 0, 1, 1, 0], dtype=np.int64)

    class ConstModel:
        def __init__(self):
            self.training = True
        def train(self): self.training = True
        def eval(self): self.training = False
        def zero_grad(self): pass
        def parameters(self): return []
        def __call__(self, x):
            out = np.zeros((len(x), 2), dtype=np.float32)
            out[:, 0] = 10.0
            out[:, 1] = -10.0
            return out
        def backward(self, g): return g

    model = ConstModel()
    loader = DataLoader(X, y, batch_size=2, shuffle=False)
    loss_fn = CrossEntropyLoss()
    expected_acc = 3 / 5
    logits0 = np.array([[10.0, -10.0]], dtype=np.float32)
    loss_correct = loss_fn(logits0, np.array([0], dtype=np.int64))
    loss_wrong = loss_fn(logits0, np.array([1], dtype=np.int64))
    expected_loss = (3 * loss_correct + 2 * loss_wrong) / 5
    metrics = evaluate(model, loader, loss_fn)
    np.testing.assert_allclose(metrics["accuracy"], expected_acc, atol=1e-6)
    np.testing.assert_allclose(metrics["loss"], expected_loss, rtol=1e-5, atol=1e-6)


def test_train_one_epoch_metric_aggregation_exact():
    X = np.zeros((5, 2), dtype=np.float32)
    y = np.array([0, 0, 1, 1, 0], dtype=np.int64)

    class ConstModel:
        def __init__(self):
            self.training = True
        def train(self): self.training = True
        def eval(self): self.training = False
        def zero_grad(self): pass
        def parameters(self):
            from laucaa.nn.modules import Parameter
            return [Parameter(np.zeros(1, dtype=np.float32))]
        def __call__(self, x):
            out = np.zeros((len(x), 2), dtype=np.float32)
            out[:, 0] = 10.0
            out[:, 1] = -10.0
            return out
        def backward(self, g): return g

    model = ConstModel()
    loader = DataLoader(X, y, batch_size=2, shuffle=False)
    loss_fn = CrossEntropyLoss()

    class DummyOpt:
        def zero_grad(self): pass
        def step(self): pass

    metrics = train_one_epoch(model, loader, loss_fn, DummyOpt())

    expected_acc = 3 / 5
    logits0 = np.array([[10.0, -10.0]], dtype=np.float32)
    loss_correct = loss_fn(logits0, np.array([0], dtype=np.int64))
    loss_wrong = loss_fn(logits0, np.array([1], dtype=np.int64))
    expected_loss = (3 * loss_correct + 2 * loss_wrong) / 5

    np.testing.assert_allclose(metrics["accuracy"], expected_acc, atol=1e-6)
    np.testing.assert_allclose(metrics["loss"], expected_loss, rtol=1e-5, atol=1e-6)


def test_full_experiment_reproducibility():
    def build_and_train(seed_init: int, seed_data: int, seed_loader: int):
        rng_init = np.random.default_rng(seed_init)
        X, y = make_moons(n_samples=60, noise=0.1, random_state=seed_data)
        model = Sequential(
            Linear(2, 8, rng=rng_init),
            ReLU(),
            Linear(8, 2, rng=rng_init),
        )
        init_weights = [p.data.copy() for p in model.parameters()]
        loader = DataLoader(X, y, batch_size=16, shuffle=True, random_state=seed_loader)
        history = fit(model, loader, epochs=5, lr=0.1, verbose=False)
        final_weights = [p.data.copy() for p in model.parameters()]
        return init_weights, final_weights, history

    init1, final1, h1 = build_and_train(11, 22, 33)
    init2, final2, h2 = build_and_train(11, 22, 33)

    for i, (a, b) in enumerate(zip(init1, init2)):
        np.testing.assert_array_equal(a, b)
        if a.ndim == 2:
            assert not np.allclose(a, 0.0), "weight initialization must not be all zeros"

    for a, b in zip(final1, final2):
        np.testing.assert_allclose(a, b, atol=1e-7)
    np.testing.assert_allclose(h1["train_loss"], h2["train_loss"], atol=1e-7)
    np.testing.assert_allclose(h1["train_acc"], h2["train_acc"], atol=1e-7)


def test_initialization_does_not_touch_global_rng():
    np.random.seed(12345)
    state_before = np.random.get_state()
    rng = np.random.default_rng(99)
    _ = Linear(4, 8, rng=rng)
    state_after = np.random.get_state()
    assert state_before[0] == state_after[0]
    np.testing.assert_array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]


def test_end_to_end_training():
    X, y = make_moons(n_samples=80, noise=0.1, random_state=0)
    model = Sequential(Linear(2, 16), ReLU(), Linear(16, 2))
    loader = DataLoader(X, y, batch_size=16, shuffle=True, random_state=0)
    history = fit(model, loader, epochs=15, lr=0.1, verbose=False)
    assert history["train_acc"][-1] > 0.8


def test_sequential_empty():
    with pytest.raises(ValueError):
        Sequential()


# ---------------------------------------------------------------------------
# Dropout
# ---------------------------------------------------------------------------

def test_dropout_train_vs_eval():
    rng = np.random.default_rng(0)
    drop = Dropout(p=0.5, rng=rng)
    x = np.ones((32, 16), dtype=np.float32)

    drop.train()
    out_train = drop(x)
    assert out_train.shape == x.shape
    assert np.any(out_train == 0.0)
    nonzero = out_train[out_train != 0]
    np.testing.assert_allclose(nonzero, 2.0, atol=1e-6)

    drop.eval()
    out_eval = drop(x)
    np.testing.assert_array_equal(out_eval, x)


def test_dropout_backward():
    rng = np.random.default_rng(1)
    drop = Dropout(p=0.5, rng=rng)
    x = np.random.randn(8, 4).astype(np.float32)
    drop.train()
    out = drop.forward(x)
    upstream = np.ones_like(out)
    grad = drop.backward(upstream)
    mask = drop._cache["mask"]
    np.testing.assert_allclose(grad, mask)


def test_dropout_invalid_p():
    with pytest.raises(ValueError):
        Dropout(p=0.0)
    with pytest.raises(ValueError):
        Dropout(p=1.5)
    with pytest.raises(ValueError):
        Dropout(p=-0.1)


# ---------------------------------------------------------------------------
# state_dict / checkpoint
# ---------------------------------------------------------------------------

def test_linear_state_dict_roundtrip():
    rng = np.random.default_rng(0)
    layer = Linear(3, 2, rng=rng)
    sd = layer.state_dict()
    assert "weight" in sd and "bias" in sd
    original_w = layer.weight.data.copy()
    layer.weight.data += 1.0
    layer.load_state_dict(sd)
    np.testing.assert_array_equal(layer.weight.data, original_w)


def test_sequential_state_dict_roundtrip():
    rng = np.random.default_rng(7)
    model = Sequential(
        Linear(4, 8, rng=rng),
        ReLU(),
        Dropout(0.5, rng=rng),
        Linear(8, 2, rng=rng),
    )
    sd = model.state_dict()
    assert "0.weight" in sd and "0.bias" in sd
    assert "3.weight" in sd and "3.bias" in sd
    assert not any(k.startswith("1.") for k in sd)
    assert not any(k.startswith("2.") for k in sd)

    for p in model.parameters():
        p.data += 10.0
    model.load_state_dict(sd)

    rng2 = np.random.default_rng(99)
    model2 = Sequential(
        Linear(4, 8, rng=rng2),
        ReLU(),
        Dropout(0.5),
        Linear(8, 2, rng=rng2),
    )
    model2.load_state_dict(sd)
    for a, b in zip(model.parameters(), model2.parameters()):
        np.testing.assert_array_equal(a.data, b.data)


def test_save_load_checkpoint(tmp_path):
    from laucaa.utils.checkpoint import save_checkpoint, load_checkpoint
    rng = np.random.default_rng(3)
    model = Sequential(Linear(2, 4, rng=rng), ReLU(), Linear(4, 2, rng=rng))
    path = str(tmp_path / "ckpt")
    save_checkpoint(path, model, epoch=5, extra={"note": "test"})
    model2 = Sequential(Linear(2, 4), ReLU(), Linear(4, 2))
    payload = load_checkpoint(path, model2)
    assert payload["epoch"] == 5
    assert payload["extra"]["note"] == "test"
    for a, b in zip(model.parameters(), model2.parameters()):
        np.testing.assert_array_equal(a.data, b.data)


# ---------------------------------------------------------------------------
# Weight decay
# ---------------------------------------------------------------------------

def test_sgd_weight_decay_reduces_magnitude():
    """With zero gradient, weight decay alone should shrink parameters."""
    layer = Linear(2, 2)
    layer.weight.data = np.ones((2, 2), dtype=np.float32)
    layer.bias.data = np.ones(2, dtype=np.float32)
    layer.weight.grad = np.zeros_like(layer.weight.data)
    layer.bias.grad = np.zeros_like(layer.bias.data)
    opt = SGD(layer.parameters(), lr=0.1, weight_decay=0.5)
    opt.step()
    expected = 1.0 * (1.0 - 0.1 * 0.5)
    np.testing.assert_allclose(layer.weight.data, expected, atol=1e-6)
    np.testing.assert_allclose(layer.bias.data, expected, atol=1e-6)
