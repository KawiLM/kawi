"""Basic unit tests for core modules."""

import numpy as np
import pytest
from laucaa.nn.modules import Linear, ReLU, Sequential
from laucaa.nn.losses import CrossEntropyLoss
from laucaa.optim.optimizers import SGD, Adam


def test_linear_forward_shape():
    layer = Linear(4, 8)
    x = np.random.randn(16, 4).astype(np.float32)
    out = layer(x)
    assert out.shape == (16, 8)


def test_linear_backward_shapes():
    layer = Linear(4, 8)
    x = np.random.randn(16, 4).astype(np.float32)
    out = layer(x)
    grad = np.random.randn(*out.shape).astype(np.float32)
    grad_input = layer.backward(grad)
    assert grad_input.shape == x.shape
    assert layer.weight.grad is not None
    assert layer.weight.grad.shape == layer.weight.data.shape


def test_relu():
    relu = ReLU()
    x = np.array([[-1.0, 0.0, 2.0]], dtype=np.float32)
    out = relu(x)
    assert np.allclose(out, [[0.0, 0.0, 2.0]])
    grad = relu.backward(np.ones_like(out))
    assert np.allclose(grad, [[0.0, 0.0, 1.0]])


def test_sequential():
    model = Sequential(Linear(2, 8), ReLU(), Linear(8, 3))
    x = np.random.randn(10, 2).astype(np.float32)
    out = model(x)
    assert out.shape == (10, 3)
    params = model.parameters()
    assert len(params) == 4


def test_cross_entropy():
    loss_fn = CrossEntropyLoss()
    logits = np.array([[2.0, 0.5, 0.1], [0.1, 0.2, 3.0]], dtype=np.float32)
    targets = np.array([0, 2], dtype=np.int64)
    loss = loss_fn(logits, targets)
    assert loss > 0
    grad = loss_fn.backward()
    assert grad.shape == logits.shape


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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
