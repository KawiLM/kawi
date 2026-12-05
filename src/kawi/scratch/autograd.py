"""Mesin autograd mini berbasis NumPy: fondasi Kawi ditulis dari nol.

Tujuannya edukasi dan verifikasi, bukan kecepatan. Setiap operasi menyimpan fungsi
`_backward` yang menerapkan aturan rantai (chain rule); `Tensor.backward()` mengurutkan graf
secara topologis lalu menjalankan backward dari output ke input. Ini adalah algoritme
backpropagation yang sama dengan yang dijalankan PyTorch di GPU saat melatih Kawi-100M.

Test `tests/test_scratch.py` membuktikan gradien di sini identik dengan PyTorch untuk satu
blok transformer kecil (attention kausal + MLP), jadi model produksi tidak berupa "kotak hitam".
"""

from __future__ import annotations

import numpy as np


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Jumlahkan gradien kembali ke bentuk asli setelah broadcasting."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


class Tensor:
    def __init__(self, data, requires_grad: bool = False, _prev: tuple = ()) -> None:
        self.data = np.asarray(data, dtype=np.float64)
        self.grad: np.ndarray | None = None
        self.requires_grad = requires_grad or any(p.requires_grad for p in _prev)
        self._prev = _prev
        self._backward = lambda: None

    # --- utilitas ---
    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad})"

    def _acc(self, g: np.ndarray) -> None:
        if self.requires_grad:
            self.grad = g if self.grad is None else self.grad + g

    @staticmethod
    def _wrap(x) -> Tensor:
        return x if isinstance(x, Tensor) else Tensor(x)

    # --- operasi elementwise ---
    def __add__(self, other) -> Tensor:
        o = self._wrap(other)
        out = Tensor(self.data + o.data, _prev=(self, o))

        def _bw():
            self._acc(_unbroadcast(out.grad, self.shape))
            o._acc(_unbroadcast(out.grad, o.shape))

        out._backward = _bw
        return out

    __radd__ = __add__

    def __mul__(self, other) -> Tensor:
        o = self._wrap(other)
        out = Tensor(self.data * o.data, _prev=(self, o))

        def _bw():
            self._acc(_unbroadcast(out.grad * o.data, self.shape))
            o._acc(_unbroadcast(out.grad * self.data, o.shape))

        out._backward = _bw
        return out

    __rmul__ = __mul__

    def __neg__(self) -> Tensor:
        return self * -1.0

    def __sub__(self, other) -> Tensor:
        return self + (-self._wrap(other))

    def __rsub__(self, other) -> Tensor:
        return self._wrap(other) - self

    def __pow__(self, p: float) -> Tensor:
        out = Tensor(self.data**p, _prev=(self,))

        def _pow_backward() -> None:
            base = self.data
            # 0**p dengan p<1 berakar tak hingga: gradien dibatasi 0, bukan inf/NaN.
            with np.errstate(divide="ignore", invalid="ignore"):
                raw = p * base ** (p - 1)
            grad = np.where(base == 0, 0.0, raw)
            self._acc(out.grad * grad)

        out._backward = _pow_backward
        return out

    def __truediv__(self, other) -> Tensor:
        return self * self._wrap(other) ** -1.0

    def exp(self) -> Tensor:
        out = Tensor(np.exp(self.data), _prev=(self,))
        out._backward = lambda: self._acc(out.grad * out.data)
        return out

    def log(self) -> Tensor:
        out = Tensor(np.log(self.data), _prev=(self,))
        out._backward = lambda: self._acc(out.grad / self.data)
        return out

    def relu(self) -> Tensor:
        out = Tensor(np.maximum(self.data, 0), _prev=(self,))
        out._backward = lambda: self._acc(out.grad * (self.data > 0))
        return out

    def tanh(self) -> Tensor:
        out = Tensor(np.tanh(self.data), _prev=(self,))
        out._backward = lambda: self._acc(out.grad * (1 - out.data**2))
        return out

    def sigmoid(self) -> Tensor:
        out = Tensor(1 / (1 + np.exp(-self.data)), _prev=(self,))
        out._backward = lambda: self._acc(out.grad * out.data * (1 - out.data))
        return out

    def silu(self) -> Tensor:
        return self * self.sigmoid()

    # --- operasi tensor ---
    def __matmul__(self, other) -> Tensor:
        o = self._wrap(other)
        out = Tensor(self.data @ o.data, _prev=(self, o))

        def _bw():
            self._acc(_unbroadcast(out.grad @ np.swapaxes(o.data, -1, -2), self.shape))
            o._acc(_unbroadcast(np.swapaxes(self.data, -1, -2) @ out.grad, o.shape))

        out._backward = _bw
        return out

    def sum(self, axis=None, keepdims: bool = False) -> Tensor:
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), _prev=(self,))

        def _bw():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._acc(np.broadcast_to(g, self.shape).copy())

        out._backward = _bw
        return out

    def mean(self, axis=None, keepdims: bool = False) -> Tensor:
        n = self.data.size if axis is None else np.prod([self.shape[a] for a in np.atleast_1d(axis)])
        return self.sum(axis, keepdims) * (1.0 / n)

    def reshape(self, *shape) -> Tensor:
        out = Tensor(self.data.reshape(*shape), _prev=(self,))
        out._backward = lambda: self._acc(out.grad.reshape(self.shape))
        return out

    def transpose(self, a: int = -1, b: int = -2) -> Tensor:
        out = Tensor(np.swapaxes(self.data, a, b), _prev=(self,))
        out._backward = lambda: self._acc(np.swapaxes(out.grad, a, b))
        return out

    def masked_fill(self, mask: np.ndarray, value: float) -> Tensor:
        out = Tensor(np.where(mask, value, self.data), _prev=(self,))
        out._backward = lambda: self._acc(np.where(mask, 0.0, out.grad))
        return out

    def softmax(self, axis: int = -1) -> Tensor:
        e = np.exp(self.data - self.data.max(axis=axis, keepdims=True))
        s = e / e.sum(axis=axis, keepdims=True)
        out = Tensor(s, _prev=(self,))
        # turunan softmax: s * (g - sum(g * s))
        out._backward = lambda: self._acc(s * (out.grad - (out.grad * s).sum(axis=axis, keepdims=True)))
        return out

    def take_rows(self, idx: np.ndarray) -> Tensor:
        """Lookup embedding: baris `idx` dari matriks (V, D)."""
        idx = np.asarray(idx)
        out = Tensor(self.data[idx], _prev=(self,))

        def _bw():
            g = np.zeros_like(self.data)
            np.add.at(g, idx, out.grad)
            self._acc(g)

        out._backward = _bw
        return out

    # --- backprop ---
    def backward(self) -> None:
        # Traversal topologis ITERATIF: graf dalam tidak boleh memicu RecursionError.
        order: list[Tensor] = []
        seen: set[int] = set()
        stack: list[tuple[Tensor, list[Tensor]]] = [(self, list(self._prev))]
        while stack:
            node, parents = stack[-1]
            if id(node) in seen:
                stack.pop()
                continue
            if parents:
                p = parents.pop()
                if id(p) not in seen:
                    stack.append((p, list(p._prev)))
            else:
                seen.add(id(node))
                order.append(node)
                stack.pop()

        self.grad = np.ones_like(self.data)
        for t in reversed(order):
            t._backward()


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Loss rata-rata -log p(target), digabung dengan log-softmax yang stabil secara numerik."""
    x = logits.data
    n = x.shape[-1]
    flat = x.reshape(-1, n)
    t = np.asarray(targets).reshape(-1)
    m = flat.max(axis=1, keepdims=True)
    logp = flat - m - np.log(np.exp(flat - m).sum(axis=1, keepdims=True))
    out = Tensor(-logp[np.arange(len(t)), t].mean(), _prev=(logits,))

    def _bw():
        p = np.exp(logp)
        p[np.arange(len(t)), t] -= 1.0
        logits._acc((p / len(t)).reshape(x.shape) * out.grad)

    out._backward = _bw
    return out


def rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-5) -> Tensor:
    return x * ((x * x).mean(axis=-1, keepdims=True) + eps) ** -0.5 * weight
