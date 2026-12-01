"""Transformer mini (1 blok, attention kausal + SwiGLU) di atas autograd NumPy Lauca.

Strukturnya sama dengan `lauca.model.Lauca` (pre-norm RMSNorm, attention kausal, SwiGLU,
embedding di-tie), hanya tanpa RoPE/GQA/KV-cache dan berjalan di NumPy.
"""

from __future__ import annotations

import numpy as np

from .autograd import Tensor, cross_entropy, rms_norm


class TinyLM:
    def __init__(self, vocab: int, dim: int = 16, ffn: int = 32, seq_len: int = 8, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)

        def w(*shape, std=0.02):
            return Tensor(rng.normal(0, std, shape), requires_grad=True)

        self.params = {
            "emb": w(vocab, dim),
            "pos": w(seq_len, dim),
            "n1": Tensor(np.ones(dim), requires_grad=True),
            "wq": w(dim, dim), "wk": w(dim, dim), "wv": w(dim, dim), "wo": w(dim, dim),
            "n2": Tensor(np.ones(dim), requires_grad=True),
            "w1": w(dim, ffn), "w3": w(dim, ffn), "w2": w(ffn, dim),
            "nf": Tensor(np.ones(dim), requires_grad=True),
        }
        self.dim, self.seq_len = dim, seq_len

    def __call__(self, idx: np.ndarray, targets: np.ndarray | None = None):
        p = self.params
        _, t = idx.shape
        x = p["emb"].take_rows(idx) + p["pos"].take_rows(np.arange(t))
        h = rms_norm(x, p["n1"])
        q, k, v = h @ p["wq"], h @ p["wk"], h @ p["wv"]
        att = (q @ k.transpose()) * (1.0 / np.sqrt(self.dim))
        att = att.masked_fill(np.triu(np.ones((t, t), dtype=bool), 1), -1e9).softmax(-1)
        x = x + (att @ v) @ p["wo"]
        h = rms_norm(x, p["n2"])
        x = x + ((h @ p["w1"]).silu() * (h @ p["w3"])) @ p["w2"]
        logits = rms_norm(x, p["nf"]) @ p["emb"].transpose(0, 1)
        loss = cross_entropy(logits, targets) if targets is not None else None
        return logits, loss

    def zero_grad(self) -> None:
        for t in self.params.values():
            t.grad = None


def adam_step(params: dict, state: dict, lr: float = 1e-2, b1: float = 0.9, b2: float = 0.999,
              eps: float = 1e-8) -> None:
    """Adam (Kingma & Ba, 2015), ditulis manual."""
    state["t"] = state.get("t", 0) + 1
    t = state["t"]
    for name, p in params.items():
        if p.grad is None:
            continue
        m = state.setdefault(("m", name), np.zeros_like(p.data))
        v = state.setdefault(("v", name), np.zeros_like(p.data))
        m[:] = b1 * m + (1 - b1) * p.grad
        v[:] = b2 * v + (1 - b2) * p.grad**2
        p.data -= lr * (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + eps)
