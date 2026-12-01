import numpy as np
import torch

from lauca.scratch import Tensor, TinyLM, adam_step, cross_entropy


def _numgrad(f, x, eps=1e-6):
    g = np.zeros_like(x.data)
    it = np.nditer(x.data, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x.data[i]
        x.data[i] = old + eps
        hi = f().data
        x.data[i] = old - eps
        lo = f().data
        x.data[i] = old
        g[i] = (hi - lo) / (2 * eps)
    return g


def test_ops_match_finite_differences():
    rng = np.random.default_rng(0)
    a = Tensor(rng.normal(size=(3, 4)), requires_grad=True)
    b = Tensor(rng.normal(size=(4, 5)), requires_grad=True)
    c = Tensor(rng.normal(size=(5,)), requires_grad=True)

    def f():
        h = (a @ b + c).tanh() * (a @ b).sigmoid()
        return (h.softmax(-1) * h.exp()).sum() + (h * h).mean() ** 0.5

    out = f()
    out.backward()
    for t in (a, b, c):
        assert np.allclose(t.grad, _numgrad(f, t), atol=1e-6)


def test_tiny_transformer_grads_match_pytorch():
    vocab, seq = 11, 6
    m = TinyLM(vocab, dim=8, ffn=16, seq_len=seq, seed=1)
    rng = np.random.default_rng(2)
    idx = rng.integers(0, vocab, size=(2, seq))
    tgt = rng.integers(0, vocab, size=(2, seq))
    _, loss = m(idx, tgt)
    loss.backward()

    P = {k: torch.tensor(v.data, requires_grad=True) for k, v in m.params.items()}

    def rms(x, w):
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-5) * w

    ix = torch.tensor(idx)
    x = P["emb"][ix] + P["pos"][torch.arange(seq)]
    h = rms(x, P["n1"])
    q, k, v = h @ P["wq"], h @ P["wk"], h @ P["wv"]
    att = (q @ k.transpose(-1, -2)) / np.sqrt(8)
    att = att.masked_fill(torch.triu(torch.ones(seq, seq, dtype=torch.bool), 1), -1e9).softmax(-1)
    x = x + (att @ v) @ P["wo"]
    h = rms(x, P["n2"])
    x = x + (torch.nn.functional.silu(h @ P["w1"]) * (h @ P["w3"])) @ P["w2"]
    logits = rms(x, P["nf"]) @ P["emb"].T
    tl = torch.nn.functional.cross_entropy(logits.reshape(-1, vocab), torch.tensor(tgt).reshape(-1))
    tl.backward()
    assert abs(tl.item() - float(loss.data)) < 1e-9
    for name, t in m.params.items():
        assert np.allclose(t.grad, P[name].grad.numpy(), atol=1e-9), name


def test_tiny_lm_learns_pattern():
    # urutan berulang 0..7: model harus belajar memprediksi token berikutnya
    m = TinyLM(8, dim=16, ffn=32, seq_len=8, seed=0)
    seq = np.arange(9) % 8
    idx, tgt = seq[None, :-1], seq[None, 1:]
    state: dict = {}
    first = None
    for _ in range(150):
        m.zero_grad()
        _, loss = m(idx, tgt)
        loss.backward()
        adam_step(m.params, state, lr=3e-2)
        first = first if first is not None else float(loss.data)
    assert float(loss.data) < 0.1 < first
    assert cross_entropy(Tensor(np.zeros((1, 4))), np.array([0])).data > 1.0
