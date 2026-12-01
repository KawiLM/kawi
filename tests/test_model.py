import pytest
import torch

from lauca.model import Lauca, LaucaConfig


def tiny(**kw):
    base = dict(vocab_size=97, dim=32, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=64, max_seq_len=64)
    return LaucaConfig(**{**base, **kw})


def test_param_count_matches_formula():
    for tie in (True, False):
        cfg = tiny(tie_embeddings=tie)
        assert Lauca(cfg).num_params() == cfg.num_params()


def test_config_validation():
    with pytest.raises(ValueError):
        tiny(n_heads=3)
    with pytest.raises(ValueError):
        tiny(n_kv_heads=3)
    with pytest.raises(ValueError):
        LaucaConfig.from_dict({"dim": 32, "aneh": 1})


def test_forward_and_causality():
    torch.manual_seed(0)
    m = Lauca(tiny()).eval()
    x = torch.randint(0, 97, (2, 16))
    logits, loss = m(x, x)
    assert logits.shape == (2, 16, 97) and loss.item() > 0
    # mengubah token masa depan tidak boleh mengubah logit posisi sebelumnya
    x2 = x.clone()
    x2[:, 10:] = (x2[:, 10:] + 1) % 97
    l2, _ = m(x2, x2)
    assert torch.allclose(logits[:, :10], l2[:, :10], atol=1e-5)


def test_ignore_index():
    m = Lauca(tiny())
    x = torch.randint(0, 97, (1, 8))
    y = torch.full_like(x, -100)
    y[0, -1] = 5
    _, loss = m(x, y)
    assert torch.isfinite(loss)


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    m = Lauca(tiny()).eval()
    x = torch.randint(0, 97, (1, 12))
    full, _ = m(x, x)
    kv = [[None, None] for _ in m.layers]
    out, _ = m(x[:, :7], kv_caches=kv)
    assert torch.allclose(out[0, -1], full[0, 6], atol=1e-5)
    for t in range(7, 12):
        out, _ = m(x[:, t : t + 1], start_pos=t, kv_caches=kv)
        assert torch.allclose(out[0, -1], full[0, t], atol=1e-4)


def test_generate_greedy_deterministic():
    m = Lauca(tiny()).eval()
    x = torch.tensor([[1, 5, 6]])
    a = m.generate(x, max_new_tokens=10, temperature=0)
    b = m.generate(x, max_new_tokens=10, temperature=0)
    assert torch.equal(a, b) and a.shape[1] == 13
    s = m.generate(x, max_new_tokens=5, temperature=0.9, top_k=10, top_p=0.9,
                   generator=torch.Generator().manual_seed(0))
    assert s.shape[1] == 8


def test_overfit_single_batch():
    torch.manual_seed(0)
    m = Lauca(tiny())
    opt = m.configure_optimizer(3e-3, 0.0)
    x = torch.randint(0, 97, (4, 32))
    first = None
    for _ in range(100):
        _, loss = m(x[:, :-1], x[:, 1:])
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first * 0.3
