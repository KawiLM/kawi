"""Tests for scripts/export_onnx.py — exporter runs in CI on a tiny random model.

No real checkpoint is needed: a randomly-initialized 2-layer/dim-64 model is
exported and its logits compared between torch and onnxruntime (atol 1e-3),
both for prefill without KV cache and for multi-step decoding with cache.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

onnxruntime = pytest.importorskip("onnxruntime")
numpy = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

import export_onnx as ex  # noqa: E402


@pytest.fixture(scope="module")
def tiny_model():
    from kawi.model import Kawi

    torch.manual_seed(42)
    return Kawi(ex.tiny_config()).eval()


def ort_logits(model_path, input_ids, cache_position, past):
    sess = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]
    def to_np(t):
        return t.numpy() if isinstance(t, torch.Tensor) else t

    feeds = {"input_ids": to_np(input_ids), "cache_position": to_np(cache_position)}
    feeds.update({n: to_np(p) for n, p in zip(names[2:], past, strict=False)})
    out = sess.run(None, feeds)
    return out[0], [numpy.asarray(o) for o in out[1:]]  # present tensors as numpy


def torch_full_logits(model, input_ids, cache_position, past):
    """Reference logits (full sequence) computed by the wrapped model itself."""
    m = model
    past = [torch.as_tensor(p) for p in past]
    kv = [[past[2 * i].clone(), past[2 * i + 1].clone()] for i in range(m.cfg.n_layers)] if past[0].shape[2] else None
    if kv is None:
        # no cache: model returns only the last-position logits; recompute full via lm_head
        pos = int(cache_position[0])
        cos, sin = m.rope_cos[pos : pos + input_ids.shape[1]], m.rope_sin[pos : pos + input_ids.shape[1]]
        x = m.embed_tokens(input_ids)
        for layer in m.layers:
            x = layer(x, cos, sin)
        return m.lm_head(m.norm(x))
    logits, _ = m(input_ids, start_pos=int(cache_position[0]), kv_caches=kv)
    return logits


def test_wrapper_matches_torch_model(tiny_model):
    """The export wrapper must be numerically faithful to the original model."""
    m = tiny_model
    w = ex.KawiOnnxWrapper(m).eval()
    ids = torch.randint(0, m.cfg.vocab_size, (1, 6))
    with torch.no_grad():
        wl, _ = w(ids, torch.arange(6), ex.make_past(m, seq_len=0))
        rl = torch_full_logits(m, ids, torch.arange(6), ex.make_past(m, seq_len=0))
    assert torch.allclose(wl, rl, atol=1e-5)


def test_wrapper_matches_torch_model_with_cache(tiny_model):
    m = tiny_model
    w = ex.KawiOnnxWrapper(m).eval()
    pre = torch.randint(0, m.cfg.vocab_size, (1, 5))
    with torch.no_grad():
        _, present = w(pre, torch.arange(5), ex.make_past(m, seq_len=0))
        # torch reference keeps its own cache
        m.eval()
        kv = [[None, None] for _ in m.layers]
        m(pre, kv_caches=kv)
        nxt = torch.randint(0, m.cfg.vocab_size, (1, 1))
        pos = torch.tensor([5])
        wl, _ = w(nxt, pos, present)
        rl, _ = m(nxt, start_pos=5, kv_caches=kv)
    assert torch.allclose(wl[:, -1:], rl, atol=1e-5)


def test_export_onnx_prefill_parity(tiny_model, tmp_path):
    m = tiny_model
    path = ex.export_onnx(m, tmp_path / "model.onnx")
    assert path.exists()
    ids = torch.randint(0, m.cfg.vocab_size, (1, 6))
    with torch.no_grad():
        want = torch_full_logits(m, ids, torch.arange(6), ex.make_past(m, seq_len=0))
    got, present = ort_logits(path, ids, torch.arange(6), ex.make_past(m, seq_len=0))
    assert got.shape == want.shape
    assert torch.allclose(torch.from_numpy(got), want, atol=1e-3)
    # present shapes: S_past + T
    for i, p in enumerate(present):
        assert p.shape == (1, m.cfg.n_kv_heads, 6, m.cfg.head_dim), i


def test_export_onnx_kv_cache_stepping_parity(tiny_model, tmp_path):
    """Prefill + N decode steps: ONNX stepping must match torch KV-cache decoding."""
    m = tiny_model
    path = ex.export_onnx(m, tmp_path / "model.onnx")
    ids = torch.randint(0, m.cfg.vocab_size, (1, 5))
    past = ex.make_past(m, seq_len=0)
    m.eval()
    kv = [[None, None] for _ in m.layers]
    with torch.no_grad():
        want_pre = torch_full_logits(m, ids, torch.arange(5), past)
    got_pre, present = ort_logits(path, ids, torch.arange(5), past)
    assert torch.allclose(torch.from_numpy(got_pre), want_pre, atol=1e-3)

    # decode 3 tokens one at a time; compare last-position logits each step
    torch_logits, _ = m(ids, kv_caches=kv)
    nxt = torch.randint(0, m.cfg.vocab_size, (1, 1))
    for step in range(3):
        with torch.no_grad():
            tl, _ = m(nxt, start_pos=5 + step, kv_caches=kv)
        ol, present = ort_logits(path, nxt, torch.tensor([5 + step]), present)
        assert torch.allclose(torch.from_numpy(ol[:, -1:]), tl, atol=1e-3), step
        nxt = torch.randint(0, m.cfg.vocab_size, (1, 1))


def test_quantized_int8_loads_and_is_close(tiny_model, tmp_path):
    m = tiny_model
    fp = ex.export_onnx(m, tmp_path / "model.onnx")
    q = ex.quantize_int8(fp, tmp_path / "model_int8.onnx")
    assert q.exists() and q.stat().st_size < fp.stat().st_size
    ids = torch.randint(0, m.cfg.vocab_size, (1, 6))
    with torch.no_grad():
        want = torch_full_logits(m, ids, torch.arange(6), ex.make_past(m, seq_len=0))
    got, _ = ort_logits(q, ids, torch.arange(6), ex.make_past(m, seq_len=0))
    # int8 dynamic quantization is lossy but should stay close on a tiny model
    assert torch.allclose(torch.from_numpy(got), want, atol=0.1)


def test_export_checkpoint_end_to_end(tiny_model, tmp_path):
    """Full ckpt.pt -> safetensors -> ONNX -> int8 pipeline on the tiny model."""
    from kawi.train import TrainConfig, save_checkpoint

    ckpt = tmp_path / "best.pt"
    save_checkpoint(ckpt, tiny_model, optimizer=None, scaler=None, step=7, mcfg=tiny_model.cfg, tcfg=TrainConfig())
    out = ex.export_checkpoint(ckpt, tmp_path / "bundle")
    for key in ("safetensors", "onnx", "onnx_int8", "config"):
        assert key in out
    assert out["checkpoint"].get("step") == 7
    assert Path(out["safetensors"]).exists() and Path(out["onnx_int8"]).exists()
    got, _ = ort_logits(out["onnx"], torch.tensor([[1, 2, 3]]), torch.arange(3), ex.make_past(tiny_model, seq_len=0))
    assert got.shape == (1, 3, tiny_model.cfg.vocab_size)
