"""Device-placement regression tests (audit F-01/F-02/F-03).

`device='meta'` dipakai untuk mensimulasikan "model di device lain" pada CI
CPU-only: jika kode masih menaruh tensor di CPU hardcoded, ia akan bentrok
dengan tensor model yang ada di meta.
"""

import numpy as np
import pytest
import torch

from kawi.eval.lm import bits_per_byte, make_generator
from kawi.model import Kawi, KawiConfig


def tiny_cfg(**kw):
    base = dict(vocab_size=97, dim=32, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=64, max_seq_len=64)
    return KawiConfig(**{**base, **kw})


class DeviceProbe(Kawi):
    """Model meta yang mencatat device input forward, tanpa perlu nilai nyata."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.seen_devices = []

    def forward(self, idx, targets=None, **kw):
        self.seen_devices.append(idx.device)
        logits = torch.zeros(*idx.shape, self.cfg.vocab_size, device=idx.device)
        return logits, torch.tensor(0.5)


def meta_model():
    torch.manual_seed(0)
    return DeviceProbe(tiny_cfg()).to(device="meta").eval()


class FakeLoader:
    def sequential(self, batch_size=8, max_tokens=10**6, source=None):
        for _ in range(2):
            yield (np.zeros((1, 4), dtype=np.int64), np.full((1, 4), 7, dtype=np.int64))


# ---------------------------------------------------------------- F-01: generate
def test_generate_moves_ids_to_model_device_meta():
    m = meta_model()
    assert next(m.parameters()).device.type == "meta"
    ids = torch.randint(0, 97, (1, 8))  # sengaja di CPU
    with pytest.raises(Exception) as ei:
        m.generate(ids, max_new_tokens=2, temperature=0.0)
    # setelah fix, satu-satunya kegagalan yang tersisa adalah keterbatasan kernel
    # meta (operator tanpa Meta impl), BUKAN device mismatch antar-device.
    msg = str(ei.value)
    assert "Meta tensors" in msg, f"bukan kegagalan meta-kernel: {msg}"
    assert not any(s in msg.lower() for s in ("same device", "on the same device", "device mismatch")), msg


def test_generate_cpu_path_still_correct():
    torch.manual_seed(0)
    m = Kawi(tiny_cfg()).eval()
    ids = torch.randint(0, 97, (1, 8))
    out = m.generate(ids, max_new_tokens=4, temperature=0.0)
    assert out.device == ids.device and out.shape == (1, 12)


# ---------------------------------------------------------- F-02: bits_per_byte
def test_bits_per_byte_uses_model_device_meta(tokenizer_dir):
    from kawi.tokenizer import KawiTokenizer

    m = meta_model()
    res = bits_per_byte(m, KawiTokenizer(tokenizer_dir), FakeLoader(), batch_size=1, max_tokens=100)
    assert m.seen_devices and all(d.type == "meta" for d in m.seen_devices)
    assert res["tokens"] == 8


def test_bits_per_byte_explicit_override_wins(tokenizer_dir):
    from kawi.tokenizer import KawiTokenizer

    m = meta_model()
    bits_per_byte(m, KawiTokenizer(tokenizer_dir), FakeLoader(), batch_size=1, max_tokens=10, device="cpu")
    assert m.seen_devices and all(d.type == "cpu" for d in m.seen_devices)


def test_bits_per_byte_cpu_path_correct(tokenizer_dir):
    from kawi.tokenizer import KawiTokenizer

    torch.manual_seed(0)
    m = Kawi(tiny_cfg()).eval()
    res = bits_per_byte(m, KawiTokenizer(tokenizer_dir), FakeLoader(), batch_size=1, max_tokens=100)
    assert res["tokens"] == 8 and 0.0 < res["ppl"] < 10**6


# ---------------------------------------------------------- F-03: make_generator
class GenerateProbe(Kawi):
    """Model meta yang mencatat device input di model.generate."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.calls = []

    def generate(self, idx, max_new_tokens=1, temperature=0.0, stop_ids=(), generator=None, **kw):
        self.calls.append(idx.device)
        return torch.zeros(1, int(idx.shape[1]) + 1, dtype=torch.long)


def test_make_generator_defaults_to_model_device_meta(tokenizer_dir):
    from kawi.tokenizer import KawiTokenizer

    torch.manual_seed(0)
    m = GenerateProbe(tiny_cfg()).to(device="meta").eval()
    gen = make_generator(m, KawiTokenizer(tokenizer_dir), max_new_tokens=2)
    gen("Halo, bagaimana kabarmu hari ini?")
    assert m.calls and m.calls[-1].type == "meta"


def test_make_generator_explicit_override(tokenizer_dir):
    from kawi.tokenizer import KawiTokenizer

    torch.manual_seed(0)
    m = GenerateProbe(tiny_cfg()).to(device="meta").eval()
    make_generator(m, KawiTokenizer(tokenizer_dir), device="cpu", max_new_tokens=2)("ping")
    assert m.calls and m.calls[-1].type == "cpu"


def test_make_generator_on_cpu_model_uses_cpu(tokenizer_dir):
    from kawi.tokenizer import KawiTokenizer

    torch.manual_seed(0)
    m = GenerateProbe(tiny_cfg()).eval()
    out = make_generator(m, KawiTokenizer(tokenizer_dir), max_new_tokens=2)("Sapa singkat dong:")
    assert isinstance(out, str)
    assert m.calls and m.calls[-1].type == "cpu"


# ------------------------------------------- NaN guard (Lauca F-04, archived)
def test_train_skips_save_on_nan():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "src" / "kawi" / "train.py").read_text()
    assert 'if stop_reason != "nan":\n        _save()' in src
