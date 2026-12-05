"""Test regresi hasil audit eksternal (AUD-011, 012, 013, 015, 006, 007, 008, 010, 017)."""
import json
from pathlib import Path

import numpy as np
import pytest

from kawi.cli import main
from kawi.data import clean_records, dedup_records, to_messages
from kawi.data.clean import scrub_pii
from kawi.eval import check_format


def test_content_none_bukan_literal_none():
    """AUD-011: content: null harus jadi string kosong (record kosong ditolak), bukan 'None'."""
    msgs = to_messages({"messages": [{"role": "user", "content": None}]})
    assert msgs[0]["content"] == ""
    stats: dict = {}
    out = list(clean_records([{"messages": [{"role": "user", "content": None}]}], stats=stats))
    assert out == []  # ditolak sebagai konten kosong


def test_scrub_pii_tidak_salak_kode():
    """AUD-012: konstanta teknis/versi tidak boleh dianggap PII."""
    assert scrub_pii("pip install pkg@1.2.3") == "pip install pkg@1.2.3"
    assert "port = 10812345678" == scrub_pii("port = 10812345678")
    # PII asli tetap terscrub
    assert "[TELEPON]" in scrub_pii("hubungi 081234567890 ya")
    assert "[EMAIL]" in scrub_pii("kirim ke budi.santoso@example.com ya")


def test_dedup_ikut_menghitung_jawaban_assistant():
    """AUD-013: prompt sama tapi jawaban berbeda BUKAN duplikat."""
    a = {"messages": [{"role": "user", "content": "apa itu python?"},
                      {"role": "assistant",
                       "content": "python adalah ular besar yang bisa terbang sangat jauh sekali"}]}
    b = {"messages": [{"role": "user", "content": "apa itu python?"},
                      {"role": "assistant",
                       "content": "python adalah bahasa pemrograman untuk machine learning modern"}]}
    kept = dedup_records([a, b], threshold=0.9)
    assert len(kept) == 2


def test_check_format_python_wajib_tag():
    """AUD-015: blok ``` telanjang bukan python — tidak boleh diparse sebagai kode."""
    assert not check_format("```\nprint('x')\n```", "code:python")
    assert check_format("```python\nprint('x')\n```", "code:python")
    assert check_format("```py\nx = 1\n```", "code:python")


def test_gate_current_hilang_menghasilkan_error(capsys):
    """AUD-006: --current diberikan tapi file tidak ada = error, bukan diam-diam lolos."""
    cand = Path("/tmp/audit-gate-cand.json")
    cand.write_text(json.dumps({"bpb": 1.0}))
    with pytest.raises(SystemExit) as e:
        main(["gate", "--candidate", str(cand), "--current", "/tmp/audit-tidak-ada.json"])
    assert e.value.code == 2
    assert "tidak ditemukan" in capsys.readouterr().out
    cand.unlink()


def test_forward_return_last_only():
    """AUD-007: return_last_only=False mengembalikan logit penuh (B, T, V)."""
    import torch

    from kawi.model import Kawi, KawiConfig
    cfg = KawiConfig(vocab_size=97, dim=32, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=64, max_seq_len=32)
    m = Kawi(cfg).eval()
    idx = torch.randint(1, 97, (2, 5))
    with torch.no_grad():
        last, _ = m(idx)
        full, _ = m(idx, return_last_only=False)
    assert last.shape == (2, 1, 97)
    assert full.shape == (2, 5, 97)


def test_generate_tolak_prompt_penuh():
    """AUD-008: prompt == max_seq_len + max_new_tokens > 0 harus ValueError, bukan over-output."""
    import torch

    from kawi.model import Kawi, KawiConfig
    cfg = KawiConfig(vocab_size=97, dim=32, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=64, max_seq_len=16)
    m = Kawi(cfg).eval()
    idx = torch.randint(1, 97, (1, 16))
    with pytest.raises(ValueError):
        m.generate(idx, max_new_tokens=4)


def test_autograd_pow_nol_grad_nol():
    """AUD-010a: (0 ** 0.5).backward() gradiennya 0, bukan inf."""
    from kawi.scratch import Tensor

    x = Tensor(np.array([0.0]), requires_grad=True)
    (x**0.5).backward()
    assert np.isfinite(x.grad).all()


def test_autograd_backward_graf_dalam():
    """AUD-010b: backward() iteratif — graf dalam 10.000 node tidak RecursionError."""
    from kawi.scratch import Tensor

    x = Tensor(np.array([1.0]), requires_grad=True)
    y = x
    for _ in range(10_000):
        y = y + 1.0
    y.backward()
    assert float(x.grad[0]) == 1.0
