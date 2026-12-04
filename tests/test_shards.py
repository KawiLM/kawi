import json

import numpy as np

from kawi.data.shards import TokenLoader, iter_clean_docs


def test_clean_docs_filters():
    st = {}
    docs = ["pendek", "The cat is on the table and it is very happy with the food. " * 10,
            "Saya dan kamu pergi ke pasar untuk membeli sayur yang segar. " * 5,
            "Saya dan kamu pergi ke pasar untuk membeli sayur yang segar. " * 5,
            "Hubungi 081234567890 atau a@b.com, saya akan membantu kamu dengan cepat dan tidak lama. " * 3]
    out = list(iter_clean_docs(docs, min_chars=50, stats=st))
    assert st == {"in": 5, "short": 1, "lang": 1, "dup": 1, "out": 2}
    assert "[TELEPON]" in out[1]["text"] and "[EMAIL]" in out[1]["text"]


def test_shards_and_loader(shard_dir):
    meta = json.loads((shard_dir / "meta.json").read_text())
    assert meta["train"]["tokens"] > 0 and meta["val"]["docs"] == 30
    ld = TokenLoader(shard_dir, "train", seq_len=32, seed=0)
    x, y = ld.batch(4)
    assert x.shape == (4, 32) and np.array_equal(x[:, 1:], y[:, :-1])
    assert x.max() < meta["vocab_size"]
    val = TokenLoader(shard_dir, "val", seq_len=32)
    batches = list(val.sequential(4, max_tokens=320))
    assert sum(b[0].shape[0] for b in batches) == 10


def test_val_shard_has_no_fim_or_metadata(tmp_path_factory, tokenizer_dir):
    """Dokumen val tidak boleh kena FIM maupun metadata repo (token spesial 7-11)."""
    import sys
    from pathlib import Path

    import numpy as np

    sys.path.insert(0, str(Path(__file__).parent))
    from conftest import make_code  # noqa: E402

    from kawi.data.shards import build_shards
    from kawi.tokenizer import KawiTokenizer

    out = tmp_path_factory.mktemp("shards_fim")
    tok = KawiTokenizer(tokenizer_dir)
    meta = build_shards(make_code(40), tok, out, val_every=3, min_chars=20, kind="code",
                        fim_rate=1.0, meta_rate=1.0, dedup=False)
    assert meta["val"]["docs"] > 0 and meta["fim_docs"] > 0
    for shard in sorted(out.glob("val_*.bin")):
        ids = np.fromfile(shard, dtype=np.uint16)
        assert len(ids) > 0
        for special in (7, 8, 9, 10, 11):  # fim_prefix/middle/suffix, repo_name, file_sep
            assert special not in ids, f"token spesial {special} bocor ke shard val"
    train_ids = np.concatenate([np.fromfile(f, dtype=np.uint16) for f in sorted(out.glob("train_*.bin"))])
    assert 7 in train_ids, "train harus tetap berisi FIM"


def test_small_corpus_val_fallback(tmp_path_factory, tokenizer_dir):
    """T-02: korpus kecil (tanpa dokumen ke-val) tetap menghasilkan shard val + meta fallback."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from conftest import make_corpus  # noqa: E402

    from kawi.data.shards import TokenLoader, build_shards
    from kawi.tokenizer import KawiTokenizer

    out = tmp_path_factory.mktemp("shards_small")
    meta = build_shards(make_corpus(20), KawiTokenizer(tokenizer_dir), out, val_every=200,
                        min_chars=50, dedup=False)
    assert list(out.glob("val_*.bin")), "korpus kecil harus tetap punya shard val"
    assert meta["val"]["fallback"] is True
    ld = TokenLoader(out, "val", seq_len=32)  # sebelum fix: FileNotFoundError
    assert ld.batch(2)[0].shape == (2, 32)


def test_val_every_must_be_positive(tokenizer_dir, tmp_path):
    """T-03: --val-every 0 ditolak di CLI (SystemExit 2) dan di build_shards (ValueError)."""
    import pytest

    from kawi.cli import build_parser
    from kawi.data.shards import build_shards
    from kawi.tokenizer import KawiTokenizer

    with pytest.raises(SystemExit) as e:
        build_parser().parse_args(["prepare", "x.txt", "--val-every", "0"])
    assert e.value.code == 2
    with pytest.raises(ValueError, match="val_every"):
        build_shards(["teks dokumen cukup panjang untuk lolos filter bahasa Indonesia. " * 3],
                     KawiTokenizer(tokenizer_dir), tmp_path, val_every=0)


def test_loader_mix_weights_must_be_positive(shard_dir):
    """T-06: bobot mix total <= 0 atau tidak finit -> ValueError, bukan ZeroDivisionError/NaN."""
    import pytest

    with pytest.raises(ValueError, match="mix"):
        TokenLoader(shard_dir, "train", seq_len=32, mix={"": 0.0})
    with pytest.raises(ValueError, match="mix"):
        TokenLoader(shard_dir, "train", seq_len=32, mix={"": float("nan")})
    with pytest.raises(ValueError, match="mix"):
        TokenLoader(shard_dir, "train", seq_len=32, mix={"": float("inf")})
    # mix valid tetap jalan
    TokenLoader(shard_dir, "train", seq_len=32, mix={"": 1.0}).batch(2)


def test_sequential_includes_last_window(tmp_path):
    """T-07: jendela terakhir valid tidak boleh terlewat (off-by-one)."""
    arr = np.arange(13, dtype=np.uint16)
    arr.tofile(tmp_path / "train_0000.bin")
    ld = TokenLoader(tmp_path, "train", seq_len=4)
    wins = list(ld.sequential(1))
    assert sum(b[0].shape[0] for b in wins) == 3  # start 0, 4, 8
    last = wins[-1]
    assert last[0][0][0] == 8 and last[0][0][-1] == 11 and last[1][0][-1] == 12  # x: 8..11, y sampai 12


def test_build_shards_progress_callback(tmp_path, tokenizer_dir, corpus):
    from kawi.data.shards import build_shards
    from kawi.tokenizer import KawiTokenizer

    calls = []
    build_shards(corpus, KawiTokenizer(tokenizer_dir), tmp_path, val_every=10,
                 batch_docs=32, min_chars=50, dedup=False,
                 progress=lambda docs, tokens, elapsed: calls.append((docs, tokens)))
    assert calls, "progress callback tidak dipanggil"
    docs_last, tokens_last = calls[-1]
    assert docs_last > 0 and tokens_last > 0


def test_build_shards_time_guard(tmp_path, tokenizer_dir, corpus):
    from kawi.data.shards import build_shards
    from kawi.tokenizer import KawiTokenizer

    meta = build_shards(corpus, KawiTokenizer(tokenizer_dir), tmp_path, val_every=10,
                        batch_docs=8, min_chars=50, dedup=False, stop_after_s=0.0)
    assert meta["filter"].get("berhenti") in (None, "max_tokens")
    # stop_after_s sangat kecil: harus berhenti rapi dengan penanda time_guard
    meta = build_shards(corpus, KawiTokenizer(tokenizer_dir), tmp_path, val_every=10,
                        batch_docs=1, min_chars=50, dedup=False, stop_after_s=1e-9)
    assert meta["filter"].get("berhenti") == "time_guard"
