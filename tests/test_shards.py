import json

import numpy as np

from lauca.data.shards import TokenLoader, iter_clean_docs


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
