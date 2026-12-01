"""Tokenisasi korpus ke shard biner uint16 + pemuat batch berbasis memmap.

Format: `<split>_<nnnn>.bin` berisi token uint16 berurutan (dokumen dipisah BOS/EOS),
plus `meta.json` berisi jumlah token, byte teks, dan vocab_size.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .clean import normalize_text, scrub_pii
from .langid import is_indonesian


def iter_clean_docs(
    texts: Iterable[str],
    min_chars: int = 200,
    require_indonesian: bool = True,
    dedup: bool = True,
    stats: dict | None = None,
):
    """Normalisasi, buang PII, filter bahasa & panjang, dedup exact (hash)."""
    seen: set[bytes] = set()
    st = stats if stats is not None else {}
    for k in ("in", "short", "lang", "dup", "out"):
        st.setdefault(k, 0)
    for t in texts:
        st["in"] += 1
        t = scrub_pii(normalize_text(t))
        if len(t) < min_chars:
            st["short"] += 1
            continue
        if require_indonesian and not is_indonesian(t):
            st["lang"] += 1
            continue
        if dedup:
            h = hashlib.blake2b(t.lower().encode(), digest_size=12).digest()
            if h in seen:
                st["dup"] += 1
                continue
            seen.add(h)
        st["out"] += 1
        yield t


class ShardWriter:
    def __init__(self, out_dir: str | Path, split: str, shard_tokens: int = 100_000_000, prefix: str = "") -> None:
        self.dir = Path(out_dir)
        self.prefix = prefix
        self.dir.mkdir(parents=True, exist_ok=True)
        self.split, self.shard_tokens = split, shard_tokens
        self.buf: list[np.ndarray] = []
        self.buf_len = 0
        self.n_shards = 0
        self.tokens = 0
        self.bytes = 0
        self.docs = 0

    def add(self, ids: list[int], n_bytes: int) -> None:
        self.buf.append(np.asarray(ids, dtype=np.uint16))
        self.buf_len += len(ids)
        self.tokens += len(ids)
        self.bytes += n_bytes
        self.docs += 1
        if self.buf_len >= self.shard_tokens:
            self.flush()

    def flush(self) -> None:
        if not self.buf_len:
            return
        arr = np.concatenate(self.buf)
        arr.tofile(self.dir / f"{self.split}_{self.prefix}{self.n_shards:04d}.bin")
        self.n_shards += 1
        self.buf, self.buf_len = [], 0

    def summary(self) -> dict:
        return {"tokens": self.tokens, "bytes": self.bytes, "docs": self.docs, "shards": self.n_shards}


def build_shards(
    texts: Iterable[str],
    tokenizer,
    out_dir: str | Path,
    val_every: int = 200,
    shard_tokens: int = 100_000_000,
    batch_docs: int = 256,
    part: str = "",
    **clean_kwargs,
) -> dict:
    """Tulis shard train/val. Setiap dokumen ke-`val_every` masuk val (deterministik).

    `part` (mis. "p03") dipakai saat korpus diproses bertahap di beberapa sesi:
    nama shard jadi `train_p03_0000.bin` dan meta disimpan ke `meta_p03.json`.
    """
    prefix = f"{part}_" if part else ""
    if tokenizer.vocab_size > 65535:
        raise ValueError("vocab_size > 65535 tidak muat di uint16")
    stats: dict = {}
    writers = {s: ShardWriter(out_dir, s, shard_tokens, prefix) for s in ("train", "val")}
    batch: list[str] = []
    i = 0

    def _flush_batch():
        nonlocal i
        for doc, ids in zip(batch, tokenizer.encode_batch(batch), strict=True):
            split = "val" if i % val_every == val_every - 1 else "train"
            writers[split].add([1, *ids, 2], len(doc.encode("utf-8")))
            i += 1
        batch.clear()

    for doc in iter_clean_docs(texts, stats=stats, **clean_kwargs):
        batch.append(doc)
        if len(batch) >= batch_docs:
            _flush_batch()
    _flush_batch()
    for w in writers.values():
        w.flush()
    meta = {
        "vocab_size": tokenizer.vocab_size,
        "dtype": "uint16",
        "filter": stats,
        "train": writers["train"].summary(),
        "val": writers["val"].summary(),
    }
    name = f"meta_{part}.json" if part else "meta.json"
    (Path(out_dir) / name).write_text(json.dumps(meta, indent=2) + "\n")
    return meta


class TokenLoader:
    """Ambil potongan acak sepanjang seq_len+1 dari shard (memmap, hemat RAM)."""

    def __init__(self, data_dir: str | Path, split: str, seq_len: int, seed: int = 0) -> None:
        files = sorted(Path(data_dir).glob(f"{split}_*.bin"))
        if not files:
            raise FileNotFoundError(f"tidak ada shard {split}_*.bin di {data_dir}")
        self.maps = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
        self.maps = [m for m in self.maps if len(m) > seq_len + 1]
        if not self.maps:
            raise ValueError(f"shard {split} lebih pendek dari seq_len={seq_len}")
        self.sizes = np.array([len(m) - seq_len - 1 for m in self.maps], dtype=np.float64)
        self.p = self.sizes / self.sizes.sum()
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)

    @property
    def total_tokens(self) -> int:
        return int(sum(len(m) for m in self.maps))

    def batch(self, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        shard_idx = self.rng.choice(len(self.maps), size=batch_size, p=self.p)
        x = np.empty((batch_size, self.seq_len), dtype=np.int64)
        y = np.empty_like(x)
        for b, s in enumerate(shard_idx):
            start = int(self.rng.integers(0, self.sizes[s] + 1))
            chunk = np.asarray(self.maps[s][start : start + self.seq_len + 1], dtype=np.int64)
            x[b], y[b] = chunk[:-1], chunk[1:]
        return x, y

    def sequential(self, batch_size: int, max_tokens: int | None = None):
        """Iterasi berurutan tanpa overlap untuk evaluasi deterministik."""
        used = 0
        xs, ys = [], []
        for m in self.maps:
            for start in range(0, len(m) - self.seq_len - 1, self.seq_len):
                chunk = np.asarray(m[start : start + self.seq_len + 1], dtype=np.int64)
                xs.append(chunk[:-1])
                ys.append(chunk[1:])
                used += self.seq_len
                if len(xs) == batch_size:
                    yield np.stack(xs), np.stack(ys)
                    xs, ys = [], []
                if max_tokens and used >= max_tokens:
                    if xs:
                        yield np.stack(xs), np.stack(ys)
                    return
        if xs:
            yield np.stack(xs), np.stack(ys)
