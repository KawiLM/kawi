"""Deduplikasi dan deteksi kontaminasi golden set (n-gram Jaccard)."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable

_TOKEN = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


def shingles(text: str, n: int = 5) -> set[str]:
    toks = _tokens(text)
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _user_text(rec: dict) -> str:
    if "messages" in rec:
        return "\n".join(m["content"] for m in rec["messages"] if m["role"] == "user")
    return str(rec.get("prompt", ""))


def dedup_records(records: Iterable[dict], threshold: float = 0.8, n: int = 5) -> list[dict]:
    """Hapus duplikat persis (hash) dan hampir-duplikat (Jaccard >= threshold) pada prompt.

    O(N^2) pada kandidat; cukup untuk puluhan ribu contoh. Ganti MinHash/LSH bila lebih besar.
    """
    seen_hash: set[str] = set()
    kept: list[dict] = []
    kept_sh: list[set[str]] = []
    for rec in records:
        text = _user_text(rec)
        h = hashlib.sha1(" ".join(_tokens(text)).encode()).hexdigest()
        if h in seen_hash:
            continue
        sh = shingles(text, n)
        if any(jaccard(sh, other) >= threshold for other in kept_sh):
            continue
        seen_hash.add(h)
        kept.append(rec)
        kept_sh.append(sh)
    return kept


def find_contamination(
    train: Iterable[dict], golden: Iterable[dict], threshold: float = 0.5, n: int = 5
) -> list[tuple[int, str, float]]:
    """Kembalikan (indeks_train, id_golden, skor) untuk contoh train yang mirip golden set."""
    gold = [(g.get("id", str(i)), shingles(_user_text(g), n)) for i, g in enumerate(golden)]
    hits = []
    for i, rec in enumerate(train):
        sh = shingles(_user_text(rec), n)
        for gid, gsh in gold:
            s = jaccard(sh, gsh)
            if s >= threshold:
                hits.append((i, gid, s))
    return hits
