"""Katalog sumber korpus pretraining Lauca.

Setiap *bagian* (part) diproses dalam satu sesi Kaggle CPU dan menghasilkan shard
`train_<part>_NNNN.bin`. Awalan part sebelum "-" adalah nama sumber yang dipakai `train.mix`
di config (py, code, git, en, id).

Semua dataset di bawah dibaca langsung dari Hugging Face secara streaming. Lisensi & syarat:
- bigcode/starcoderdata: gated, wajib klik "agree" pada Terms of Use The Stack (sekali saja).
- jon-tow/starcoderdata-python-edu: CC-BY-4.0 (turunan starcoderdata, diberi skor edukatif).
- HuggingFaceTB/smollm-corpus (fineweb-edu-dedup): ODC-By 1.0.
- HuggingFaceFW/fineweb-2 (ind_Latn): ODC-By 1.0.  wikimedia/wikipedia (20231101.id): CC BY-SA 4.0.
"""

from __future__ import annotations

import itertools
import random
import re
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field

SCD = "bigcode/starcoderdata"
PY_EDU = "jon-tow/starcoderdata-python-edu"
FW_EDU = "HuggingFaceTB/smollm-corpus"
FW2 = "HuggingFaceFW/fineweb-2"
WIKI = "wikimedia/wikipedia"

# 12 bahasa selain Python, dipilih karena dominan di industri & dokumentasi Indonesia
CODE_LANGS = ["javascript", "typescript", "java", "c", "cpp", "c-sharp", "go", "rust", "php", "kotlin",
              "shell", "sql"]


@dataclass
class Source:
    repo: str
    files: list[str]
    min_score: int | None = None  # filter `int_score` (python-edu)


@dataclass
class Part:
    kind: str  # text | code
    sources: list[Source]
    max_tokens: int = 0  # batas token train per bagian (0 = habiskan sumber)
    langid: bool = False  # filter bahasa Indonesia (hanya untuk Wikipedia/web campuran)
    fim_rate: float = 0.0
    meta_rate: float = 0.0
    notes: str = ""
    extra: dict = field(default_factory=dict)


def _scd(lang: str, i: int) -> Source:
    return Source(SCD, [f"{lang}/train-{i:05d}-of-*.parquet"])


PARTS: dict[str, Part] = {
    # --- Indonesia (mix 20%) ---
    "id-p00": Part("text", [Source(WIKI, ["20231101.id/*.parquet"]), Source(FW2, ["data/ind_Latn/test/*.parquet"])],
                   langid=True, notes="Wikipedia id + FineWeb-2 ind_Latn test"),
    "id-p01": Part("text", [Source(FW2, ["data/ind_Latn/train/000_00000.parquet"])], max_tokens=1_000_000_000),
    "id-p02": Part("text", [Source(FW2, ["data/ind_Latn/train/000_00001.parquet"])], max_tokens=1_000_000_000),
    # --- Inggris edukatif (mix 30%) ---
    "en-p00": Part("text", [Source(FW_EDU, [f"fineweb-edu-dedup/train-{i:05d}-of-00234.parquet" for i in (0, 1)])],
                   max_tokens=1_000_000_000),
    "en-p01": Part("text", [Source(FW_EDU, [f"fineweb-edu-dedup/train-{i:05d}-of-00234.parquet" for i in (2, 3)])],
                   max_tokens=1_000_000_000),
    # --- Python edukatif (mix 20%) ---
    "py-p00": Part("code", [Source(PY_EDU, [f"data/train-{i:05d}-of-00125.parquet" for i in range(0, 40)], 3)],
                   max_tokens=1_200_000_000, fim_rate=0.5, meta_rate=0.5),
    "py-p01": Part("code", [Source(PY_EDU, [f"data/train-{i:05d}-of-00125.parquet" for i in range(40, 80)], 3)],
                   max_tokens=1_200_000_000, fim_rate=0.5, meta_rate=0.5),
    # --- 12 bahasa lain (mix 22%) ---
    "code-p00": Part("code", [_scd(lang, 0) for lang in CODE_LANGS], max_tokens=1_200_000_000, fim_rate=0.5,
                     meta_rate=0.5),
    "code-p01": Part("code", [_scd(lang, 1) for lang in CODE_LANGS], max_tokens=1_200_000_000, fim_rate=0.5,
                     meta_rate=0.5),
    # --- commit, issue, notebook (mix 8%): bahan belajar review, debugging, dan penjelasan ---
    "git-p00": Part("code", [_scd("git-commits-cleaned", 0), _scd("github-issues-filtered-structured", 0),
                             _scd("jupyter-scripts-dedup-filtered", 0)], max_tokens=600_000_000),
}


# starcoderdata menyisipkan metadata di awal file, mis. "<gh_stars>1-10\n" atau "<reponame>a/b<filename>x.py"
_SCD_META = re.compile(r"^(?:<(?:reponame|filename|gh_stars)>[^<\n]*)+\n?")


def _record(r: dict) -> dict | None:
    text = r.get("content") or r.get("text")
    if text:
        text = _SCD_META.sub("", text)
    if not text:
        return None
    return {"text": text, "repo": r.get("max_stars_repo_name"), "path": r.get("max_stars_repo_path")}


def stream_source(src: Source) -> Iterator[dict]:
    from datasets import load_dataset

    ds = load_dataset(src.repo, data_files=src.files, split="train", streaming=True)
    for r in ds:
        if src.min_score is not None and (r.get("int_score") or 0) < src.min_score:
            continue
        rec = _record(r)
        if rec:
            yield rec


def interleave(iters: list[Iterator], weights: list[float] | None = None, seed: int = 0) -> Iterator:
    """Ambil dokumen dari beberapa sumber bergantian (acak berbobot) sampai semua habis."""
    rng = random.Random(seed)
    live = list(range(len(iters)))
    w = list(weights or [1.0] * len(iters))
    while live:
        i = rng.choices(live, weights=[w[j] for j in live])[0]
        try:
            yield next(iters[i])
        except StopIteration:
            live.remove(i)


def stream_part(name: str) -> Iterator[dict]:
    part = PARTS[name]
    return interleave([stream_source(s) for s in part.sources], seed=zlib.crc32(name.encode()))


def tokenizer_sample(n_docs: int = 500_000, max_chars: int = 10_000, seed: int = 0) -> Iterator[str]:
    """Sampel untuk melatih tokenizer: ~45% kode, ~25% Inggris, ~30% Indonesia.

    Porsi Indonesia sengaja di atas porsinya di pretraining (20%) supaya kata Indonesia tetap
    mendapat token utuh dan tidak terpecah jadi banyak potongan.
    """
    from lauca.data.clean import normalize_text

    groups = {
        "code": ([PARTS["py-p00"].sources[0], *PARTS["code-p00"].sources, PARTS["git-p00"].sources[0]], 0.45),
        "en": (PARTS["en-p00"].sources, 0.25),
        "id": (PARTS["id-p00"].sources, 0.30),
    }
    iters, weights = [], []
    for srcs, share in groups.values():
        for s in srcs:
            iters.append(stream_source(s))
            weights.append(share / len(srcs))
    for d in itertools.islice(interleave(iters, weights, seed), n_docs):
        yield normalize_text(d["text"][:max_chars], code=True)
