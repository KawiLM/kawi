"""Tokenizer BPE byte-level milik Lauca, dilatih dari korpus campuran kode + Inggris + Indonesia.

Token spesial (urutan ID tetap, JANGAN diubah setelah pretraining dimulai):
    0 <|pad|>  1 <|bos|>  2 <|eos|>
    3 <|system|>  4 <|user|>  5 <|assistant|>  6 <|end|>        percakapan
    7 <|fim_prefix|>  8 <|fim_middle|>  9 <|fim_suffix|>          fill-in-the-middle
    10 <|repo_name|>  11 <|file_sep|>                             konteks antarfile
    12 <|think|>  13 <|/think|>                                   penalaran bertahap (SFT)
    14 <|tool_call|>  15 <|tool_result|>                          interaksi alat (jangka panjang)
    16-23 <|reserved_0|> .. <|reserved_7|>                        cadangan
Token 12-23 sengaja dipesan sekarang supaya kemampuan baru tidak memaksa tokenizer diganti.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

SPECIAL_TOKENS = [
    "<|pad|>", "<|bos|>", "<|eos|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|repo_name|>", "<|file_sep|>",
    "<|think|>", "<|/think|>", "<|tool_call|>", "<|tool_result|>",
    *(f"<|reserved_{i}|>" for i in range(8)),
]
PAD, BOS, EOS, SYSTEM, USER, ASSISTANT, END = range(7)
FIM_PREFIX, FIM_MIDDLE, FIM_SUFFIX, REPO_NAME, FILE_SEP = range(7, 12)
THINK, THINK_END, TOOL_CALL, TOOL_RESULT = range(12, 16)
_SPECIAL_RE = re.compile("|".join(re.escape(t) for t in SPECIAL_TOKENS))


def strip_special(text: str) -> str:
    """Hapus string token spesial dari teks mentah (mis. file kode yang kebetulan memuatnya),
    supaya token spesial hanya muncul dari pipeline, tidak bisa disuntik lewat data."""
    return _SPECIAL_RE.sub("", text)


ROLE_TOKEN = {"system": SYSTEM, "user": USER, "assistant": ASSISTANT}

# Template Jinja untuk tokenizer_config.json (dipakai transformers / llama.cpp --jinja).
# Pesan asisten boleh punya `reasoning` (langkah berpikir) yang ditulis di antara <|think|> .. <|/think|>.
CHAT_TEMPLATE = (
    "{{ '<|bos|>' }}{% for m in messages %}"
    "{{ '<|' + m['role'] + '|>\n' }}"
    "{% if m['reasoning'] is defined and m['reasoning'] %}{{ '<|think|>' + m['reasoning'] + '<|/think|>' }}{% endif %}"
    "{{ m['content'] + '<|end|>\n' }}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}"
)


def train_tokenizer(texts: Iterable[str], vocab_size: int, out_dir: str | Path, min_frequency: int = 2) -> Path:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    for i, s in enumerate(SPECIAL_TOKENS):
        if tok.token_to_id(s) != i:
            raise RuntimeError(f"ID token spesial {s} bukan {i}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok.save(str(out / "tokenizer.json"))
    (out / "tokenizer_meta.json").write_text(
        json.dumps({"vocab_size": tok.get_vocab_size(), "special_tokens": SPECIAL_TOKENS}, indent=2) + "\n"
    )
    return out / "tokenizer.json"


class LaucaTokenizer:
    def __init__(self, path: str | Path) -> None:
        from tokenizers import Tokenizer

        p = Path(path)
        self.path = p / "tokenizer.json" if p.is_dir() else p
        self.tok = Tokenizer.from_file(str(self.path))

    @property
    def vocab_size(self) -> int:
        return self.tok.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self.tok.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=skip_special)

    def encode_document(self, text: str) -> list[int]:
        return [BOS, *self.encode(text), EOS]

    def encode_chat(self, messages: list[dict], add_generation_prompt: bool = False) -> tuple[list[int], list[int]]:
        """Kembalikan (ids, labels). Label -100 untuk semua token kecuali isi jawaban asisten + <|end|>."""
        ids, labels = [BOS], [-100]
        nl = self.encode("\n")
        for m in messages:
            role = m["role"]
            if role not in ROLE_TOKEN:
                raise ValueError(f"role tidak dikenal: {role}")
            head = [ROLE_TOKEN[role], *nl]
            think = [THINK, *self.encode(m["reasoning"]), THINK_END] if m.get("reasoning") else []
            body = [*think, *self.encode(m["content"]), END]
            ids += head + body + nl
            if role == "assistant":
                labels += [-100] * len(head) + body + [-100] * len(nl)
            else:
                labels += [-100] * (len(head) + len(body) + len(nl))
        if add_generation_prompt:
            ids += [ASSISTANT, *nl]
            labels += [-100] * (1 + len(nl))
        return ids, labels


def iter_texts(paths: Iterable[str | Path], field: str = "text") -> Iterator[str]:
    """Baca teks dari .txt (satu dokumen per baris kosong ganda) atau .jsonl (field `text`)."""
    from lauca.io import read_jsonl

    for p in map(Path, paths):
        if p.suffix == ".jsonl":
            for r in read_jsonl(p):
                if r.get(field):
                    yield r[field]
        else:
            for doc in p.read_text(encoding="utf-8").split("\n\n"):
                if doc.strip():
                    yield doc.strip()
