"""Ubah feedback menjadi data training.

- SFT: jawaban yang di-like (+1), atau koreksi dari pengguna.
- DPO: pasangan (chosen=koreksi, rejected=jawaban asli) untuk jawaban yang di-dislike.

Semua keluaran melewati scrub PII dan filter bahasa. Tetap tinjau manual
sebelum dipakai training (lihat docs/automation.md).
"""

from __future__ import annotations

from lauca.data.clean import normalize_text, scrub_pii
from lauca.data.langid import is_indonesian


def _clean(text: str) -> str:
    return scrub_pii(normalize_text(text))


def _prompt_msgs(row: dict) -> list[dict]:
    return [{"role": m["role"], "content": _clean(m["content"])} for m in row["messages"]
            if m["role"] in ("system", "user", "assistant")]


def export_sft(rows: list[dict], min_chars: int = 20) -> list[dict]:
    out = []
    for row in rows:
        if row["rating"] == 1:
            answer = row["answer"]
        elif row.get("correction"):
            answer = row["correction"]
        else:
            continue
        answer = _clean(answer)
        if len(answer) < min_chars or not is_indonesian(answer):
            continue
        out.append({"messages": _prompt_msgs(row) + [{"role": "assistant", "content": answer}],
                    "source": f"feedback:{row['id']}"})
    return out


def export_dpo(rows: list[dict], min_chars: int = 20) -> list[dict]:
    out = []
    for row in rows:
        if row["rating"] != -1 or not row.get("correction"):
            continue
        chosen, rejected = _clean(row["correction"]), _clean(row["answer"])
        if len(chosen) < min_chars or chosen == rejected or not is_indonesian(chosen):
            continue
        out.append({"prompt": _prompt_msgs(row), "chosen": chosen, "rejected": rejected,
                    "source": f"feedback:{row['id']}"})
    return out
