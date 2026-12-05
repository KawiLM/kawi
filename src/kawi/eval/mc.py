"""Evaluasi pengetahuan lintas bidang lewat soal pilihan ganda (log-likelihood, tanpa generate).

Setiap pilihan dinilai dari log-probabilitas teks jawabannya setelah konteks
`Question: ...\\nAnswer:` (format *cloze*). Format ini lebih bermakna untuk model kecil daripada
meminta huruf A/B/C/D, karena model base belum terbiasa dengan format soal pilihan ganda.

Dua skor dilaporkan:
- `acc`: pilihan dengan jumlah log-prob terbesar.
- `acc_norm`: log-prob dibagi panjang jawaban (karakter), supaya jawaban panjang tidak dirugikan.

Tebakan acak MMLU = 0,25. Model 100M diperkirakan masih dekat angka itu; metrik ini disiapkan
untuk memantau tren dan untuk model yang lebih besar.
"""

from __future__ import annotations

import json
from pathlib import Path

# Subjek MMLU (Hendrycks dkk., 2021, arXiv:2009.03300) yang paling dekat dengan bidang Kawi.
ENG_SUBJECTS = (
    "college_computer_science",
    "high_school_computer_science",
    "computer_security",
    "machine_learning",
    "electrical_engineering",
    "college_mathematics",
)


def load_mc(name: str, limit: int | None = None) -> list[dict]:
    """`mmlu-eng` (semua subjek di atas), `mmlu:<subjek>`, atau path .jsonl.

    Format item: {"id", "subject", "question", "choices": [...], "answer": indeks_benar}.
    """
    items: list[dict] = []
    if name.endswith(".jsonl"):
        for i, line in enumerate(Path(name).read_text(encoding="utf-8").splitlines()):
            if line.strip():
                r = json.loads(line)
                r.setdefault("id", f"{Path(name).stem}/{i}")
                r.setdefault("subject", Path(name).stem)
                items.append(r)
    else:
        from datasets import load_dataset

        if name == "mmlu-eng":
            subjects = ENG_SUBJECTS
        elif name.startswith("mmlu:"):
            subjects = (name.split(":", 1)[1],)
        else:
            raise ValueError(f"set soal tidak dikenal: {name}")
        for sub in subjects:
            for i, r in enumerate(load_dataset("cais/mmlu", sub, split="test")):
                items.append({"id": f"{sub}/{i}", "subject": sub, "question": r["question"],
                              "choices": list(r["choices"]), "answer": int(r["answer"])})
    return items[:limit] if limit else items


def context_of(item: dict) -> str:
    return f"Question: {item['question'].strip()}\nAnswer:"


def make_scorer(model, tokenizer, device: str = "cpu"):
    """Fungsi (konteks, [lanjutan...]) -> [jumlah log-prob tiap lanjutan]."""
    import torch
    import torch.nn.functional as F

    from kawi.tokenizer import BOS

    max_len = model.cfg.max_seq_len

    @torch.no_grad()
    def _score(context: str, continuations: list[str]) -> list[float]:
        ctx = [BOS, *tokenizer.encode(context)]
        out = []
        for cont in continuations:
            c = tokenizer.encode(cont)
            if not c:
                raise ValueError(f"pilihan MC kosong setelah tokenisasi: {cont!r}")
            ids = (ctx + c)[-max_len:]
            n = min(len(c), len(ids) - 1)
            x = torch.tensor([ids[:-1]], device=device)
            tgt = torch.full_like(x, -100)
            tgt[0, -n:] = torch.tensor(ids[-n:], device=device)
            logits, _ = model(x, tgt)
            logp = F.log_softmax(logits.float(), dim=-1)
            mask = tgt[0] != -100
            out.append(float(logp[0, mask].gather(-1, tgt[0, mask].unsqueeze(-1)).sum()))
        return out

    return _score


def evaluate_mc(items: list[dict], score) -> dict:
    per_subject: dict[str, list[tuple[bool, bool]]] = {}
    for it in items:
        conts = [" " + c.strip() for c in it["choices"]]
        lp = score(context_of(it), conts)
        raw = max(range(len(lp)), key=lambda i: lp[i])
        norm = max(range(len(lp)), key=lambda i: lp[i] / max(1, len(conts[i])))
        per_subject.setdefault(it["subject"], []).append((raw == it["answer"], norm == it["answer"]))

    def _acc(rows, j):
        return round(sum(r[j] for r in rows) / len(rows), 4) if rows else 0.0

    every = [r for rows in per_subject.values() for r in rows]
    return {
        "n": len(every),
        "acc": _acc(every, 0),
        "acc_norm": _acc(every, 1),
        "by_subject": {s: {"n": len(r), "acc": _acc(r, 0), "acc_norm": _acc(r, 1)} for s, r in per_subject.items()},
    }


def merge_into(path: str | Path, key: str, value: dict) -> dict:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    data.setdefault("knowledge", {})[key] = value
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data
