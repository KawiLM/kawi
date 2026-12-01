"""Buat README (model card) Hugging Face untuk rilis Lauca dari config + hasil eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

CARD = """---
license: {license}
language: [id]
library_name: transformers
pipeline_tag: text-generation
tags: [indonesian, lauca, from-scratch, llama-architecture, gguf]
datasets: [HuggingFaceFW/fineweb-2, wikimedia/wikipedia]
---

# Lauca {stage_title} v{version}

Model bahasa Indonesia **{params_m}M parameter yang dilatih dari nol**: arsitektur, tokenizer,
dan bobot dibuat sendiri, tidak diturunkan dari model lain.

| | |
|---|---|
| Arsitektur | decoder-only gaya Llama (RMSNorm, RoPE, SwiGLU, GQA) |
| Layer / dim / head (KV) | {n_layers} / {dim} / {n_heads} ({n_kv_heads}) |
| Konteks | {max_seq_len} token |
| Tokenizer | BPE byte-level {vocab_size} token, dilatih pada korpus Indonesia |
| Step dilatih | {step} |

## Evaluasi

| Metrik | Nilai |
|---|---|
{eval_rows}

`bpb` (bits-per-byte) dihitung pada split validasi korpus sendiri; makin kecil makin baik
dan bisa dibandingkan antar-tokenizer.

## Cara pakai

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("{repo}")
model = AutoModelForCausalLM.from_pretrained("{repo}")
{usage}
```

GGUF (llama.cpp): `llama-cli -m lauca-100m-{stage}-q8_0.gguf {gguf_flags}`

## Data

- [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) subset `ind_Latn` (ODC-By 1.0)
- [Wikipedia bahasa Indonesia](https://huggingface.co/datasets/wikimedia/wikipedia) `20231101.id` (CC BY-SA 4.0)

Korpus ditokenisasi ulang dengan pembersihan (normalisasi Unicode, sensor pola PII sederhana,
dedup exact). Shard tersimpan di `{data_repo}`.

## Keterbatasan

Model kecil yang dilatih dengan komputasi gratis: sering salah fakta, bisa mengulang, dan
{limits}. Jangan dipakai untuk keputusan penting.

Kode: https://github.com/aryasep-a/Lauca
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--eval", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--stage", choices=["base", "instruct"], required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--data-repo", default="aryasep-a/lauca-pretrain")
    p.add_argument("--license", default="apache-2.0")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    ev = json.loads(Path(a.eval).read_text())
    m = yaml.safe_load(Path(a.config).read_text())["model"]
    rows = []
    for k in ("loss", "ppl", "bpb", "tokens"):
        if k in ev:
            rows.append(f"| val {k} | {ev[k]} |")
    for k, v in (ev.get("golden") or {}).items():
        if k != "per_category" and v is not None:
            rows.append(f"| golden {k} | {v} |")
    base = a.stage == "base"
    repo = "aryasep-a/lauca-100m" if base else "aryasep-a/lauca-100m-instruct"
    usage = (
        'ids = tok("Indonesia adalah negara", return_tensors="pt")\n'
        "print(tok.decode(model.generate(**ids, max_new_tokens=64, do_sample=True)[0]))"
        if base
        else 'msgs = [{"role": "user", "content": "Apa itu fotosintesis?"}]\n'
        "ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors=\"pt\")\n"
        "print(tok.decode(model.generate(ids, max_new_tokens=128, do_sample=True)[0]))"
    )
    card = CARD.format(
        license=a.license,
        stage=a.stage,
        stage_title="100M (base)" if base else "100M Instruct",
        version=a.version,
        params_m=round(ev.get("meta", {}).get("params", 0) / 1e6, 1),
        step=ev.get("meta", {}).get("step", "?"),
        vocab_size=m.get("vocab_size") if m.get("vocab_size") != "auto" else 32000,
        eval_rows="\n".join(rows) or "| - | - |",
        repo=repo,
        usage=usage,
        gguf_flags='-p "Indonesia adalah negara"' if base else "-cnv --jinja",
        data_repo=a.data_repo,
        limits="hanya melanjutkan teks (belum mengikuti instruksi)" if base else "kemampuan instruksinya terbatas",
        **{k: m[k] for k in ("n_layers", "dim", "n_heads", "n_kv_heads", "max_seq_len")},
    )
    Path(a.out).write_text(card)
    print(f"model card ditulis ke {a.out}")


if __name__ == "__main__":
    main()
