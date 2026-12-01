# Data card Lauca

| Folder | Isi | Di-commit? |
|---|---|---|
| `eval/` | Golden set (`golden.jsonl`) dan rubrik untuk tahap instruct | Ya. Jangan pernah dipakai untuk training |
| `raw/` | Data instruksi mentah untuk SFT | Tidak |
| `processed/pretrain/` | Shard `train_*.bin` / `val_*.bin` (uint16) + `meta*.json` | Tidak, di HF Datasets `aryasep-a/lauca-pretrain` |
| `processed/sft/` | `train.jsonl`, `validation.jsonl`, `stats.json` hasil `lauca prep-sft` | Tidak |

## Korpus pretraining

| Bagian | Sumber | Lisensi | Filter |
|---|---|---|---|
| p00 | Wikipedia `20231101.id` + FineWeb-2 `ind_Latn` split test | CC BY-SA 4.0 / ODC-By 1.0 | normalisasi, PII, langid, dedup exact, min 200 karakter |
| p01 | FineWeb-2 `ind_Latn` `train/000_00000.parquet` | ODC-By 1.0 | normalisasi, PII, dedup exact, min 200 karakter |
| p02 | FineWeb-2 `ind_Latn` `train/000_00001.parquet` | ODC-By 1.0 | sama dengan p01 |

FineWeb-2 sudah difilter bahasa dan dideduplikasi oleh penyusunnya, jadi filter langid
heuristik kita hanya dipakai untuk p00. Setiap dokumen ke-200 masuk split val.

Format shard: token uint16 berurutan, tiap dokumen `<|bos|> ... <|eos|>`. `meta_pNN.json`
mencatat jumlah dokumen, token, byte, dan statistik filter.

## Data SFT

Satu baris JSON per contoh, format chat:

```json
{"id": "sft-001", "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}], "source": "handmade", "license": "CC-BY-4.0"}
```

Golden set: `{"id", "category", "prompt", "format"?, "must_refuse"?, "expect_indonesian"?}`.
Spesifikasi `format`: `list`, `numbered`, `table`, `json`, `max_words:N`, `min_items:N`.
