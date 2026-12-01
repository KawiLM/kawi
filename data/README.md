# Data card Lauca

| Folder | Isi | Di-commit? |
|---|---|---|
| `eval/` | Golden set (`golden.jsonl`) dan rubrik | Ya. Jangan pernah dipakai untuk training |
| `seed/` | Contoh buatan tangan berkualitas tinggi | Ya |
| `raw/` | Data mentah (dataset publik, feedback) | Tidak, simpan di HF Datasets privat |
| `processed/` | `train.jsonl`, `validation.jsonl`, `stats.json` hasil `lauca prep` | Tidak, di-upload ke HF Datasets |

## Format

Satu baris JSON per contoh, format chat:

```json
{"id": "seed-001", "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}], "source": "handmade", "license": "CC-BY-4.0"}
```

Golden set: `{"id", "category", "prompt", "format"?, "must_refuse"?, "expect_indonesian"?}`.
Spesifikasi `format`: `list`, `numbered`, `table`, `json`, `max_words:N`, `min_items:N` (bisa digabung dengan koma).

## Sumber dan lisensi

Catat setiap sumber di tabel ini sebelum dipakai training.

| Sumber | Lisensi | Jumlah setelah prep | Catatan |
|---|---|---|---|
| Seed buatan tangan | CC-BY-4.0 | 8 | Target 150–200 untuk Lauca 1.0 |
| Feedback pengguna (VPS) | Persetujuan pengguna | 0 | Hanya baris dengan `consent = 1` |

## Aturan

- Tidak ada data pribadi. `lauca prep` menyamarkan NIK, nomor HP, dan email, tetapi tetap periksa manual.
- `lauca prep` otomatis membuang contoh yang mirip golden set (cek kontaminasi).
- Data sintetis dari model lain hanya boleh dari model yang lisensinya mengizinkan output dipakai untuk training.
