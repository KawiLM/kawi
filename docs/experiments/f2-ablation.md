# F2 — Kawi-20M ablation

Log eksperimen F2. Satu file per run; keputusan resep 100M ditulis di bagian
**Keputusan** paling bawah dan hanya boleh diambil dari angka bpb per sumber.

## Setup bersama

- Model: 20M (dim 384, 6 layer, vocab 32k, seq 1024) — `configs/kawi-20m.yaml`.
- 3.000 step ≈ 0,8 miliar token, satu sesi Kaggle 2xT4 (~4–6 jam).
- Data: `KawiLM/kawi-corpus` (12 part, 11,67 miliar token — F1 selesai).
- Eval: bpb per sumber tiap 250 step; gate F2 = final recipe dipilih dari bpb.
- Urutan run: **a0 → a1 → a2 → a3** (satu sesi Kaggle per run, jangan paralel).

## Run

| ID | Perubahan | mix (py/code/git/tech/en/id) | Status | bpb per sumber |
|---|---|---|---|---|
| a0 | baseline (default mix) | 0.18/0.20/0.07/0.15/0.25/0.15 | dispatched | — |
| a1 | id 10% | 0.18/0.20/0.07/0.15/0.30/0.10 | belum | — |
| a2 | id 25% | 0.18/0.20/0.07/0.15/0.15/0.25 | belum | — |
| a3 | tech 25% | 0.18/0.20/0.07/0.25/0.15/0.15 | belum | — |

## Eksperimen lanjutan (butuh kerja tambahan, jadwal setelah a0–a3)

- **FIM 0 vs 0.5**: FIM di-bake saat `prepare` (`shards.py: fim_rate`), jadi butuh
  shard py/code tambahan dengan `fim_rate: 0` (2 sesi Kaggle prepare) sebelum bisa
  di-ablate. Gate: bpb `py` (left-to-right) tidak boleh memburuk dengan FIM 0.5.
- **Annealing 10% akhir dengan data edukatif**: butuh dukungan fase anneal di
  `train.py` (ganti mix pada fase akhir). Belum diimplementasi.
- **Vocab size**: tertunda; tokenizer 32k sudah rilis, ganti ukuran = ganti tokenizer.

## Keputusan

(belum ada — isi setelah a0–a3 selesai, berdasarkan bpb per sumber)
