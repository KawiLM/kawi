# Siklus belajar otomatis

Tujuan: Lauca makin baik dari pemakaian nyata tanpa kamu menjalankan training manual tiap minggu,
tetapi **tidak pernah berubah tanpa persetujuanmu**.

## Alur

| Langkah | Di mana | Otomatis? |
|---|---|---|
| 1. Pengguna chat, beri like/dislike/koreksi (hanya jika centang izin) | VPS gateway → SQLite | Ya |
| 2. Ekspor feedback → `feedback_sft.jsonl`, `feedback_dpo.jsonl`, upload ke HF Dataset privat | `serve/upload_feedback.sh` (cron Minggu 08:00 WIB) | Ya |
| 3. Gabung seed + feedback + dataset publik → clean, scrub PII, dedup, buang yang mirip golden set | `scripts/build_dataset.py` di workflow `train` | Ya |
| 4. Lewati training kalau data baru < `MIN_NEW_EXAMPLES` (default 20), hemat kuota GPU | workflow `train` | Ya |
| 5. SFT QLoRA di Kaggle T4, eval golden set, ekspor GGUF, upload ke repo kandidat | `kaggle/train_kernel.py` | Ya |
| 6. Gerbang: tolak kalau metrik turun atau di bawah KPI | `lauca gate` | Ya |
| 7. Buka issue "kandidat siap ditinjau" | workflow `train` | Ya |
| 8. Tinjau jawaban, opsional nilai buta A/B | kamu | **Manual** |
| 9. Promosi ke repo rilis | workflow `promote` (environment `production`) | Satu klik |
| 10. VPS tarik GGUF baru, simpan versi sebelumnya untuk rollback | `serve/update_model.sh` (cron tiap jam) | Ya |

## Kenapa ada langkah manual

- **Data poisoning**: siapa pun bisa mengetik apa saja. Tanpa review, model bisa belajar hal buruk.
- **Privasi**: hanya baris dengan izin yang diekspor, PII disamarkan, tapi tetap periksa sampel.
- **Gerbang otomatis hanya mengukur yang bisa diukur** (bahasa, format, penolakan). Kebenaran isi
  tetap butuh mata manusia.

Untuk mengurangi kerja manual: tinjau hanya `feedback_dpo.jsonl` (pasangan koreksi) dan 20 sampel acak
dari `feedback_sft.jsonl` tiap minggu, sekitar 15–30 menit.

## Secrets & variables GitHub

| Nama | Jenis | Isi |
|---|---|---|
| `HF_TOKEN` | secret | Token Hugging Face (write) |
| `KAGGLE_USERNAME`, `KAGGLE_KEY` | secret | Dari kaggle.com → Settings → API |
| `LAUCA_FEEDBACK_REPO` | variable | mis. `aryasep-a/lauca-feedback` |

Di Kaggle: Add-ons → Secrets → `HF_TOKEN`. Kernel juga butuh akun Kaggle yang sudah verifikasi nomor HP
agar GPU dan internet aktif. Selama secrets belum diisi, workflow `train` otomatis dilewati.

## Lauca 1.5: DPO

`feedback_dpo.jsonl` sudah berformat `{prompt, chosen, rejected}` yang dipakai `trl.DPOTrainer`.
Tambahkan tahap DPO ke kernel setelah terkumpul ±300 pasangan yang sudah ditinjau.
