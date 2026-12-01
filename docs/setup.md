# Setup otomasi

Semua komputasi berat jalan di Kaggle (gratis). GitHub Actions hanya mengirim kernel,
dan Hugging Face menyimpan data, checkpoint, dan rilis.

## 1. Akun & token

1. Hugging Face: buat token **write** di https://huggingface.co/settings/tokens.
2. Kaggle: verifikasi nomor HP (wajib untuk GPU & internet), lalu buat API token di
   https://www.kaggle.com/settings (file `kaggle.json`).

## 2. GitHub secrets (Settings > Secrets and variables > Actions)

| Nama | Isi |
|---|---|
| `HF_TOKEN` | token write Hugging Face (dipakai workflow `release`) |
| `KAGGLE_USERNAME` | dari `kaggle.json` |
| `KAGGLE_KEY` | dari `kaggle.json` |

Variables opsional (kalau nama repo HF mau diganti): `LAUCA_DATA_REPO`, `LAUCA_CKPT_REPO`,
`LAUCA_SFT_CKPT_REPO`, `LAUCA_CONFIG`.

## 3. Kaggle Secrets

Kernel butuh `HF_TOKEN` di dalam Kaggle. Setelah kernel `lauca-prepare` dan `lauca-pretrain`
pertama kali dibuat oleh workflow:

1. Buka kernel di Kaggle, Edit, menu Add-ons > Secrets.
2. Tambahkan `HF_TOKEN`, centang untuk kernel tersebut, Save Version.

Sesi pertama mungkin gagal karena secret belum terpasang; jalankan ulang workflow setelah langkah ini.

## 4. Urutan menjalankan

1. Actions > `prepare-data` > part `p00`. Tunggu selesai di Kaggle (cek log kernel).
2. Ulangi untuk `p01`, lalu `p02`.
3. Actions > `pretrain` > Run workflow (setelah itu otomatis Senin & Kamis).
4. Setelah `summary.json` di `aryasep-a/lauca-100m-ckpt` menunjukkan step 10000:
   Actions > `release` > version `0.1.0`, stage `base`.

## 5. SFT (tahap instruct)

Untuk saat ini dijalankan manual di notebook Kaggle GPU:

```bash
lauca prep-sft data/raw/instruksi.jsonl --out-dir data/processed/sft
lauca train --config configs/lauca-100m-sft.yaml   # init_from = best.pt hasil pretraining
lauca eval --ckpt artifacts/lauca-100m-sft/best.pt --golden data/eval/golden.jsonl \
           --out artifacts/lauca-100m-sft/eval.json
```

Unggah `best.pt` + `eval.json` ke `aryasep-a/lauca-100m-instruct-ckpt`, lalu jalankan
`release` dengan stage `instruct`.
