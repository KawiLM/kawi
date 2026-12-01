# Setup otomasi

Semua komputasi berat jalan di Kaggle (gratis). GitHub Actions hanya mengirim kernel,
dan Hugging Face menyimpan data, checkpoint, dan rilis.

## 1. Akun & token

1. Hugging Face: buat token **write** di https://huggingface.co/settings/tokens.
   Lalu buka https://huggingface.co/datasets/bigcode/starcoderdata, login, dan **terima Terms of
   Use**. Ini wajib sebelum sesi pertama, karena sampel tokenizer dan bagian `code-*`/`git-*`
   membaca StarCoderData (dataset gated).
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

Data disimpan di dataset HF privat `aryasep-a/lauca-corpus` (dibuat otomatis).

1. Actions > `prepare-data` > part `py-p00`. Sesi pertama juga melatih tokenizer dari sampel
   campuran (kode/Inggris/Indonesia). Tunggu selesai di Kaggle (cek log kernel).
2. Lanjutkan satu per satu: `code-p00` -> `git-p00` -> `tech-p00` -> `en-p00` -> `id-p00`, lalu
   sisanya (`tech-p01`, `py-p01`, `code-p01`, `en-p01`, `id-p01`, `id-p02`).
   **Jangan jalankan dua bagian bersamaan**: semua bagian memakai kernel Kaggle yang sama
   (`lauca-prepare`), jadi push kedua akan menimpa sesi pertama.
3. Actions > `pretrain` > Run workflow (setelah itu otomatis Senin & Kamis). Kernel menolak
   mulai bila ada sumber di `train.mix` yang belum punya shard.
4. Setelah `summary.json` di `aryasep-a/lauca-100m-v2-ckpt` menunjukkan step 10000:
   Actions > `release` > version `0.3.0`, stage `base`. Rilis publik ke `aryasep-a/lauca-100m`.

Setiap akhir sesi pretraining, `eval.json` berisi bpb per sumber, pass@1 HumanEval/MBPP, dan
akurasi MMLU bidang teknik (`knowledge`). Manual:

```bash
lauca eval-mc --ckpt artifacts/lauca-100m/best.pt --tokenizer artifacts/tokenizer \
              --tasks mmlu-eng --out artifacts/lauca-100m/eval.json
```

## 5. SFT (tahap instruct)

Untuk saat ini dijalankan manual di notebook Kaggle GPU:

```bash
lauca prep-sft data/raw/instruksi.jsonl --out-dir data/processed/sft
lauca train --config configs/lauca-100m-sft.yaml   # init_from = best.pt hasil pretraining
lauca eval --ckpt artifacts/lauca-100m-sft/best.pt --golden data/eval/golden.jsonl \
           --out artifacts/lauca-100m-sft/eval.json
lauca eval-code --ckpt artifacts/lauca-100m-sft/best.pt --tasks humaneval,mbpp \
           --out artifacts/lauca-100m-sft/eval.json
```

Format data SFT dijelaskan di [data/README.md](../data/README.md). Unggah `best.pt` + `eval.json`
ke `aryasep-a/lauca-100m-instruct-v2-ckpt`, lalu jalankan `release` dengan stage `instruct`.

## 6. Ablasi Lauca-20M

Setelah data siap, eksperimen kecil bisa dijalankan dengan mengisi variable `LAUCA_CONFIG` =
`configs/lauca-20m.yaml` dan `LAUCA_CKPT_REPO` = repo checkpoint terpisah (mis.
`aryasep-a/lauca-20m-ablasi-ckpt`), lalu menjalankan `pretrain`. Kembalikan variable setelah selesai.
