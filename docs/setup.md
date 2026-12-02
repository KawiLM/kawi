# Setup otomasi

Semua komputasi berat jalan di Kaggle (gratis). GitHub Actions hanya mengirim kernel,
dan Hugging Face menyimpan data, checkpoint, dan rilis. Ikuti langkah-langkah di bawah
berurutan; kalau ada yang macet, cek dulu bagian yang paling sering ketemu: token
Hugging Face dan Terms of Use yang belum diterima.

## 1. Akun & token

1. Hugging Face: buat token **write** di https://huggingface.co/settings/tokens.
   Lalu buka https://huggingface.co/datasets/bigcode/starcoderdata, login, dan **terima Terms of
   Use**. Lakukan ini sebelum sesi pertama, karena sampel tokenizer dan bagian `code-*`/`git-*`
   membaca StarCoderData (dataset gated).
2. Kaggle: verifikasi nomor HP (wajib untuk GPU & internet), lalu buat API token di
   https://www.kaggle.com/settings (file `kaggle.json`).

## 2. GitHub secrets (Settings > Secrets and variables > Actions)

| Nama | Isi |
|---|---|
| `HF_TOKEN` | token write Hugging Face (dipakai workflow `release`) |
| `KAGGLE_USERNAME` | dari `kaggle.json` |
| `KAGGLE_API_TOKEN` | dari `kaggle.json` |

Variables opsional (kalau nama repo HF mau diganti): `KAWI_DATA_REPO`, `KAWI_CKPT_REPO`,
`KAWI_SFT_CKPT_REPO`, `KAWI_CONFIG`.

## 3. Kaggle Secrets

Kernel butuh `HF_TOKEN` di dalam Kaggle. Setelah kernel `kawi-prepare` dan `kawi-pretrain`
pertama kali dibuat oleh workflow:

1. Buka kernel di Kaggle, Edit, menu Add-ons > Secrets.
2. Tambahkan `HF_TOKEN`, centang untuk kernel tersebut, Save Version.

Sesi pertama mungkin gagal karena secret belum terpasang; jalankan ulang workflow setelah langkah ini.

## 4. Urutan menjalankan

Data disimpan di dataset HF privat `KawiLM/kawi-corpus` (dibuat otomatis).

1. Actions > `prepare-data` > part `py-p00`. Sesi pertama juga melatih tokenizer dari sampel
   campuran (kode/Inggris/Indonesia). Tunggu selesai di Kaggle (cek log kernel).
2. Lanjutkan satu per satu: `code-p00` -> `git-p00` -> `tech-p00` -> `en-p00` -> `id-p00`, lalu
   sisanya (`tech-p01`, `py-p01`, `code-p01`, `en-p01`, `id-p01`, `id-p02`).
   **Jangan jalankan dua bagian bersamaan**: semua bagian memakai kernel Kaggle yang sama
   (`kawi-prepare`), jadi push kedua akan menimpa sesi pertama.
3. Actions > `pretrain` > Run workflow (setelah itu otomatis Senin & Kamis). Kernel menolak
   mulai bila ada sumber di `train.mix` yang belum punya shard.
4. Setelah `summary.json` di `KawiLM/kawi-100m-ckpt` menunjukkan step 10000:
   Actions > `release` > version `0.3.0`, stage `base`. Rilis publik ke `KawiLM/kawi-100m`.

Setiap akhir sesi pretraining, `eval.json` berisi bpb per sumber, pass@1 HumanEval/MBPP, dan
akurasi MMLU bidang teknik (`knowledge`). Kalau mau menghitung MMLU manual:

```bash
kawi eval-mc --ckpt artifacts/kawi-100m/best.pt --tokenizer artifacts/tokenizer \
              --tasks mmlu-eng --out artifacts/kawi-100m/eval.json
```

## 5. SFT (tahap instruct)

Untuk saat ini SFT dijalankan manual di notebook Kaggle GPU:

```bash
kawi prep-sft data/raw/instruksi.jsonl --out-dir data/processed/sft
kawi train --config configs/kawi-100m-sft.yaml   # init_from = ckpt.pt hasil pretraining (bukan best.pt;
           # ckpt.pt disimpan fp32 penuh, sedangkan best.pt setengah presisi fp16 untuk inferensi)
kawi eval --ckpt artifacts/kawi-100m-sft/best.pt --golden data/eval/golden.jsonl \
           --out artifacts/kawi-100m-sft/eval.json
kawi eval-code --ckpt artifacts/kawi-100m-sft/best.pt --tasks humaneval,mbpp \
           --out artifacts/kawi-100m-sft/eval.json
```

Perhatikan komentar di baris `kawi train` di atas: pakai `ckpt.pt`, bukan `best.pt`. Format
data SFT dijelaskan di [data/README.md](../data/README.md). Unggah `ckpt.pt` + `eval.json`
ke `KawiLM/kawi-100m-instruct-v2-ckpt`, lalu jalankan `release` dengan stage `instruct`.

## 6. Ablasi Kawi-20M

Setelah data siap, kamu bisa menjalankan eksperimen kecil: isi variable `KAWI_CONFIG` =
`configs/kawi-20m.yaml` dan `KAWI_CKPT_REPO` = repo checkpoint terpisah (mis.
`aryasep-a/kawi-20m-ablasi-ckpt`), lalu jalankan `pretrain`. Jangan lupa kembalikan
variable-nya setelah selesai.

## 7. Versi minimum efektif

Kode memakai `torch.amp.GradScaler(device_type)` dan `is_bf16_supported(including_emulation=)`
dengan fallback otomatis untuk torch 2.1-2.2; versi nyaman adalah torch >= 2.3. Batas bawah
`torch>=2.1` di pyproject tidak dites CI (torch di Kaggle tidak terkunci).
