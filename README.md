<div align="center">

# Kawi

**General-Purpose Engineering Intelligence Model — dibangun dari nol.**

*"Kecerdasan engineering, dibangun dari dasar."*

[![CI](https://github.com/KawiLM/kawi/actions/workflows/ci.yml/badge.svg)](https://github.com/KawiLM/kawi/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Weights: Apache-2.0](https://img.shields.io/badge/Weights-Apache--2.0-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-KawiLM-yellow)](https://huggingface.co/KawiLM)

</div>

---

**Kawi** adalah model bahasa AI yang **dibangun dari nol** untuk software engineering, programming,
dan computer engineering. Bukan aplikasi, bukan wrapper API, dan bukan fine-tune model orang lain:

- 🧠 **Neural network & backpropagation** — ditulis dari nol di NumPy, gradiennya diuji identik dengan PyTorch
- 🏗️ **Arsitektur** — decoder-only gaya Llama di PyTorch murni
- 🔤 **Tokenizer** — BPE byte-level dilatih sendiri dari kode + Inggris + Indonesia
- 📚 **Dataset** — katalog sumber, pembersihan, FIM, dan dekontaminasi benchmark
- 🚀 **Pretraining & SFT** — loop training lengkap dengan DDP, resume, dan gerbang evaluasi
- ✅ **Evaluasi** — bits-per-byte per sumber, HumanEval/MBPP pass@k (eksekusi nyata), MMLU bidang teknik

Hasilnya dirilis sebagai bobot terbuka di Hugging Face (format `transformers` + GGUF).

> 📌 **Catatan:** repo ini adalah kelanjutan proyek Lauca (repositori `aryasep-a/Lauca`), dengan
> nama baru **Kawi**. Paket kode di dalamnya masih bernama `lauca` dan akan dimigrasikan bertahap
> ke `kawi`. Riwayat commit lama dipertahankan sebagai bagian dari cerita proyek.

## 📰 Berita

- **[2026-12] v0.3.1** — Perbaikan hasil audit: sandbox `eval-code` thread-safe, checkpoint
  `best.pt` fp16 (hemat ~5× disk di Kaggle), eval final saat stop karena batas waktu, test
  dekontaminasi benchmark, dan batas versi dependensi.
- **[2026-11] v0.3.0** — Arah baru: General-Purpose Engineering Intelligence Model (10 kemampuan,
  12 bidang). Pipeline siap, pretraining belum dimulai.
- **[2026-11] v0.2.x** — Arsitektur gaya Llama, pipeline data, loop training, evaluasi, dan CI
  smoke end-to-end selesai.

## 🗺️ Peta Jalan

| Fase | Isi | Status |
|---|---|---|
| F0 | Fondasi: autograd, arsitektur, tokenizer, eval, CI | ✅ Selesai |
| F1 | Korpus & tokenizer final (StarCoderData, Stack Exchange, FineWeb) | ⏳ Berjalan |
| F2 | Ablasi 20M (FIM, porsi bahasa, annealing) | ⬜ |
| F3 | Pretraining **Kawi-100M** base | ⬜ |
| F4 | SFT → **Kawi-100M-Instruct** | ⬜ |
| F5 | Belajar dari eksekusi (expert iteration) | ⬜ |
| F6 | Skala: **Kawi-300M** | ⬜ |
| F7+ | Agent (terminal, file, test) | ⬜ |

Detail: [docs/roadmap.md](docs/roadmap.md) · [docs/PLAN.md](docs/PLAN.md) · [docs/agent.md](docs/agent.md)

## 🤖 Rencana Model

| | Kawi-100M (rilis pertama) |
|---|---|
| Arsitektur | Decoder-only gaya Llama: RMSNorm, RoPE, SwiGLU, GQA, embedding di-tie |
| Parameter | 100,1 M (12 layer, dim 768, 12 head / 4 KV head, FFN 2048) |
| Konteks | 2048 token |
| Tokenizer | BPE byte-level 32.000 token; 24 token spesial (chat, FIM, repo, penalaran, alat) |
| Data | ~5,2 miliar token: 45% kode, 15% tanya-jawab teknik, 25% Inggris edukatif, 15% Indonesia |
| Kemampuan | Kode kiri-ke-kanan, fill-in-the-middle, instruksi SE dwibahasa (SFT) |
| Evaluasi | bpb per sumber, HumanEval & MBPP pass@k, MMLU teknik, golden set 48 prompt |
| Hardware | Kaggle 2× T4 gratis, sesi 11 jam yang saling menyambung |

**Ekspektasi yang jujur:** target Kawi-100M adalah HumanEval pass@1 beberapa persen
(pembanding: CodeParrot 110M = 3,8%). Lonjakan kemampuan datang dari tangga skala
300M → 1B, bukan dari trik. Lihat [docs/evaluation.md](docs/evaluation.md).

## 🧭 Prinsip

1. **Tanpa fondasi pinjaman** — tanpa bobot pretrained, tanpa API AI pihak ketiga,
   **tanpa distilasi** (tidak belajar dari jawaban model lain).
2. **Data yang boleh dipakai** — buatan manusia berlisensi jelas, hasil eksekusi program,
   atau buatan Kawi sendiri yang lolos unit test.
3. **Ukur, jangan tebak** — setiap kemampuan baru harus lolos gerbang evaluasi yang terukur.
4. **Benchmark tidak boleh bocor** — data latih didekontaminasi terhadap soal evaluasi
   (13-gram, diuji otomatis di CI).

## 📁 Struktur Repo

```
src/lauca/          # kode inti (akan dimigrasi ke src/kawi/)
  scratch/          #   autograd + transformer mini dari nol (NumPy), gradien diuji = PyTorch
  model/            #   arsitektur produksi (config, model) + generate dengan KV cache
  tokenizer.py      #   BPE + 24 token spesial + template chat (blok <|think|>)
  data/             #   pembersihan teks/kode, FIM, dekontaminasi, shard uint16 + loader campuran
  train.py          #   loop pretraining/SFT: fp16, DDP torchrun, resume, batas waktu
  eval/             #   bpb per sumber, HumanEval/MBPP pass@k, MMLU, golden set, gerbang rilis
  export.py         #   ekspor ke format Hugging Face Llama
  cli.py            #   perintah `lauca ...`
configs/            # lauca-tiny (uji CPU), lauca-20m (ablasi), lauca-100m, lauca-100m-sft
kaggle/             # kernel prepare (CPU) dan pretrain (GPU 2× T4)
scripts/            # konversi GGUF, model card
data/               # data card, golden set engineering, soal smoke, rubrik
docs/               # PLAN, roadmap, agent, foundations, architecture, evaluation, setup
docs/brand/         # identitas visual: logo, warna, tipografi
.github/workflows/  # ci, prepare-data, pretrain (otomatis 2×/minggu), release
```

## 🚀 Mulai Cepat

### Coba pipeline di laptop (CPU, ~2 menit)

Model tiny ini hanya membuktikan pipeline berjalan; outputnya belum bermakna.

```bash
# 1. Install
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,hub]"

# 2. Buat korpus mini untuk demo
python -c "import sys,json; sys.path.insert(0,'tests'); from conftest import make_corpus, make_code; \
open('corpus.jsonl','w').write(''.join(json.dumps({'text':d})+'\n' for d in make_corpus(1500,1))); \
open('code.jsonl','w').write(''.join(json.dumps({'text':d})+'\n' for d in make_code(600,1)))"

# 3. Tokenizer → data → training → evaluasi
lauca tokenizer corpus.jsonl code.jsonl --vocab-size 512 --out artifacts/tiny/tokenizer
lauca prepare corpus.jsonl --tokenizer artifacts/tiny/tokenizer --out artifacts/tiny/data \
              --min-chars 50 --part id-p00
lauca prepare code.jsonl --tokenizer artifacts/tiny/tokenizer --out artifacts/tiny/data \
              --min-chars 20 --part py-p00 --kind code --fim-rate 0.5
lauca train --config configs/lauca-tiny.yaml
lauca eval --ckpt artifacts/tiny/run/best.pt --tokenizer artifacts/tiny/tokenizer \
           --data-dir artifacts/tiny/data --out eval.json

# 4. Generate (termasuk fill-in-the-middle)
lauca generate --ckpt artifacts/tiny/run/best.pt --tokenizer artifacts/tiny/tokenizer \
               --prompt "def add(a, b):" --suffix "    return c"
```

### Jalankan test

```bash
pip install -e ".[dev]"
pytest -v          # 37 test, termasuk gradien autograd vs PyTorch & sandbox eval
ruff check src tests scripts kaggle
```

## 🏋️ Alur Training Sungguhan

1. **`prepare-data`** (manual, Kaggle CPU, satu bagian per sesi): `py-p00` sekaligus melatih
   tokenizer, lalu `code-p00`, `git-p00`, `en-p00`, `id-p00`, dan seterusnya. Shard diunggah ke
   HF Datasets `KawiLM/kawi-corpus`.
2. **`pretrain`** (otomatis Senin & Kamis 22:00 WIB, Kaggle 2× T4): melanjutkan checkpoint
   terakhir di `KawiLM/kawi-100m-ckpt`, berhenti rapi di menit ke-650, eval bpb + HumanEval/MBPP.
3. **`release`** (manual): gerbang eval (bpb tidak naik, pass@1 tidak turun), ekspor HF,
   GGUF f16 + q8_0, model card, unggah ke `KawiLM/kawi-100m`.
4. **Tahap instruct**: `lauca prep-sft` → `lauca train --config configs/lauca-100m-sft.yaml`
   → `lauca eval` + `lauca eval-code`.

Panduan lengkap: [docs/setup.md](docs/setup.md) · [docs/architecture.md](docs/architecture.md) ·
[docs/foundations.md](docs/foundations.md)

## 📜 Riwayat Proyek

- **`aryasep-a/Lauca`** — repositori asal (commit `68ae31b`): arah Engineering Intelligence.
- Tag `lauca-finetune-v0` — versi fine-tune Qwen3 + gateway VPS (dif legacy).
- Tag `legacy-laucaa-v0.2.2` & branch `legacy/laucaa` — toolkit NumPy lama.

## ⚖️ Lisensi

- **Kode:** [MIT](LICENSE)
- **Bobot model (setelah dirilis):** Apache-2.0
- **Data:** lisensi per sumber dicatat di data card ([data/README.md](data/README.md))

## 🙏 Terima Kasih

Prinsip arsitektur dan desain training terinspirasi karya terbuka komunitas:
[Llama](https://github.com/meta-llama/llama-models) (Meta), [nanoGPT](https://github.com/karpathy/nanoGPT)
(Andrej Karpathy), [OpenELM](https://github.com/apple/ml-openelm) (Apple), dan
[StarCoderData](https://huggingface.co/bigcode-data) (BigCode). Semua kode di repo ini ditulis sendiri.
