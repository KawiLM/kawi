# Lauca

Lauca adalah **model bahasa Indonesia yang dilatih dari nol**. Bukan aplikasi, bukan
fine-tune model orang lain: arsitektur, tokenizer, data pretraining, dan bobotnya dibangun
di repo ini, lalu dirilis sebagai bobot terbuka di Hugging Face (format `transformers` + GGUF).

| | Lauca-100M |
|---|---|
| Arsitektur | decoder-only gaya Llama: RMSNorm, RoPE, SwiGLU, GQA, embedding di-tie |
| Ukuran | 100,1 juta parameter (12 layer, dim 768, 12 head / 4 KV head, FFN 2048) |
| Konteks | 1024 token |
| Tokenizer | BPE byte-level 32.000 token, dilatih sendiri di korpus Indonesia |
| Data | FineWeb-2 `ind_Latn` + Wikipedia Indonesia, ~5 miliar token |
| Hardware | Kaggle 2x T4 gratis, sesi 11 jam yang saling menyambung |

Arsitektur sengaja dibuat kompatibel dengan `LlamaForCausalLM`, jadi hasil ekspor langsung
bisa dimuat `transformers`, dikonversi ke GGUF, dan dijalankan di llama.cpp / Ollama.
Kecocokan ini diuji otomatis: logit hasil ekspor harus identik dengan model aslinya.

## Struktur

```
src/lauca/
  model/          arsitektur (config.py, model.py) + generate dengan KV cache
  tokenizer.py    tokenizer BPE + template chat (<|system|> <|user|> <|assistant|> <|end|>)
  data/           pembersihan, filter bahasa, dedup, shard biner uint16 + loader memmap
  train.py        loop pretraining/SFT: fp16 + GradScaler, DDP torchrun, resume, batas waktu
  eval/           bits-per-byte, golden set (setelah SFT), gerbang rilis
  export.py       ekspor ke format Hugging Face Llama
  cli.py          perintah `lauca ...`
configs/          lauca-tiny (uji CPU), lauca-100m (pretrain), lauca-100m-sft
kaggle/           kernel prepare (CPU) dan pretrain (GPU)
scripts/          konversi GGUF, model card
.github/workflows ci, prepare-data, pretrain (otomatis 2x/minggu), release
docs/             roadmap, arsitektur & anggaran komputasi, setup
```

## Coba di laptop (CPU, ~1 menit)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,hub]"
python -c "import sys,json; sys.path.insert(0,'tests'); from conftest import make_corpus; \
open('corpus.jsonl','w').write(''.join(json.dumps({'text':d})+'\n' for d in make_corpus(1500,1)))"
lauca tokenizer corpus.jsonl --vocab-size 512 --out artifacts/tiny/tokenizer
lauca prepare   corpus.jsonl --tokenizer artifacts/tiny/tokenizer --out artifacts/tiny/data --min-chars 50
lauca train     --config configs/lauca-tiny.yaml
lauca generate  --ckpt artifacts/tiny/run/best.pt --tokenizer artifacts/tiny/tokenizer --prompt "Guru kami"
```

## Alur training sungguhan

1. `prepare-data` (manual, Kaggle CPU): p00 melatih tokenizer + Wikipedia, p01/p02 FineWeb-2.
   Shard diunggah ke HF Datasets privat `aryasep-a/lauca-pretrain`.
2. `pretrain` (otomatis Senin & Kamis 22:00 WIB, Kaggle 2x T4): melanjutkan dari checkpoint
   terakhir di `aryasep-a/lauca-100m-ckpt`, berhenti rapi di menit ke-650, unggah checkpoint
   tiap jam. Berhenti sendiri saat `max_steps` tercapai.
3. `release` (manual): gerbang eval (bpb harus lebih baik dari rilis sebelumnya), ekspor HF,
   GGUF f16 + q8_0, model card, unggah ke `aryasep-a/lauca-100m`.
4. Tahap instruct: `lauca prep-sft` lalu `lauca train --config configs/lauca-100m-sft.yaml`.

Detail: [docs/setup.md](docs/setup.md), [docs/roadmap.md](docs/roadmap.md),
[docs/architecture.md](docs/architecture.md).

## Riwayat

- Tag `lauca-finetune-v0`: versi sebelumnya (fine-tune Qwen3 + gateway VPS).
- Tag `legacy-laucaa-v0.2.2` dan branch `legacy/laucaa`: toolkit NumPy lama.

Lisensi kode: MIT.
