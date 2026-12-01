# Changelog

## [Unreleased] - 0.2.0.dev0

### Diubah
- Lauca sekarang **model murni yang dilatih dari nol**, bukan produk/asisten hasil fine-tune.
  Versi sebelumnya (fine-tune Qwen3 + gateway VPS + siklus feedback) disimpan di tag
  `lauca-finetune-v0`.

### Ditambahkan
- Arsitektur Lauca (PyTorch): decoder-only gaya Llama dengan RMSNorm, RoPE, SwiGLU, GQA,
  embedding di-tie, generate dengan KV cache. Config `lauca-100m` = 100.092.672 parameter.
- Tokenizer BPE byte-level sendiri dengan token chat tetap sejak pretraining.
- Pipeline data: pembersihan, PII, langid, dedup exact, shard uint16 + loader memmap, pemrosesan bertahap per bagian.
- Loop training: fp16 + GradScaler, DDP torchrun, akumulasi gradien, cosine LR, resume penuh,
  batas waktu sesi, mode SFT dengan loss hanya pada jawaban asisten.
- Evaluasi bits-per-byte, golden set lokal, gerbang rilis berbasis bpb.
- Ekspor ke `LlamaForCausalLM` (diuji identik dengan transformers) dan konversi GGUF.
- Kernel Kaggle `prepare` (CPU) dan `pretrain` (2x T4) + workflow `prepare-data`, `pretrain`, `release`.

### Dihapus
- Gateway FastAPI, docker-compose VPS, penyimpanan feedback, workflow `train`/`promote`, config Qwen3.

## 0.1.0.dev0 (tag `lauca-finetune-v0`)

### Diubah
- Repo direkonstruksi mengikuti "Paket Perencanaan Lauca". Toolkit NumPy lama dipindah ke tag
  `legacy-laucaa-v0.2.2` (commit hijau terakhir) dan branch `legacy/laucaa`.

### Ditambahkan
- Paket `lauca`: pembersihan data, deteksi bahasa ringan, dedup, cek kontaminasi golden set.
- Evaluasi otomatis (bahasa, format, keselamatan), runner OpenAI-compatible, gerbang promosi.
- Penyimpanan feedback SQLite + ekspor SFT/DPO.
- Gateway FastAPI + UI chat dengan tombol feedback, docker-compose VPS dengan Cloudflare Tunnel.
- Kernel Kaggle (SFT QLoRA via Unsloth → eval → GGUF → HF) dan workflow `train` / `promote`.
- Golden set awal (20 prompt), rubrik, 8 contoh seed.
