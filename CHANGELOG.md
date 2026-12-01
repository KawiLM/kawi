# Changelog

## [Unreleased] - 0.1.0.dev0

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
