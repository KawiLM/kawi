# Lauca

**AI ringan untuk bahasa kita.** Asisten bahasa Indonesia yang ramah, ringkas, dan bisa jalan offline
di laptop maupun HP.

Lauca adalah hasil fine-tune (SFT + QLoRA) dari model open-source kecil, **bukan dilatih dari nol**.
Base awal: Qwen3 1.7B (Apache-2.0). Kode toolkit NumPy lama ("Laucaa") disimpan di tag
`legacy-laucaa-v0.2.2` dan branch `legacy/laucaa`.

## Cara kerja (siklus belajar otomatis)

```
 Pengguna ──► lauca.aryaseptian.my.id (VPS: llama.cpp + gateway)
                    │  like / dislike / koreksi (hanya yang setuju)
                    ▼
            HF Dataset privat (mingguan)
                    │
   GitHub Actions "train" (Minggu 03:00 WIB, dilewati kalau data baru < 20)
     prep + dedup + cek kontaminasi ─► Kaggle T4: SFT QLoRA ─► eval golden set ─► GGUF
                    │
            gerbang eval otomatis ── gagal ──► berhenti, model lama tetap jalan
                    │ lolos
            Issue "kandidat siap" ─► kamu tinjau ─► workflow "promote"
                    │
            VPS menarik GGUF baru tiap jam (update_model.sh), rollback 1 perintah
```

Model tidak pernah berubah tanpa persetujuanmu. Detail: [docs/automation.md](docs/automation.md).

## Struktur

```
configs/            konfigurasi run (YAML): base model, LoRA, training, repo HF, aturan gerbang
data/eval/          golden set + rubrik (di-commit, TIDAK untuk training)
data/seed/          contoh buatan tangan
data/raw, processed gitignored; versi final di HF Datasets
src/lauca/          paket Python: data (clean, dedup, langid), eval (metrik, runner, gate), feedback
scripts/            build_dataset.py (dipakai CI), blind_ab.py (penilaian buta)
kaggle/             kernel training yang dipush otomatis ke Kaggle
serve/              docker-compose VPS: llama.cpp server + gateway + Cloudflare Tunnel
eval/results/       hasil evaluasi per versi
docs/               roadmap, automation, setup VPS, catatan eksperimen, template model card
tests/              unit test (CPU, tanpa GPU)
```

## Mulai cepat (laptop)

```bash
pip install -e ".[dev]"
pytest

# Siapkan data
lauca prep data/seed/seed.jsonl

# Baseline: jalankan llama.cpp server dengan model dasar, lalu evaluasi
llama-server -hf unsloth/Qwen3-1.7B-GGUF:Q4_K_M --jinja --reasoning-budget 0 -c 2048 --port 8080
lauca eval --base-url http://127.0.0.1:8080 --out eval/results/baseline.json

# Bandingkan dua hasil
lauca gate --candidate eval/results/run1.json --current eval/results/baseline.json
```

## Deploy ke VPS

Lihat [docs/vps-setup.md](docs/vps-setup.md) (VPS NAT 2 vCPU / 2 GB, domain `aryaseptian.my.id`).

## Roadmap

Lihat [docs/roadmap.md](docs/roadmap.md). Ringkas: Lauca 1.0 (teks) → 1.5 (DPO dari feedback) → 2.0 VL.

## Lisensi

Kode: MIT. Bobot model mengikuti lisensi base model (Apache-2.0 untuk Qwen3) dan lisensi dataset.
