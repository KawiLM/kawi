# Roadmap Lauca (revisi dari Paket Perencanaan v0.1)

Perubahan utama dibanding dokumen Word:

1. **VPS + feedback sejak 1.0.** Data terbaik datang dari pemakaian nyata. Target buatan tangan diturunkan
   dari 200–500 menjadi 150–200 contoh; sisanya dari feedback yang sudah dikoreksi.
2. **Training terjadwal otomatis**, promosi tetap manual (lihat `automation.md`).
3. **Fase 6 Opsi A tanpa tahap alignment.** Fine-tune VLM jadi cukup visual instruction tuning; alignment
   gambar–teks hanya untuk Opsi B (rakit sendiri).
4. **Adapter 1.5 tidak bisa dipindah ke base VL.** Lauca 2.0 VL dilatih ulang dengan campuran data teks
   Lauca + data visual.
5. **Evaluasi**: metrik otomatis + penilaian buta A/B + cek kontaminasi wajib.

| Fase | Waktu | Hasil | Kriteria selesai |
|---|---|---|---|
| 0 Fondasi | Des 2026 mg 1–2 | Akun HF/Kaggle, secrets GitHub, VPS jalan dengan model dasar | `https://lauca.aryaseptian.my.id/health` → `llama: true`; 1 run kernel manual dengan Qwen3-0.6B sukses |
| 1 Data & eval | Des mg 3 – Jan mg 2 | Golden set 100, seed 150–200, baseline | `eval/results/baseline.json` ada; `lauca prep` tanpa kontaminasi |
| 2 Lauca 1.0 alpha | Jan – Feb 2027 | ≥3 run terkontrol (ubah 1 hal per run) | Kandidat lolos gerbang; skor manual ≥ baseline + 0,5 |
| 3 Rilis 1.0 | Feb – Mar 2027 | GGUF Q4_K_M di HF, model card, VPS publik, uji Android | Tag `v1.0.0`; log tok/s laptop, VPS, Android |
| 4 Lauca 1.5 | Mar – Mei 2027 | DPO dari pasangan feedback (koreksi vs jawaban asli), golden set 200 | Skor ≥ 1.0 + 0,3; tag `v1.5.0` |
| 5 Persiapan VL | Mei – Jun 2027 | Pilih Qwen3-VL kecil, golden set visual 50 | Baseline visual + 1 run LoRA kecil berhasil |
| 6 Lauca 2.0 VL | Jun – Sep 2027 | Visual instruction tuning LoRA + data teks Lauca | Visual > baseline; teks turun ≤ 0,2 |
| 7 Ekosistem | Sep 2027+ | Aplikasi Android (Kotlin + llama.cpp), API publik | — |

KPI per versi tetap seperti dokumen Word (≥98% jawaban berbahasa Indonesia, ≥90% kepatuhan format,
GGUF Q4 < 2 GB, ≥5 tok/s di laptop). Angka ini sudah menjadi `gate.min_abs` di `configs/lauca-1.0.yaml`.
