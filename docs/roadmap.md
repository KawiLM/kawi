# Roadmap Lauca

Lauca dibangun sebagai model murni. Ukuran keberhasilan tiap tahap adalah angka evaluasi
yang bisa diulang, bukan fitur aplikasi.

## Tahap 0: Data & tokenizer (minggu 1)

- [ ] Isi secrets (lihat [setup.md](setup.md)).
- [ ] Jalankan `prepare-data` p00: tokenizer 32k + shard Wikipedia/FineWeb-2 test.
- [ ] Jalankan p01 dan p02 (FineWeb-2 train), cek `meta_p0*.json`: total token train >= 5 miliar.
- [ ] Baca 50 dokumen acak dari shard (`tok.decode`) untuk memastikan pembersihan wajar.

## Tahap 1: Lauca-100M base (minggu 2-6)

- [ ] Sesi pretraining pertama: catat `tok_s`, VRAM, dan loss. Hitung ulang estimasi minggu.
- [ ] Pantau `val_loss` tiap 250 step di `log.jsonl` (HF `lauca-100m-ckpt`).
- [ ] Rilis `v0.1.0` base saat pretraining selesai (workflow `release`, stage `base`).

Indikator sehat: loss turun mulus tanpa lonjakan; `gnorm` stabil di bawah ~1 setelah warmup;
contoh teks dari `lauca generate` makin koheren antar-checkpoint.

## Tahap 2: Lauca-100M Instruct (minggu 7-9)

- [ ] Kumpulkan data instruksi berbahasa Indonesia berlisensi jelas (mis. subset Indonesia dari
      dataset instruksi multibahasa terbuka) + 200-500 contoh buatan sendiri.
- [ ] `lauca prep-sft` (dedup + buang yang mirip golden set) lalu SFT dengan
      `configs/lauca-100m-sft.yaml`.
- [ ] Perluas golden set dari 20 ke 100 prompt; rilis `v0.1.0` instruct.

Ekspektasi realistis: model 100M bisa mengikuti format sederhana dan menjawab pendek, tetapi
akan sering salah fakta. Itu wajar untuk ukurannya.

## Tahap 3: Eksperimen & skala (setelah tahap 2)

- Ablasi kecil (model 20-30M, 1 sesi): vocab 16k vs 32k, konteks 512 vs 1024, rasio
  Wikipedia/web. Bandingkan dengan bpb.
- Lauca-300M (dim 1024, 24 layer) hanya jika 100M sudah selesai dan kurva loss menunjukkan
  model masih kekurangan kapasitas. Butuh ~3x komputasi.
- Perpanjang konteks ke 2048 dengan melanjutkan pretraining singkat dan `rope_theta` lebih besar.
