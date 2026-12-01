# Arsitektur & anggaran komputasi

## Kenapa gaya Llama

Lauca ditulis dari nol di PyTorch (`src/lauca/model/model.py`, ~200 baris), tetapi nama
modul dan konvensinya mengikuti `LlamaForCausalLM`:

- **RMSNorm** pre-norm, **SwiGLU** MLP, **RoPE** (konvensi `rotate_half`), tanpa bias.
- **GQA** (12 head query, 4 head KV): KV cache 3x lebih kecil, inferensi lebih ringan.
- **Embedding di-tie** dengan `lm_head`: hemat 24,6 juta parameter pada vocab 32k.
- Inisialisasi normal 0,02; proyeksi residual (`o_proj`, `down_proj`) diskalakan `1/sqrt(2L)`.

Akibatnya bobot Lauca bisa langsung dipakai ekosistem yang sudah ada (transformers,
llama.cpp, Ollama, vLLM) tanpa kode khusus. `tests/test_pipeline.py` memastikan logit hasil
ekspor sama dengan model asli (toleransi 1e-4) dan template chat-nya identik.

## Tokenizer

BPE byte-level (pre-tokenizer GPT-2) 32.000 token, dilatih dari 400 ribu dokumen
Wikipedia dan FineWeb-2 yang diselang-seling (bagian p00). Token spesial punya ID tetap:

| ID | Token | Fungsi |
|---|---|---|
| 0 | `<\|pad\|>` | padding |
| 1 | `<\|bos\|>` | awal dokumen |
| 2 | `<\|eos\|>` | akhir dokumen (pretraining) |
| 3-5 | `<\|system\|>` `<\|user\|>` `<\|assistant\|>` | peran chat |
| 6 | `<\|end\|>` | akhir giliran chat (stop token instruct) |

Token chat sudah ada sejak pretraining supaya tahap SFT tidak perlu mengubah vocab.

## Anggaran komputasi Lauca-100M

| Item | Nilai |
|---|---|
| Parameter | 100.092.672 |
| Token target | 10.000 step x 524.288 token = 5,24 miliar (~52 token/parameter) |
| FLOP training (~6·N·D) | ~3,1 x 10^18 |
| Batch | 8 seq x 1024 x 32 akumulasi x 2 GPU |
| Sesi | 650 menit, 2x seminggu |

Throughput nyata di 2x T4 belum diukur. Sesi pertama mencatat `tok_s` di `log.jsonl`;
dari situ hitung ulang: `minggu = 5,24e9 / (tok_s x 39.000 detik x 2 sesi)`. Kalau terlalu
lambat, turunkan `max_steps` (mis. 6.000 = 3,1 miliar token, masih di atas rasio Chinchilla
~20 token/parameter) daripada mengecilkan model.

Kalau ternyata kuota Kaggle menghitung T4x2 sebagai dua kali jam GPU, ubah jadwal
`pretrain.yml` ke sekali seminggu.

## Evaluasi

- **bits-per-byte (bpb)** pada split val (1 dari 200 dokumen, deterministik). Tidak
  tergantung ukuran vocab, jadi bisa membandingkan eksperimen tokenizer.
- **Golden set** (`data/eval/golden.jsonl`) hanya berarti setelah SFT: bahasa Indonesia,
  kepatuhan format, penolakan aman.
- **Gerbang rilis** (`lauca gate`): bpb harus turun dibanding rilis sebelumnya; untuk instruct,
  metrik golden tidak boleh turun melewati toleransi di config.
