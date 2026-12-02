# Arsitektur & anggaran komputasi

## Kenapa gaya Llama

Aku menulis Kawi dari nol di PyTorch (`src/kawi/model/model.py`, ~200 baris), tetapi nama
modul dan konvensinya sengaja kutiru dari `LlamaForCausalLM`. Alasannya sederhana:

- **RMSNorm** pre-norm, **SwiGLU** MLP, **RoPE** (konvensi `rotate_half`), tanpa bias.
- **GQA** (12 head query, 4 head KV): KV cache 3x lebih kecil, inferensi lebih ringan.
- **Embedding di-tie** dengan `lm_head`: hemat 24,6 juta parameter pada vocab 32k.
- Inisialisasi normal 0,02; proyeksi residual (`o_proj`, `down_proj`) diskalakan `1/sqrt(2L)`.

Dengan mengikuti konvensi yang sama, bobot Kawi bisa langsung dipakai ekosistem yang
sudah ada (transformers, llama.cpp, Ollama, vLLM) tanpa kode khusus.
`tests/test_pipeline.py` memastikan logit hasil ekspor sama dengan model asli
(toleransi 1e-4) dan template chat-nya identik.

## Tokenizer

BPE byte-level (pre-tokenizer GPT-2) 32.000 token, dilatih dari 500 ribu dokumen campuran
(~45% kode dari bagian `py`/`code`/`git`, ~10% tanya-jawab teknik, ~17% Inggris, ~28% Indonesia). Normalisasi mode kode tidak
menyentuh indentasi, jadi BPE belajar token untuk blok spasi/tab. Token spesial punya ID tetap
dan sudah ada sejak pretraining supaya tahap berikutnya tidak perlu mengubah vocab:

| ID | Token | Fungsi |
|---|---|---|
| 0 | `<\|pad\|>` | padding |
| 1 | `<\|bos\|>` | awal dokumen |
| 2 | `<\|eos\|>` | akhir dokumen (pretraining) |
| 3-5 | `<\|system\|>` `<\|user\|>` `<\|assistant\|>` | peran chat |
| 6 | `<\|end\|>` | akhir giliran chat (stop token instruct) |
| 7-9 | `<\|fim_prefix\|>` `<\|fim_middle\|>` `<\|fim_suffix\|>` | fill-in-the-middle |
| 10 | `<\|repo_name\|>` | metadata nama repo |
| 11 | `<\|file_sep\|>` | pemisah path/file (konteks antarfile) |
| 12-13 | `<\|think\|>` `<\|/think\|>` | blok penalaran (field `reasoning` di SFT) |
| 14-15 | `<\|tool_call\|>` `<\|tool_result\|>` | interaksi alat (fase agen) |
| 16-23 | `<\|reserved_0\|>` ... `<\|reserved_7\|>` | cadangan |

String token spesial yang muncul di dalam data mentah dihapus (`strip_special`), jadi data
tidak bisa menyuntikkan token kontrol.

### Format FIM

Dokumen kode diubah ke FIM dengan peluang `fim_rate` (default 0,5), dipotong di dua titik acak
tingkat karakter:

- PSM: `<|fim_prefix|>awal<|fim_suffix|>akhir<|fim_middle|>tengah<|eos|>`
- SPM: `<|fim_prefix|><|fim_suffix|>akhir<|fim_middle|>awal tengah<|eos|>`

Saat inferensi: `kawi generate --prompt "awal" --suffix "akhir"`.

## Campuran data

`TokenLoader` mengambil sampel shard per sumber sesuai bobot `train.mix` di config
(`py` 0,18, `code` 0,20, `git` 0,07, `tech` 0,15, `en` 0,25, `id` 0,15). Nama sumber diambil dari prefiks
nama bagian (`py-p00` -> `py`). Rincian sumber di [data/README.md](../data/README.md).

## Anggaran komputasi Kawi-100M

| Item | Nilai |
|---|---|
| Parameter | 100.092.672 |
| Konteks | 2048 token |
| Token target | 10.000 step x 524.288 token = 5,24 miliar (~52 token/parameter) |
| FLOP training (~6·N·D) | ~3,1 x 10^18 (belum termasuk attention, yang naik di konteks 2048) |
| Batch | 4 seq x 2048 x 32 akumulasi x 2 GPU |
| Sesi | 650 menit, 2x seminggu |

Throughput nyata di 2x T4 belum diukur. Sesi pertama mencatat `tok_s` di `log.jsonl`;
dari situ hitung ulang: `minggu = 5,24e9 / (tok_s x 39.000 detik x 2 sesi)`. Kalau ternyata
terlalu lambat, turunkan `max_steps` (mis. 6.000 = 3,1 miliar token, masih di atas rasio
Chinchilla ~20 token/parameter) daripada mengecilkan model.

Satu kemungkinan lagi: kalau kuota Kaggle ternyata menghitung T4x2 sebagai dua kali jam
GPU, ubah jadwal `pretrain.yml` ke sekali seminggu.

## Kawi-20M (ablasi)

`configs/kawi-20m.yaml`: dim 384, 6 layer, 6 head (2 KV), konteks 1024, 21,73 juta parameter,
3.000 step x 262.144 token (~0,8 miliar). Model kecil ini kutiupakai untuk menguji satu
perubahan resep per sesi — kalau hasilnya buruk, kerugiannya murah.

## Evaluasi

Rinciannya di [evaluation.md](evaluation.md): bpb per sumber, HumanEval/MBPP pass@k
berbasis eksekusi, golden set SE, dan gerbang rilis (`kawi gate`) yang juga menolak
rilis bila pass@1 turun.
