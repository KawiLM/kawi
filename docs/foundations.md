# Fondasi: neural network & backpropagation dari nol

`src/lauca/scratch/` adalah implementasi Lauca paling dasar: tanpa PyTorch, hanya NumPy.
Tujuannya memahami dan **membuktikan** setiap langkah matematika yang nanti dijalankan PyTorch
di GPU, bukan untuk melatih model produksi.

## Isi

| File | Isi |
|---|---|
| `autograd.py` | `Tensor` dengan graf komputasi dan `backward()` (urutan topologis + aturan rantai). Operasi: `+`, `*`, `@`, pangkat, `exp`, `log`, `sum`, `mean`, `reshape`, `transpose`, `take_rows` (embedding), `masked_fill`, `softmax`, `silu`; `cross_entropy` dan `rms_norm` |
| `model.py` | `TinyLM`: 1 blok transformer (RMSNorm pre-norm, attention kausal, SwiGLU, embedding di-tie) dan `adam_step` (Adam manual) |

Broadcasting ditangani `_unbroadcast`: gradien dijumlahkan kembali ke bentuk asli operand.

## Bukti kebenaran (`tests/test_scratch.py`)

1. **Finite differences**: gradien setiap operasi dibandingkan dengan turunan numerik
   \( (f(x+\epsilon) - f(x-\epsilon)) / 2\epsilon \) (toleransi 1e-6).
2. **Identik dengan PyTorch**: blok transformer yang sama ditulis di PyTorch (float64) dengan
   bobot yang sama; loss berbeda < 1e-9 dan gradien setiap parameter sama (toleransi 1e-9).
3. **Belajar**: `TinyLM` + Adam manual menurunkan loss pola sederhana di bawah 0,1.

## Pemetaan ke model produksi

| Konsep | `lauca.scratch` | `lauca.model` (PyTorch) |
|---|---|---|
| Embedding | `emb.take_rows(idx)` | `nn.Embedding` |
| Posisi | embedding posisi belajar | RoPE (tanpa parameter) |
| Normalisasi | `rms_norm` | `RMSNorm` |
| Attention | 1 head penuh, mask `triu` | multi-head GQA, `scaled_dot_product_attention` kausal, KV cache |
| MLP | SwiGLU `(silu(h W1) * h W3) W2` | sama (`gate_proj`, `up_proj`, `down_proj`) |
| Output | `x @ emb.T` (di-tie) | `lm_head` di-tie ke embedding |
| Loss | `cross_entropy` manual | `F.cross_entropy` |
| Backprop | `Tensor.backward()` | `loss.backward()` (autograd PyTorch) |
| Optimizer | `adam_step` | `torch.optim.AdamW` + cosine LR, grad clip, fp16 GradScaler |

Selisih produksi dari versi scratch hanya soal **efisiensi** (kernel GPU, presisi campuran,
paralel 2 GPU) dan **skala**, bukan soal algoritma. Itu sebabnya Lauca memakai PyTorch untuk
produksi tanpa melanggar prinsip "dibangun dari nol": arsitektur, tokenizer, data, training
loop, dan evaluasi tetap ditulis sendiri, dan tidak ada bobot pretrained yang dipakai.

## Latihan lanjutan yang disarankan

- Tambah RoPE dan multi-head ke `TinyLM`, lalu uji ulang terhadap PyTorch.
- Tulis gradient checkpointing manual untuk memahami trade-off memori vs komputasi.
- Bandingkan Adam dengan SGD+momentum di `TinyLM` dan catat kurva loss.
