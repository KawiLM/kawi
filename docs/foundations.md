# Foundations: neural network & backpropagation from scratch

`src/kawi/scratch/` is the most basic Kawi implementation: no PyTorch, only NumPy.
Its purpose is to understand and **prove** every piece of math that PyTorch will later run
on the GPU — not to train a production model.

## Contents

| File | Contents |
|---|---|
| `autograd.py` | `Tensor` with a computation graph and `backward()` (topological order + chain rule). Operations: `+`, `*`, `@`, power, `exp`, `log`, `sum`, `mean`, `reshape`, `transpose`, `take_rows` (embedding), `masked_fill`, `softmax`, `silu`; plus `cross_entropy` and `rms_norm` |
| `model.py` | `TinyLM`: 1 transformer block (RMSNorm pre-norm, causal attention, SwiGLU, tied embedding) and `adam_step` (manual Adam) |

Broadcasting is handled by `_unbroadcast`: gradients are summed back to the operand's original shape.

## Correctness proofs (`tests/test_scratch.py`)

1. **Finite differences**: the gradient of every operation is compared with the numerical
   derivative \( (f(x+\epsilon) - f(x-\epsilon)) / 2\epsilon \) (tolerance 1e-6).
2. **Identical to PyTorch**: the same transformer block written in PyTorch (float64) with
   the same weights; loss differs by < 1e-9 and the gradient of every parameter matches (tolerance 1e-9).
3. **It learns**: `TinyLM` + manual Adam drives the loss on a simple pattern below 0.1.

## Mapping to the production model

| Concept | `kawi.scratch` | `kawi.model` (PyTorch) |
|---|---|---|
| Embedding | `emb.take_rows(idx)` | `nn.Embedding` |
| Positions | learned positional embedding | RoPE (no parameters) |
| Normalization | `rms_norm` | `RMSNorm` |
| Attention | 1 full head, `triu` mask | multi-head GQA, causal `scaled_dot_product_attention`, KV cache |
| MLP | SwiGLU `(silu(h W1) * h W3) W2` | same (`gate_proj`, `up_proj`, `down_proj`) |
| Output | `x @ emb.T` (tied) | `lm_head` tied to the embedding |
| Loss | manual `cross_entropy` | `F.cross_entropy` |
| Backprop | `Tensor.backward()` | `loss.backward()` (PyTorch autograd) |
| Optimizer | `adam_step` | `torch.optim.AdamW` + cosine LR, grad clip, fp16 GradScaler |

The production differences from the scratch version are only about **efficiency** (GPU kernels, mixed
precision, 2-GPU parallelism) and **scale**, not algorithm. That is why Kawi uses PyTorch for
production without breaking the "built from scratch" principle: the architecture, tokenizer, data,
training loop, and evaluation are still written by hand, and no pretrained weights are used.

## Recommended follow-up exercises

- Add RoPE and multi-head to `TinyLM`, then re-verify against PyTorch.
- Write manual gradient checkpointing to understand the memory vs compute trade-off.
- Compare Adam with SGD+momentum on `TinyLM` and plot the loss curves.
