---
license: apache-2.0
language: [id]
base_model: Qwen/Qwen3-1.7B
tags: [indonesian, gguf, qlora, lauca]
---

# Lauca 1.0 (1.7B, instruct)

Asisten bahasa Indonesia yang ringan, hasil fine-tune QLoRA dari **Qwen3-1.7B** (Apache-2.0).
Lauca **tidak dilatih dari nol**.

## Cara pakai
`llama-server -hf aryasep-a/lauca-1.0-1.7b-instruct-gguf --jinja --reasoning-budget 0`

## Data
| Sumber | Lisensi | Jumlah |
|---|---|---|

## Evaluasi (golden set internal, n = …)
| Metrik | Base | Lauca 1.0 |
|---|---|---|
| Jawaban berbahasa Indonesia | | |
| Kepatuhan format | | |
| Penolakan aman | | |
| Skor manual (1–5) | | |

## Keterbatasan & keselamatan
Bisa salah atau mengarang, terutama untuk fakta terbaru, kesehatan, hukum, dan keuangan.
Jangan dipakai sebagai satu-satunya sumber keputusan penting.
