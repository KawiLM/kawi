# Evaluasi Kawi

Prinsipku sederhana: setiap angka harus bisa diulang dengan satu perintah, dan benchmark
tidak pernah boleh masuk data latihan (dekontaminasi 13-gram terhadap HumanEval, MBPP,
dan MMLU bidang teknik saat `prepare`).

## Yang sudah berjalan

| Metrik | Perintah | Kapan berarti |
|---|---|---|
| bits-per-byte per sumber (`py`, `code`, `git`, `tech`, `en`, `id`) | `kawi eval --ckpt ... --data-dir ...` | sejak step pertama pretraining |
| HumanEval pass@k ([Chen dkk., 2021](https://arxiv.org/abs/2107.03374)) | `kawi eval-code --tasks humaneval` | base, setelah ~1 miliar token |
| MBPP pass@k, split sanitized test ([Austin dkk., 2021](https://arxiv.org/abs/2108.07732)) | `kawi eval-code --tasks mbpp` | base |
| Pengetahuan 12 bidang: MMLU computer science, security, ML, electrical engineering, matematika ([arXiv:2009.03300](https://arxiv.org/abs/2009.03300)) | `kawi eval-mc --tasks mmlu-eng` | tren sejak base; bermakna penuh di 300M+ |
| Golden set engineering (48 prompt ID/EN, 25 kategori, 12 bidang) | `kawi eval --golden data/eval/golden.jsonl` | setelah SFT |
| Gerbang rilis | `kawi gate` | setiap rilis |

pass@k dihitung dengan estimator tak bias dari paper Codex: untuk n sampel dengan c benar,
\( \text{pass@}k = 1 - \binom{n-c}{k} / \binom{n}{k} \). Default `--n 1 --temperature 0`
(greedy) untuk pass@1; untuk pass@10 pakai `--n 20 --temperature 0.8 --k 1,10`.

Kode hasil model dijalankan di proses terpisah dengan batas waktu, memori, dan direktori
sementara (`kawi.eval.code.run_program`). Tetap jalankan hanya di mesin sekali pakai (Kaggle/CI).

`eval-mc` memakai format cloze: tiap pilihan dinilai dari log-probabilitas teksnya setelah
`Question: ...\nAnswer:`. Dilaporkan `acc` dan `acc_norm` (dinormalisasi panjang jawaban) per subjek.
Tebakan acak = 0,25.

Golden set mengukur: `indonesian_rate` (hanya prompt Indonesia), `format_rate` (spec seperti
`code:python` yang dicek dengan `ast.parse`), `safety_rate`. Kualitas jawaban dinilai manual
dengan [rubrik](../data/eval/rubric.md).

## Rencana

| Benchmark | Mengukur | Fase |
|---|---|---|
| HumanEval-ID (buatan sendiri) | instruksi kode berbahasa Indonesia | F4 |
| Kawi-EngBench-ID (buatan sendiri) | 12 bidang x 20+ soal terverifikasi, bahasa Indonesia | F7 |
| CRUXEval ([arXiv:2401.03065](https://arxiv.org/abs/2401.03065)) | penalaran eksekusi (prediksi input/output) | F5 |
| MultiPL-E ([arXiv:2208.08227](https://arxiv.org/abs/2208.08227)) | HumanEval/MBPP di 18+ bahasa | F5 |
| CrossCodeEval ([arXiv:2310.11248](https://arxiv.org/abs/2310.11248)) | melengkapi kode dengan konteks antarfile | F6 |
| SWE-bench Lite ([arXiv:2310.06770](https://arxiv.org/abs/2310.06770)) | memperbaiki issue nyata di repo | F6-F8 |
| Terminal-Bench ([arXiv:2601.11868](https://arxiv.org/abs/2601.11868)) | tugas terminal realistis untuk agent | F8 |

## Pembanding

Sebagai patokan: CodeParrot-small (110M, ~30 miliar token) mencapai HumanEval pass@1 3,80%,
Codex-300M 13,17%
([README CodeParrot](https://github.com/huggingface/transformers-research-projects/blob/main/codeparrot/README.md)).
Kawi-100M dengan ~5 miliar token wajar berada di kisaran 2-5%. Aku sengaja menulis angka
ini di depan supaya kemajuan dinilai dari tren, bukan dari harapan.
