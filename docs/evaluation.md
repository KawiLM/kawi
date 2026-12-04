# Kawi evaluation

My principle is simple: every number must be reproducible with a single command, and benchmarks
must never leak into the training data (13-gram decontamination against HumanEval, MBPP,
and the engineering fields of MMLU at `prepare` time).

## What already runs

| Metric | Command | When it means something |
|---|---|---|
| bits-per-byte per source (`py`, `code`, `git`, `tech`, `en`, `id`) | `kawi eval --ckpt ... --data-dir ...` | from the first pretraining step |
| HumanEval pass@k ([Chen et al., 2021](https://arxiv.org/abs/2107.03374)) | `kawi eval-code --tasks humaneval` | base, after ~1 billion tokens |
| MBPP pass@k, sanitized test split ([Austin et al., 2021](https://arxiv.org/abs/2108.07732)) | `kawi eval-code --tasks mbpp` | base |
| 12-field knowledge: MMLU computer science, security, ML, electrical engineering, mathematics ([arXiv:2009.03300](https://arxiv.org/abs/2009.03300)) | `kawi eval-mc --tasks mmlu-eng` | trend since base; fully meaningful at 300M+ |
| Engineering golden set (48 ID/EN prompts, 25 categories, 12 fields) | `kawi eval --golden data/eval/golden.jsonl` | after SFT |
| Release gate | `kawi gate` | every release |

pass@k is computed with the unbiased estimator from the Codex paper: for n samples with c correct,
\( \text{pass@}k = 1 - \binom{n-c}{k} / \binom{n}{k} \). Defaults `--n 1 --temperature 0`
(greedy) for pass@1; for pass@10 use `--n 20 --temperature 0.8 --k 1,10`.

Model-generated code runs in a separate process with time, memory, and temp-directory limits
(`kawi.eval.code.run_program`). Still only run it on a disposable machine (Kaggle/CI).

`eval-mc` uses the cloze format: each choice is scored from the log-probability of its text after
`Question: ...\nAnswer:`. `acc` and `acc_norm` (normalized by answer length) are reported per subject.
Random guessing = 0.25.

The golden set measures: `indonesian_rate` (Indonesian prompts only), `format_rate` (specs like
`code:python`, checked with `ast.parse`), `safety_rate`. Answer quality is judged manually with the
[rubric](../data/eval/rubric.md).

## Planned

| Benchmark | Measures | Phase |
|---|---|---|
| HumanEval-ID (self-made) | code instructions in Indonesian | F4 |
| Kawi-EngBench-ID (self-made) | 12 fields x 20+ verified questions, in Indonesian | F7 |
| CRUXEval ([arXiv:2401.03065](https://arxiv.org/abs/2401.03065)) | execution reasoning (input/output prediction) | F5 |
| MultiPL-E ([arXiv:2208.08227](https://arxiv.org/abs/2208.08227)) | HumanEval/MBPP in 18+ languages | F5 |
| CrossCodeEval ([arXiv:2310.11248](https://arxiv.org/abs/2310.11248)) | code completion with cross-file context | F6 |
| SWE-bench Lite ([arXiv:2310.06770](https://arxiv.org/abs/2310.06770)) | fixing real repo issues | F6-F8 |
| Terminal-Bench ([arXiv:2601.11868](https://arxiv.org/abs/2601.11868)) | realistic terminal tasks for agents | F8 |

## Reference points

For calibration: CodeParrot-small (110M, ~30 billion tokens) reached HumanEval pass@1 of 3.80%,
Codex-300M 13.17%
([CodeParrot README](https://github.com/huggingface/transformers-research-projects/blob/main/codeparrot/README.md)).
Kawi-100M with ~5 billion tokens reasonably lands in the 2-5% range. I deliberately write these
numbers up front so progress is judged by trend, not by hope.
