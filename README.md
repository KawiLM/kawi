# Kawi

I'm building a pipeline to train a language model from scratch; pretraining has not started yet.

Want to try it quickly? You need Python 3.10+ and torch (see Usage):

```bash
pip install -e '.[dev,hub]'
python -m pytest -q
```

## What is this

Kawi is a pipeline for training a Llama-style language model (decoder-only with
RMSNorm, RoPE, SwiGLU, GQA) entirely from scratch. Autograd, the architecture, the
BPE tokenizer, the data pipeline, pretraining, SFT, evaluation, and export — I wrote
all of it in this repo. The model is bilingual Indonesian-English. I use no pretrained
weights, no third-party model APIs, and no distillation from other models.

## Status

A quick list of what exists and what doesn't yet.

Working:

- BPE tokenizer and data pipeline (cleaning, FIM, decontamination, sharding).
- Model architecture, pretraining and SFT, export to Hugging Face Llama format.
- Bits-per-byte evaluation, execution-based code evaluation, multiple choice, release gate.

Not yet:

- Pretraining has not started; no model checkpoints released.
- F0 (foundations) is done and audited; the active phase is now F1 (data & tokenizer).

## Usage

Start with installation, then try the main CLI commands:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[dev,hub]'
```

Once installed, these CLI commands are ready to use:

```bash
kawi tokenizer  # train the BPE tokenizer from the corpus
kawi prepare    # clean + tokenize the corpus into binary shards
kawi prep-sft   # clean instruction data (dedup + golden-set contamination check)
kawi train      # pretraining / SFT from a YAML config
kawi eval       # bits-per-byte (total & per data source) + golden set
kawi eval-mc    # multiple choice (MMLU-Indo / bebasUTBK and local tasks): accuracy & perplexity
kawi eval-code  # HumanEval / MBPP / local tasks: run unit tests, pass@k
kawi gate       # compare candidate eval results against the previous release
kawi export     # export a checkpoint to Hugging Face (Llama) format
kawi generate   # try the model from the terminal
```

Example of generating text from a checkpoint:

```bash
kawi generate --ckpt artifacts/run/best.pt --tokenizer artifacts/tokenizer \
              --prompt "def add(a, b):" --suffix "    return c"
```

To run the tests:

```bash
python -m pytest -q
```

## Structure

The main directory tree of the repo, so you know where to start reading:

```
src/kawi/         main library: model, tokenizer, data, train, eval, export
configs/          YAML configs for pretraining and SFT
data/             scripts for preparing data sources
eval/             evaluation tasks (code, multiple choice, golden set)
kaggle/           kernels for prepare and pretraining on Kaggle
scripts/          helper scripts
docs/             documentation for architecture, evaluation, roadmap, and brand
tests/            pytest tests
```

## License

Code: MIT. Model weights (once released): Apache-2.0.
