# Kawi

An AI language model for software engineering and computer engineering, built from
scratch: the autograd engine, architecture, tokenizer, dataset pipeline, pretraining,
SFT, and evaluation all live in this repo. A continuation of
[Lauca](https://github.com/aryasep-a/Lauca); the code package is still named `lauca`
and will be migrated to `kawi` in stages.

## Principles

- No pretrained weights, no third-party AI APIs, no distillation.
- Training data only from clearly licensed sources, program execution, or the model's
  own output that passes unit tests.
- Every new capability must pass a measurable evaluation gate; benchmarks are
  decontaminated from training data.

## Planned Model

The first model, Kawi-100M: a Llama-style decoder-only transformer (RMSNorm, RoPE,
SwiGLU, GQA), 100 million parameters, 2048-token context, a self-trained 32k BPE
tokenizer. Target HumanEval pass@1 is a few percent — realistic at this size.
Full plan and roadmap: [docs/PLAN.md](docs/PLAN.md), [docs/roadmap.md](docs/roadmap.md).

## Try It

The full pipeline on CPU, about two minutes:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,hub]"

# tiny demo corpus
python -c "import sys,json; sys.path.insert(0,'tests'); from conftest import make_corpus, make_code; \
open('corpus.jsonl','w').write(''.join(json.dumps({'text':d})+'\n' for d in make_corpus(1500,1))); \
open('code.jsonl','w').write(''.join(json.dumps({'text':d})+'\n' for d in make_code(600,1)))"

lauca tokenizer corpus.jsonl code.jsonl --vocab-size 512 --out artifacts/tiny/tokenizer
lauca prepare corpus.jsonl --tokenizer artifacts/tiny/tokenizer --out artifacts/tiny/data \
              --min-chars 50 --part id-p00
lauca prepare code.jsonl --tokenizer artifacts/tiny/tokenizer --out artifacts/tiny/data \
              --min-chars 20 --part py-p00 --kind code --fim-rate 0.5
lauca train --config configs/lauca-tiny.yaml
lauca generate --ckpt artifacts/tiny/run/best.pt --tokenizer artifacts/tiny/tokenizer \
               --prompt "def add(a, b):" --suffix "    return c"
```

Run the tests:

```bash
pip install -e ".[dev]"
pytest
```

## Structure

```
src/lauca/
  scratch/        from-scratch NumPy autograd, gradients tested identical to PyTorch
  model/          production architecture + generate with KV cache
  tokenizer.py    32k BPE, 24 special tokens, chat template
  data/           cleaning, FIM, benchmark decontamination, uint16 shards
  train.py        pretraining/SFT: fp16, DDP, resume, time budget
  eval/           bpb per source, HumanEval/MBPP, MMLU, release gate
  export.py       export to Hugging Face Llama format
configs/          lauca-tiny, lauca-20m (ablation), lauca-100m, lauca-100m-sft
kaggle/           prepare (CPU) and pretrain (2x T4) kernels
docs/             PLAN, roadmap, architecture, evaluation, setup
```

## License

Code: MIT. Model weights (once released): Apache-2.0.
