# Kawi

Model bahasa AI untuk software engineering dan computer engineering, dibangun dari nol:
autograd, arsitektur, tokenizer, dataset, pretraining, SFT, dan evaluasinya semuanya
ada di repo ini. Kelanjutan dari proyek [Lauca](https://github.com/aryasep-a/Lauca);
paket kode masih bernama `lauca` dan akan dimigrasi bertahap ke `kawi`.

## Prinsip

- Tanpa bobot pretrained, tanpa API AI pihak ketiga, tanpa distilasi.
- Data hanya dari sumber berlisensi jelas, hasil eksekusi program, atau buatan model
  sendiri yang lolos unit test.
- Setiap kemampuan baru harus lolos gerbang evaluasi yang terukur; benchmark
  didekontaminasi dari data latih.

## Rencana Model

Model pertama, Kawi-100M: decoder-only gaya Llama (RMSNorm, RoPE, SwiGLU, GQA),
100 juta parameter, konteks 2048, tokenizer BPE 32k buatan sendiri.
Target HumanEval pass@1 beberapa persen — realistis untuk ukuran ini.
Rencana lengkap dan tahapan: [docs/PLAN.md](docs/PLAN.md), [docs/roadmap.md](docs/roadmap.md).

## Coba

Pipeline lengkap di CPU, sekitar dua menit:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,hub]"

# korpus mini untuk demo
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

Untuk test:

```bash
pip install -e ".[dev]"
pytest
```

## Struktur

```
src/lauca/
  scratch/        autograd NumPy dari nol, gradien diuji identik dengan PyTorch
  model/          arsitektur produksi + generate dengan KV cache
  tokenizer.py    BPE 32k, 24 token spesial, template chat
  data/           pembersihan, FIM, dekontaminasi, shard uint16
  train.py        pretraining/SFT: fp16, DDP, resume, batas waktu
  eval/           bpb per sumber, HumanEval/MBPP, MMLU, gerbang rilis
  export.py       ekspor ke format Hugging Face Llama
configs/          lauca-tiny, lauca-20m (ablasi), lauca-100m, lauca-100m-sft
kaggle/           kernel prepare (CPU) dan pretrain (2x T4)
docs/             PLAN, roadmap, architecture, evaluation, setup
```

## Lisensi

Kode: MIT. Bobot model (setelah dirilis): Apache-2.0.
