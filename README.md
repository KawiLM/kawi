# Lauca

Lauca adalah **General-Purpose Engineering Intelligence Model**: satu AI model yang dibangun dari nol
untuk software engineering, programming, dan computer engineering secara luas.
Bukan aplikasi, bukan wrapper API, dan bukan fine-tune model orang lain: neural network,
arsitektur, tokenizer, dataset, pretraining, instruction tuning, dan evaluasinya dibangun di
repo ini, lalu dirilis sebagai bobot terbuka di Hugging Face (format `transformers` + GGUF).

Lauca dilatih untuk 10 kemampuan (coding, debugging, building, evaluating, auditing, testing,
designing, optimizing, analyzing, maintaining) di 12 bidang, dari bahasa pemrograman, algoritma,
database, web, jaringan, cloud, Linux, DevOps, keamanan, dan ML sampai arsitektur komputer dan
system design. Ia memahami bahasa manusia (Indonesia dan Inggris) dan bahasa pemrograman (Python
sebagai fokus, plus 12 bahasa lain). Kemampuan agent (terminal, file, test) menyusul sebagai
lapisan di atas model inti ([docs/agent.md](docs/agent.md)). Arah, prinsip, dan alasan setiap keputusan ada di
[docs/PLAN.md](docs/PLAN.md); tahapannya di [docs/roadmap.md](docs/roadmap.md).

| | Lauca-100M (rilis pertama) |
|---|---|
| Arsitektur | decoder-only gaya Llama: RMSNorm, RoPE, SwiGLU, GQA, embedding di-tie |
| Ukuran | 100,1 juta parameter (12 layer, dim 768, 12 head / 4 KV head, FFN 2048) |
| Konteks | 2048 token |
| Tokenizer | BPE byte-level 32.000 token, dilatih sendiri dari kode + Inggris + Indonesia; token FIM, repo, penalaran, dan alat |
| Data | ~5,2 miliar token: 45% kode (Python edukatif, 12 bahasa, commit/issue/notebook), 15% tanya-jawab teknik 12 bidang (Stack Exchange), 25% Inggris edukatif, 15% Indonesia |
| Kemampuan dilatih | menulis kode kiri-ke-kanan, fill-in-the-middle, lalu instruksi SE dwibahasa (SFT) |
| Evaluasi | bits-per-byte per sumber, HumanEval & MBPP pass@k (eksekusi unit test), MMLU bidang teknik, golden set engineering 48 prompt |
| Hardware | Kaggle 2x T4 gratis, sesi 11 jam yang saling menyambung |

Target realistis Lauca-100M adalah HumanEval pass@1 beberapa persen (pembanding:
CodeParrot 110M = 3,8%). Kemampuan yang lebih tinggi datang dari tangga skala 300M -> 1B,
bukan dari trik. Lihat [docs/evaluation.md](docs/evaluation.md).

## Prinsip

- Tanpa bobot pretrained, tanpa API AI pihak ketiga, **tanpa distilasi** (tidak belajar dari
  jawaban model lain).
- Data: buatan manusia berlisensi jelas, hasil eksekusi program, atau buatan Lauca sendiri yang
  lolos unit test.
- Setiap kemampuan baru harus lolos gerbang evaluasi yang terukur.

## Struktur

```
src/lauca/
  scratch/        autograd + transformer mini dari nol (NumPy), gradien diuji = PyTorch
  model/          arsitektur produksi (config.py, model.py) + generate dengan KV cache
  tokenizer.py    BPE + 24 token spesial + template chat (dengan blok <|think|>)
  data/           clean (teks/kode), code (filter, FIM, metadata, dekontaminasi),
                  sources (katalog bagian korpus), shards (uint16 + loader campuran)
  train.py        loop pretraining/SFT: fp16 + GradScaler, DDP torchrun, resume, batas waktu, mix
  eval/           lm (bpb per sumber), code (HumanEval/MBPP pass@k), mc (MMLU teknik), golden, gate
  export.py       ekspor ke format Hugging Face Llama
  cli.py          perintah `lauca ...`
configs/          lauca-tiny (uji CPU), lauca-20m (ablasi), lauca-100m, lauca-100m-sft
kaggle/           kernel prepare (CPU) dan pretrain (GPU)
scripts/          konversi GGUF, model card
data/             data card, golden set engineering, soal smoke, rubrik
docs/             PLAN, roadmap, agent, foundations, architecture, evaluation, setup
docs/brand/       identitas visual: logo, warna, tipografi, fotografi
.github/workflows ci, prepare-data, pretrain (otomatis 2x/minggu), release
```

## Coba di laptop (CPU, ~2 menit)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,hub]"
python -c "import sys,json; sys.path.insert(0,'tests'); from conftest import make_corpus, make_code; \
open('corpus.jsonl','w').write(''.join(json.dumps({'text':d})+'\n' for d in make_corpus(1500,1))); \
open('code.jsonl','w').write(''.join(json.dumps({'text':d})+'\n' for d in make_code(600,1)))"
lauca tokenizer corpus.jsonl code.jsonl --vocab-size 512 --out artifacts/tiny/tokenizer
lauca prepare corpus.jsonl --tokenizer artifacts/tiny/tokenizer --out artifacts/tiny/data --min-chars 50 --part id-p00
lauca prepare code.jsonl --tokenizer artifacts/tiny/tokenizer --out artifacts/tiny/data --min-chars 20 \
              --part py-p00 --kind code --fim-rate 0.5
lauca train --config configs/lauca-tiny.yaml
lauca eval-code --ckpt artifacts/tiny/run/best.pt --tokenizer artifacts/tiny/tokenizer \
                --tasks data/eval/smoke_code.jsonl --max-new-tokens 32
lauca generate --ckpt artifacts/tiny/run/best.pt --tokenizer artifacts/tiny/tokenizer \
               --prompt "def add(a, b):" --suffix "    return c"     # fill-in-the-middle
```

Model tiny ini hanya membuktikan pipeline berjalan; outputnya belum bermakna.

## Alur training sungguhan

1. `prepare-data` (manual, Kaggle CPU, satu bagian per sesi): `py-p00` sekaligus melatih
   tokenizer, lalu `code-p00`, `git-p00`, `en-p00`, `id-p00`, dan seterusnya. Shard diunggah ke
   HF Datasets privat `aryasep-a/lauca-corpus`.
2. `pretrain` (otomatis Senin & Kamis 22:00 WIB, Kaggle 2x T4): melanjutkan checkpoint terakhir
   di `aryasep-a/lauca-100m-v2-ckpt`, berhenti rapi di menit ke-650, eval bpb + HumanEval/MBPP.
3. `release` (manual): gerbang eval (bpb tidak naik, pass@1 tidak turun), ekspor HF,
   GGUF f16 + q8_0, model card, unggah ke `aryasep-a/lauca-100m`.
4. Tahap instruct: `lauca prep-sft`, `lauca train --config configs/lauca-100m-sft.yaml`,
   `lauca eval` + `lauca eval-code`.

Detail: [docs/setup.md](docs/setup.md), [docs/architecture.md](docs/architecture.md),
[docs/foundations.md](docs/foundations.md).

## Riwayat

- Commit `ed5f2cf`: Lauca sebagai model bahasa Indonesia murni (digantikan arah kode ini).
- Tag `lauca-finetune-v0`: versi fine-tune Qwen3 + gateway VPS.
- Tag `legacy-laucaa-v0.2.2` dan branch `legacy/laucaa`: toolkit NumPy lama.

Lisensi kode: MIT. Bobot model: Apache-2.0.
