# Kawi

Aku sedang membangun pipeline untuk melatih model bahasa dari nol; pretraining belum dimulai.

Mau mencoba cepat? Butuh Python 3.10+ dan torch (lihat bagian Cara pakai):

```bash
pip install -e '.[dev,hub]'
python -m pytest -q
```

## Apa ini

Kawi adalah pipeline untuk melatih model bahasa gaya Llama (decoder-only dengan
RMSNorm, RoPE, SwiGLU, GQA) sepenuhnya dari nol. Autograd, arsitektur, tokenizer
BPE, pipeline data, pretraining, SFT, evaluasi, dan ekspor — semuanya kutulis di
repo ini. Modelnya dwibahasa Indonesia-Inggris. Aku tidak memakai bobot pretrained,
tidak memakai API model pihak ketiga, dan tidak melakukan distilasi dari model lain.

## Status

Daftar singkat komponen yang sudah ada dan yang belum.

Sudah jalan:

- Tokenizer BPE dan pipeline data (pembersihan, FIM, dekontaminasi, shard).
- Arsitektur model, pretraining dan SFT, ekspor ke format Hugging Face Llama.
- Evaluasi bits-per-byte, evaluasi kode berbasis eksekusi, pilihan ganda, gerbang rilis.

Belum:

- Pretraining belum dimulai; belum ada checkpoint model yang dirilis.
- F0 (fondasi) sudah selesai dan teraudit; fase aktif sekarang F1 (data & tokenizer).

## Cara pakai

Mulai dari instalasi, lalu coba perintah CLI utamanya:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[dev,hub]'
```

Setelah terpasang, perintah CLI ini siap kamu pakai:

```bash
kawi tokenizer  # latih tokenizer BPE dari korpus
kawi prepare    # bersihkan + tokenisasi korpus ke shard biner
kawi prep-sft   # bersihkan data instruksi (dedup + cek kontaminasi golden set)
kawi train      # pretraining / SFT dari config YAML
kawi eval       # bits-per-byte (total & per sumber data) + golden set
kawi eval-mc    # pilihan ganda (MMLU-Indo / bebasUTBK dan tugas lokal): akurasi & perplexity
kawi eval-code  # HumanEval / MBPP / tugas lokal: eksekusi unit test, pass@k
kawi gate       # bandingkan hasil eval kandidat vs rilis sebelumnya
kawi export     # ekspor checkpoint ke format Hugging Face (Llama)
kawi generate   # coba model dari terminal
```

Contoh menghasilkan teks dari checkpoint:

```bash
kawi generate --ckpt artifacts/run/best.pt --tokenizer artifacts/tokenizer \
              --prompt "def add(a, b):" --suffix "    return c"
```

Untuk menjalankan test:

```bash
python -m pytest -q
```

## Struktur

Pohon direktori utama repo, biar kamu tahu harus mulai membaca dari mana:

```
src/kawi/         pustaka utama: model, tokenizer, data, train, eval, export
configs/          config YAML pretraining dan SFT
data/             script penyiapan sumber data
eval/             tugas evaluasi (kode, pilihan ganda, golden set)
kaggle/           kernel untuk prepare dan pretraining di Kaggle
scripts/          script pendukung
docs/             dokumentasi arsitektur, evaluasi, rencana, dan brand
tests/            test pytest
```

## Lisensi

Kode: MIT. Bobot model (setelah dirilis): Apache-2.0.
