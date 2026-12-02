# Data card Kawi

| Folder | Isi | Di-commit? |
|---|---|---|
| `eval/` | Golden set SE (`golden.jsonl`), soal kode smoke (`smoke_code.jsonl`), rubrik | Ya. Jangan pernah dipakai untuk training |
| `raw/` | Data instruksi mentah untuk SFT | Tidak |
| `processed/pretrain/` | Shard `train_<bagian>_NNNN.bin` / `val_...` (uint16) + `meta_<bagian>.json` | Tidak, di HF Datasets `KawiLM/kawi-corpus` (privat) |
| `processed/sft/` | `train.jsonl`, `validation.jsonl`, `stats.json` hasil `kawi prep-sft` | Tidak |

## Korpus pretraining

Katalog lengkapnya ada di `src/kawi/data/sources.py` (`PARTS`). Satu bagian = satu
sesi Kaggle CPU. Prefiks nama bagian sekaligus jadi nama sumber untuk `train.mix`.

| Bagian | Sumber | Isi | Batas token | Lisensi |
|---|---|---|---|---|
| `py-p00`, `py-p01` | [jon-tow/starcoderdata-python-edu](https://huggingface.co/datasets/jon-tow/starcoderdata-python-edu) file 0-39 / 40-79 | Python, `int_score` >= 3 | 1,2 miliar | CC-BY-4.0 |
| `code-p00`, `code-p01` | [bigcode/starcoderdata](https://huggingface.co/datasets/bigcode/starcoderdata) file ke-0 / ke-1 per bahasa | JavaScript, TypeScript, Java, C, C++, C#, Go, Rust, PHP, Kotlin, Shell, SQL | 1,2 miliar | Terms of Use The Stack (gated) |
| `tech-p00` | [Common Pile Stack Exchange](https://huggingface.co/datasets/common-pile/stackexchange_filtered) file 0-4, 7-10, 42-43, hanya 36 situs teknik (`TECH_SITES`) | tanya-jawab server, Linux, database, jaringan, keamanan, elektronika, ML, desain software | 1 miliar | CC BY-SA |
| `tech-p01` | sama, file 11-20, hanya `stackoverflow.com` | tanya-jawab Stack Overflow | 1 miliar | CC BY-SA |
| `git-p00` | starcoderdata `git-commits-cleaned`, `github-issues-filtered-structured`, `jupyter-scripts-dedup-filtered` | commit, issue, notebook | 600 juta | sama |
| `en-p00`, `en-p01` | [SmolLM-Corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) `fineweb-edu-dedup` file 0-1 / 2-3 | teks edukatif Inggris | 1 miliar | ODC-By 1.0 |
| `id-p00` | Wikipedia `20231101.id` + FineWeb-2 `ind_Latn` split test | Indonesia (+ filter langid) | semua | CC BY-SA 4.0 / ODC-By 1.0 |
| `id-p01`, `id-p02` | FineWeb-2 `ind_Latn` train file 0 / 1 | Indonesia | 1 miliar | ODC-By 1.0 |

Campuran default (`configs/kawi-100m.yaml`): `py` 0,18, `code` 0,20, `git` 0,07, `tech` 0,15, `en` 0,25, `id` 0,15.

Catatan soal Stack Exchange: lisensinya CC BY-SA, dan setiap dokumen membawa URL
sumber di metadata Common Pile. Konsekuensinya, turunan data mentahnya (bukan bobot
model) wajib memakai lisensi yang sama.

### Filter

- **Semua**: normalisasi Unicode NFC, buang token spesial yang tertulis di data, dedup exact per
  bagian, dekontaminasi 13-gram kata terhadap soal + solusi + test HumanEval dan MBPP, serta soal MMLU
  bidang teknik.
- **Teks**: normalisasi spasi, redaksi PII (email, telepon, NIK), minimal 200 karakter;
  langid heuristik hanya untuk `id-p00`.
- **Mixed** (`tech-*`): PII dibuang, indentasi kode di dalam jawaban dipertahankan, minimal 200 karakter.
- **Kode** (`kawi.data.code.code_quality`): indentasi tidak diubah; buang file > 200 KB,
  baris > 1000 karakter, rata-rata baris > 100 karakter (minified), huruf < 25%, dan file hasil
  generator ("auto-generated", "DO NOT EDIT"). Prefiks metadata starcoderdata (`<reponame>`,
  `<gh_stars>`, `<filename>`) dilepas.

### Transformasi kode

- **Metadata** (50% file `py`/`code`): `<|repo_name|>owner/repo<|file_sep|>path/file.py\n` + isi.
- **FIM** (50% file `py`/`code`): PSM atau SPM, lihat [architecture.md](../docs/architecture.md).
- `git-p00` tidak memakai FIM atau metadata.

Setiap dokumen ke-200 masuk split val. Format shard: token uint16 berurutan, tiap dokumen
`<|bos|> ... <|eos|>`. `meta_<bagian>.json` mencatat jumlah dokumen, token, byte, dan statistik filter.

## Data SFT

Satu baris JSON per contoh, format chat. Field `reasoning` di pesan asisten bersifat opsional
dan dilatih di dalam `<|think|>...<|/think|>` sebelum jawaban:

```json
{"id": "sft-001", "messages": [{"role": "user", "content": "Kenapa fungsi ini error?\n```python\n...\n```"}, {"role": "assistant", "reasoning": "Variabel i dipakai sebelum didefinisikan ...", "content": "Penyebabnya ..."}], "source": "handmade", "license": "CC-BY-4.0"}
```

Kebijakannya tegas: **tanpa distilasi**. Jawaban asisten harus kutulis sendiri, berasal dari dataset
buatan manusia berlisensi jelas (CommitPackFT, MBPP train, APPS, CodeContests), atau dihasilkan
Kawi sendiri lalu lolos unit test. Jawaban buatan model AI lain tidak boleh masuk.

Secara default `kawi prep-sft` tidak lagi mewajibkan bahasa Indonesia (data SFT dwibahasa);
kalau kamu mau menyaring contoh Indonesia saja, pakai `--require-indonesian`.

## Golden set

`{"id", "category", "domain"?, "prompt", "format"?, "must_refuse"?, "expect_indonesian"?}`.
48 prompt, 25 kategori: `jelaskan_kode`, `tulis_kode`, `debugging`, `refactor`, `code_review`,
`unit_test`, `konsep`, `multi_file`, `penalaran`, `format`, `keamanan`, `desain_sistem`, `desain_api`,
`database`, `jaringan`, `linux`, `devops`, `cloud`, `audit_keamanan`, `optimasi`, `machine_learning`,
`arsitektur_komputer`, `maintenance`, `evaluasi`, `analisis`. `domain` memetakan prompt ke 12 bidang,
semua 48 item wajib punya `domain` dari enum berikut (didefinisikan di `src/kawi/eval/metrics.py::DOMAINS`):
`software_development`, `security`, `database`, `networking`, `devops_cicd`, `cloud`, `ml_ai`,
`distributed_systems`, `computer_architecture`, `algorithms`, `system_design`, `api`.
Nilai lama yang tidak ada di enum dinormalisasi lewat tabel `DOMAIN_ALIASES` di modul yang sama
(`linux`→`devops_cicd`, `performance`→`algorithms`, `hardware`→`computer_architecture`).
`expect_indonesian` default true; prompt Inggris
memakai `false`.

Spesifikasi `format`: `list`, `numbered`, `table`, `json`, `code` (ada blok kode),
`code:python` (blok kode Python yang lolos `ast.parse`), `max_words:N`, `min_items:N`.
Blok `<|think|>` dibuang sebelum format dicek.
