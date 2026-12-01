# Rencana Induk Lauca

Dokumen ini adalah sumber kebenaran untuk arah Lauca: identitas, visi, misi, prinsip, strategi
teknis, dan cara mengukur kemajuan. Roadmap per fase ada di [roadmap.md](roadmap.md).

## 1. Identitas

| | |
|---|---|
| Nama | **Lauca** |
| Jenis | Artificial Intelligence Model: model bahasa decoder-only (transformer) yang dilatih dari nol |
| Spesialisasi | Software engineering dan programming |
| Bahasa manusia | Indonesia dan Inggris |
| Bahasa pemrograman | Python (fokus utama), JavaScript, TypeScript, Java, C, C++, C#, Go, Rust, PHP, Kotlin, Shell, SQL |
| Pengembang | aryasep-a |
| Lisensi | Kode: MIT. Bobot model: Apache-2.0 |
| Status | v0.3.0.dev0, pipeline siap, pretraining belum dimulai |

**Lauca adalah model, bukan produk.** Lauca bukan aplikasi chat, bukan wrapper API AI pihak
ketiga, dan bukan fine-tune dari model orang lain. Semua kemampuan Lauca harus berasal dari
bobot yang dilatih di repo ini. Aplikasi, editor plugin, atau agen yang memakai Lauca adalah
lapisan di atasnya, bukan identitas Lauca.

Perilaku yang diharapkan dari Lauca:

- Menjawab dengan bahasa yang dipakai pengguna (Indonesia atau Inggris); kode, nama fungsi,
  dan pesan error tetap apa adanya.
- Menunjukkan langkah penalaran untuk masalah yang tidak sepele.
- Jujur saat tidak yakin, dan menyarankan cara memverifikasi (test, menjalankan kode).
- Menolak membantu tindakan yang merugikan orang lain (malware, akses tanpa izin), tetapi tetap
  membantu topik keamanan defensif.

## 2. Visi

Lauca menjadi model AI independen yang memahami, menalar, dan menyelesaikan masalah
pemrograman serta software engineering, dibangun sepenuhnya dari nol, terbuka, dan bisa
dipelajari oleh siapa pun, dengan dukungan kelas satu untuk pengembang berbahasa Indonesia.

## 3. Misi

1. **Membangun setiap lapisan sendiri**: neural network dan backpropagation, arsitektur,
   tokenizer, rekayasa dataset, pretraining, instruction tuning, dan evaluasi.
2. **Mengukur, bukan menebak**: setiap perubahan dibuktikan dengan angka evaluasi yang bisa
   diulang (bits-per-byte, pass@k berbasis eksekusi unit test, golden set).
3. **Bertahap dari fondasi**: kemampuan baru hanya ditambahkan setelah fondasi di bawahnya lolos
   gerbang evaluasi.
4. **Belajar dari kebenaran program**: memakai eksekusi kode dan unit test sebagai sinyal belajar,
   supaya Lauca bisa memperbaiki dirinya tanpa meminjam kecerdasan model lain.
5. **Terbuka dan bisa direproduksi**: config, data card, log training, dan bobot dirilis publik.
6. **Melayani pengembang Indonesia**: instruksi, penjelasan, dan benchmark berbahasa Indonesia.

## 4. Prinsip yang tidak bisa ditawar

1. **Tanpa fondasi pinjaman.** Tidak memakai bobot pretrained, tidak memanggil API AI pihak
   ketiga, tidak melakukan distilasi (melatih Lauca dari jawaban model lain). Data sintetis
   buatan GPT/Claude/Qwen/dll. termasuk distilasi, jadi tidak dipakai.
2. **Yang boleh dipakai sebagai data:** teks dan kode buatan manusia dengan lisensi jelas; data
   yang diturunkan dari *eksekusi program* (input/output hasil menjalankan kode); dan data yang
   dihasilkan **Lauca sendiri** lalu diverifikasi oleh unit test.
3. **Library matematika boleh, model tidak.** PyTorch dan `tokenizers` dipakai sebagai alat hitung
   (perkalian matriks di GPU, BPE cepat), setara kalkulator. Untuk membuktikan bahwa tidak ada
   "kotak hitam", `src/lauca/scratch/` berisi autograd NumPy yang ditulis dari nol dan diuji
   menghasilkan gradien identik dengan PyTorch (lihat [foundations.md](foundations.md)).
4. **Satu perubahan, satu eksperimen.** Ide baru diuji dulu di model ablasi 20M, baru dipakai di
   model yang lebih besar.
5. **Benchmark tidak boleh bocor.** Data latih didekontaminasi terhadap soal evaluasi.
6. **Jujur soal skala.** Target ditulis berdasarkan referensi publik, bukan harapan.

## 5. Kemampuan target dan cara mengukurnya

| Kemampuan | Dibentuk oleh | Diukur dengan | Mulai fase |
|---|---|---|---|
| Memahami & menghasilkan kode multibahasa | Pretraining 50% kode (13 bahasa) | bpb per sumber, HumanEval, MBPP, MultiPL-E | 3 |
| Melengkapi kode di tengah file (autocomplete) | FIM 50% dokumen kode | HumanEval infilling | 3 |
| Memahami instruksi Indonesia & Inggris | 20% teks Indonesia, 30% Inggris, SFT dwibahasa | golden set (`indonesian_rate`, `format_rate`), HumanEval-ID | 4 |
| Menganalisis kode & menemukan bug | Commit (diff + pesan), issue, SFT debugging | golden `debugging`, kategori bug-fix | 4 |
| Debugging, refactoring, code review, unit test | SFT dari commit & tugas buatan manusia | golden set per kategori, eksekusi test | 4 |
| Memahami konteks antarfile | Token `<\|repo_name\|>` `<\|file_sep\|>`, pretraining tingkat repo | CrossCodeEval, golden `multi_file` | 6 |
| Penalaran bertahap | Format `<\|think\|>`, data eksekusi (prediksi output) | CRUXEval, golden `penalaran` | 4-5 |
| Tugas software engineering kompleks | Skala model + konteks panjang + agen | SWE-bench Lite | 6-7 |
| Interaksi terminal & file system | Token `<\|tool_call\|>` `<\|tool_result\|>` + sandbox | tugas agen buatan sendiri | 7 |

## 6. Realita komputasi (anggaran Rp0)

Sumber komputasi: Kaggle 2x T4 gratis (~30 jam GPU/minggu), GitHub Actions untuk otomasi,
Hugging Face untuk menyimpan data, checkpoint, dan rilis.

| Model | Parameter | Token latih | HumanEval pass@1 |
|---|---|---|---|
| CodeParrot-small | 110M | ~30 miliar | 3,80% |
| Codex-300M | 300M | (tidak dipublikasikan) | 13,17% |
| Codex-12B | 12B | (tidak dipublikasikan) | 28,81% |
| SmolLM2-135M | 135M | 2 triliun | (model umum, bukan khusus kode) |
| **Lauca-100M (rencana)** | 100M | ~5,2 miliar | target realistis 2-5% |

Angka CodeParrot dan Codex dari [README CodeParrot](https://github.com/huggingface/transformers-research-projects/blob/main/codeparrot/README.md),
SmolLM2 dari [paper SmolLM2](https://arxiv.org/abs/2502.02737).

Artinya: Lauca-100M akan bisa melengkapi pola kode umum, menulis fungsi pendek, dan menjelaskan
kode sederhana. Debugging lintas file dan tugas kompleks butuh model jauh lebih besar dan
komputasi lebih banyak. Karena itu Lauca dibangun sebagai **tangga model**:

| Tahap | Model | Tujuan | Komputasi |
|---|---|---|---|
| Ablasi | Lauca-20M | Menguji resep data/tokenizer dengan murah | 1 sesi Kaggle per eksperimen |
| Fondasi | Lauca-100M | Model rilis pertama: base + instruct | ~4-8 minggu Kaggle |
| Skala 1 | Lauca-300M | Konteks 4-8k, antarfile | Kaggle berbulan-bulan atau hibah TPU |
| Skala 2 | Lauca-1B | Tugas SE kompleks | Hibah komputasi riset |

Jalur hibah yang realistis: [TPU Research Cloud](https://sites.research.google/trc/about/) dari
Google memberi akses Cloud TPU gratis untuk peneliti yang mau membagikan hasil risetnya secara
terbuka. Rilis Lauca-100M yang terdokumentasi rapi adalah portofolio untuk mendaftar.

## 7. Strategi teknis

### 7.1 Fondasi dari nol

`src/lauca/scratch/` berisi autograd NumPy (Tensor, aturan rantai per operasi, urutan topologis),
transformer mini (attention kausal, SwiGLU, RMSNorm), dan optimizer Adam manual. Test
membandingkan loss dan gradiennya dengan PyTorch untuk blok transformer yang sama (selisih <
1e-9). Model produksi (`src/lauca/model/`) memakai struktur yang sama, dijalankan PyTorch di GPU.

### 7.2 Arsitektur

Decoder-only gaya Llama yang ditulis sendiri: RMSNorm pre-norm, RoPE, SwiGLU, Grouped-Query
Attention, embedding di-tie. Nama modul kompatibel `LlamaForCausalLM`, jadi bobot Lauca bisa
dijalankan di transformers, llama.cpp, dan Ollama tanpa kode khusus. Konteks 2048 token
(kode butuh konteks lebih panjang dari prosa). Detail: [architecture.md](architecture.md).

### 7.3 Tokenizer

BPE byte-level 32.000 token, dilatih dari 500 ribu dokumen campuran: ~45% kode, ~25% Inggris,
~30% Indonesia. Indentasi dipertahankan saat normalisasi supaya BPE belajar token spasi/tab.
24 token spesial dipesan sejak awal (chat, FIM, antarfile, penalaran, alat, cadangan) karena
tokenizer **tidak bisa diganti** setelah pretraining dimulai tanpa mengulang dari nol.

### 7.4 Rekayasa dataset pretraining

| Sumber (`mix`) | Porsi | Isi | Lisensi |
|---|---|---|---|
| `py` | 20% | [starcoderdata-python-edu](https://huggingface.co/datasets/jon-tow/starcoderdata-python-edu), skor edukatif >= 3 | CC-BY-4.0 |
| `code` | 22% | [StarCoderData](https://huggingface.co/datasets/bigcode/starcoderdata): 12 bahasa lain | Terms of Use The Stack (gated) |
| `git` | 8% | StarCoderData: commit (diff + pesan), issue GitHub, notebook Jupyter | sama |
| `en` | 30% | FineWeb-Edu dari [SmolLM-Corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | ODC-By 1.0 |
| `id` | 20% | FineWeb-2 `ind_Latn` + Wikipedia Indonesia | ODC-By 1.0 / CC BY-SA 4.0 |

Kenapa campuran ini, bukan "bahasa dulu baru kode": kode dan teks dilatih bersama sejak awal
seperti StarCoder dan SmolLM2; tokenizer harus melihat kode sejak hari pertama; teks Inggris
edukatif membawa sebagian besar pengetahuan teknik dan sains; teks Indonesia menjaga kemampuan
memahami instruksi Indonesia.

Pipeline (`src/lauca/data/`):

1. **Normalisasi**: Unicode NFC; untuk kode, indentasi dan spasi dalam baris tidak disentuh.
2. **Filter kualitas kode** (heuristik StarCoder/Codex): buang file minified (baris > 1000
   karakter, rata-rata > 100), file hasil generator ("DO NOT EDIT"), file > 200 KB, dan file
   yang hampir tanpa huruf.
3. **PII** untuk teks (NIK, telepon, email); StarCoderData sudah diredaksi penyusunnya.
4. **Dedup exact** per bagian, dan **dekontaminasi** 13-gram terhadap HumanEval & MBPP.
5. **Metadata** (50% file kode): `<|repo_name|>repo<|file_sep|>path` di depan isi file.
6. **FIM** (50% file kode): format PSM/SPM tingkat karakter mengikuti
   [Bavarian dkk., 2022](https://arxiv.org/abs/2207.14255), yang menunjukkan FIM tidak merusak
   kemampuan menulis kiri-ke-kanan.
7. **Token spesial tidak bisa disuntik** lewat data: string seperti `<|eos|>` di dalam file dihapus.

### 7.5 Pretraining

| Tahap | Isi | Status |
|---|---|---|
| P1 | Lauca-100M, 10.000 step x 524.288 token = ~5,2 miliar token, campuran di atas | siap dijalankan |
| P2 (annealing) | 10% akhir: LR turun ke 0, porsi `py` + `en` edukatif dinaikkan | rencana, diuji di 20M dulu |
| P3 (tingkat repo) | File dari repo yang sama disambung dengan `<\|file_sep\|>`, konteks 4-8k | Lauca-300M |

Training berjalan otomatis 2x seminggu di Kaggle, melanjutkan checkpoint, dengan eval bpb per
sumber dan HumanEval/MBPP setiap akhir sesi.

### 7.6 Instruction tuning (SFT)

Format chat Lauca: `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`; pesan asisten boleh
punya field `reasoning` yang ditulis di antara `<|think|>` dan `<|/think|>`. Loss hanya dihitung
pada jawaban asisten.

Data SFT mengikuti prinsip no-distillation:

| Sumber | Isi | Lisensi |
|---|---|---|
| [CommitPackFT](https://huggingface.co/datasets/bigcode/commitpackft) ([OctoPack](https://arxiv.org/abs/2308.07124)) | Pesan commit buatan manusia sebagai instruksi, kode sebelum -> sesudah sebagai jawaban | MIT |
| [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) split train | Soal Python + solusi + test buatan manusia | CC-BY-4.0 |
| [APPS](https://huggingface.co/datasets/codeparrot/apps) train | Soal kompetitif + solusi manusia | MIT |
| [CodeContests](https://huggingface.co/datasets/deepmind/code_contests) train | Soal kompetitif + solusi manusia | CC-BY-4.0 |
| Buatan sendiri | 300-1000 contoh Indonesia: jelaskan kode, debugging, review, unit test | CC-BY-4.0 |

Data instruksi Indonesia untuk kode memang langka. Karena itu contoh buatan sendiri adalah
investasi terpenting di fase 4, dan bisa diperbanyak lewat fase 5.

### 7.7 Belajar dari eksekusi (pembelajaran otomatis yang sah)

Ini cara Lauca memperbaiki dirinya tanpa model lain, mengikuti ide
[STaR](https://arxiv.org/abs/2203.14465) dan [SelfCodeAlign](https://arxiv.org/abs/2410.24198):

1. Lauca membuat beberapa solusi untuk soal yang punya unit test (MBPP/APPS train, soal buatan sendiri).
2. Solusi dijalankan di sandbox (`lauca.eval.code.run_program`); hanya yang lolos test disimpan.
3. Solusi yang lolos dipakai sebagai data SFT putaran berikutnya.
4. Setiap putaran harus menaikkan pass@1 di benchmark yang **tidak** dipakai untuk latihan.

Variasi kedua: **data eksekusi**. Fungsi dari korpus dijalankan dengan input acak, lalu dibuat
soal "prediksi output" seperti [CRUXEval](https://arxiv.org/abs/2401.03065). Jawabannya berasal
dari interpreter Python, bukan dari model lain, jadi melatih pemahaman logika program secara jujur.

### 7.8 Evaluasi

Rincian lengkap di [evaluation.md](evaluation.md). Ringkasnya:

- **bits-per-byte per sumber** (`py`, `code`, `git`, `en`, `id`): kesehatan pretraining.
- **HumanEval** ([Chen dkk., 2021](https://arxiv.org/abs/2107.03374)) dan **MBPP**
  ([Austin dkk., 2021](https://arxiv.org/abs/2108.07732)): pass@k berbasis eksekusi unit test.
- **Golden set SE** (`data/eval/golden.jsonl`, 28 prompt ID/EN): jelaskan kode, tulis kode,
  debugging, refactor, code review, unit test, konsep, antarfile, penalaran, keamanan.
- **Gerbang rilis** (`lauca gate`): bpb tidak boleh naik, pass@1 tidak boleh turun, metrik golden
  tidak boleh turun melewati toleransi.
- Nanti: MultiPL-E ([arXiv:2208.08227](https://arxiv.org/abs/2208.08227)) untuk banyak bahasa,
  CRUXEval untuk penalaran eksekusi, CrossCodeEval ([arXiv:2310.11248](https://arxiv.org/abs/2310.11248))
  untuk antarfile, SWE-bench ([arXiv:2310.06770](https://arxiv.org/abs/2310.06770)) untuk tugas nyata.

### 7.9 Interaksi alat (jangka panjang)

Token `<|tool_call|>` dan `<|tool_result|>` sudah dipesan. Setelah Lauca kuat di kode (fase 6),
ia dilatih memanggil alat (menjalankan perintah terminal, membaca/menulis file, menjalankan test)
di sandbox. Ini lapisan di atas model inti, bukan identitas utama Lauca.

## 8. Saran yang berbeda dari rencana awal

1. **Backpropagation dari nol untuk pemahaman, bukan untuk produksi.** Menulis ulang kernel GPU
   sendiri akan memakan berbulan-bulan tanpa menambah kecerdasan model. Autograd NumPy di
   `lauca.scratch` membuktikan pemahaman dan diuji identik dengan PyTorch; produksi tetap PyTorch.
2. **Kode dan bahasa dilatih bersamaan**, bukan bahasa dulu. Tokenizer dan representasi model
   terbentuk di pretraining; menunda kode berarti mengulang dari nol.
3. **Kebijakan no-distillation ditulis eksplisit.** Banyak model kode kecil terlihat pintar karena
   dilatih dari jawaban GPT. Contohnya phi-1 ([arXiv:2306.11644](https://arxiv.org/abs/2306.11644))
   memakai data sintetis GPT-3.5. Lauca sengaja tidak menempuh jalan itu supaya kecerdasannya
   benar-benar miliknya, dan menggantinya dengan belajar dari eksekusi (7.7).
4. **Python dulu untuk sinyal belajar.** Semua bahasa ada di pretraining, tetapi eval eksekusi dan
   putaran belajar dari eksekusi dimulai di Python, karena test-nya paling mudah dijalankan.
5. **Bangun HumanEval-ID**: terjemahkan docstring 164 soal HumanEval ke bahasa Indonesia secara
   manual. Ini benchmark kode berbahasa Indonesia yang bisa jadi kontribusi publik pertama Lauca.
6. **Ablasi 20M sebelum setiap keputusan besar** (rasio campuran, laju FIM, porsi Indonesia).
   Satu sesi Kaggle per eksperimen jauh lebih murah dari salah resep di 100M.
7. **Publikasikan hasil setiap fase** (model card, log, laporan singkat). Ini syarat program hibah
   komputasi seperti TPU Research Cloud, jalan paling realistis menuju Lauca-1B dengan Rp0.

## 9. Risiko dan mitigasi

| Risiko | Dampak | Mitigasi |
|---|---|---|
| Throughput T4 lebih lambat dari perkiraan | Pretraining > 8 minggu | Ukur `tok_s` sesi pertama; turunkan `max_steps` (rasio token/parameter tetap > 20) |
| Kuota Kaggle berubah / T4x2 dihitung ganda | Jadwal molor | Jadwal `pretrain.yml` diubah ke 1x seminggu; checkpoint aman di HF |
| Skor HumanEval mendekati 0 di 100M | Motivasi turun | Target realistis ditulis di depan; pantau bpb `py` dan golden; skala lewat hibah |
| Data instruksi Indonesia kurang | Instruct lemah di bahasa Indonesia | Contoh buatan sendiri + putaran belajar dari eksekusi + HumanEval-ID |
| Kontaminasi benchmark | Skor menipu | Dekontaminasi 13-gram, eval hanya pada split test |
| Lisensi data | Rilis bermasalah | Hanya sumber berlisensi jelas; data card mencatat setiap sumber |
| Kode berbahaya dari model dijalankan | Keamanan | Eksekusi hanya di sandbox sekali pakai (Kaggle/CI) dengan batas waktu & memori |

## 10. Keputusan yang diuji lewat eksperimen

- Porsi Indonesia 20% vs 10% vs 30% (dampak ke bpb `py` dan `id`).
- FIM 0,5 vs 0,9 (paper FIM menyarankan laju tinggi tetap aman).
- Vocab 32k vs 49k (efisiensi token kode vs porsi parameter embedding).
- `rope_theta` lebih besar untuk persiapan konteks 8k.
- Annealing dengan data edukatif di 10% akhir training.

## Referensi utama

- StarCoder: [arXiv:2305.06161](https://arxiv.org/abs/2305.06161); StarCoder2 & The Stack v2: [arXiv:2402.19173](https://arxiv.org/abs/2402.19173)
- FIM: [arXiv:2207.14255](https://arxiv.org/abs/2207.14255)
- Chinchilla (compute-optimal): [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)
- Codex / HumanEval: [arXiv:2107.03374](https://arxiv.org/abs/2107.03374); MBPP: [arXiv:2108.07732](https://arxiv.org/abs/2108.07732)
- OctoPack / CommitPackFT: [arXiv:2308.07124](https://arxiv.org/abs/2308.07124)
- STaR: [arXiv:2203.14465](https://arxiv.org/abs/2203.14465); SelfCodeAlign: [arXiv:2410.24198](https://arxiv.org/abs/2410.24198)
- CRUXEval: [arXiv:2401.03065](https://arxiv.org/abs/2401.03065); MultiPL-E: [arXiv:2208.08227](https://arxiv.org/abs/2208.08227)
- CrossCodeEval: [arXiv:2310.11248](https://arxiv.org/abs/2310.11248); SWE-bench: [arXiv:2310.06770](https://arxiv.org/abs/2310.06770)
- SmolLM2: [arXiv:2502.02737](https://arxiv.org/abs/2502.02737)
