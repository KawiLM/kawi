# Roadmap Lauca

Setiap fase punya **gerbang keluar**. Fase berikutnya hanya dimulai setelah gerbang fase
sebelumnya lolos dan hasilnya dicatat (log, `eval.json`, model card). Alasan teknis tiap
keputusan ada di [PLAN.md](PLAN.md).

## F0. Fondasi (selesai)

- [x] Autograd NumPy dari nol (`lauca.scratch`): Tensor, backprop, cross-entropy, RMSNorm
- [x] Transformer mini + Adam manual; gradien diuji identik dengan PyTorch
- [x] Transformer gaya Llama di PyTorch (`lauca.model`), ekspor ke HF/GGUF diuji
- [x] Tokenizer BPE dengan 24 token spesial (chat, FIM, antarfile, penalaran, alat)
- [x] Pipeline data kode: filter kualitas, metadata repo, FIM, dekontaminasi
- [x] Eval eksekusi (`lauca eval-code`: HumanEval, MBPP, pass@k) + gerbang rilis
- [x] Otomasi Kaggle + GitHub Actions + Hugging Face; CI smoke end-to-end

Gerbang: CI hijau, semua test lulus. **Lolos.**

## F1. Data & tokenizer

- [ ] Terima Terms of Use StarCoderData di Hugging Face
- [ ] Jalankan `prepare-data` per bagian, satu per satu: `py-p00` (melatih tokenizer) ->
      `code-p00` -> `git-p00` -> `en-p00` -> `id-p00` -> sisanya
- [ ] Catat fertility tokenizer (token per byte) per sumber dan per bahasa pemrograman
- [ ] Catat statistik filter (berapa file dibuang per alasan) dan jumlah dokumen terdekontaminasi
- [ ] Data card lengkap di repo `aryasep-a/lauca-corpus`

Gerbang: >= 6 miliar token train tersedia di semua sumber `mix`; fertility kode Python
<= 0,35 token/byte; tidak ada token spesial di dalam data.

## F2. Ablasi Lauca-20M

- [ ] Baseline 20M dengan campuran default
- [ ] FIM 0 vs 0,5 (bpb `py` kiri-ke-kanan tidak boleh lebih buruk)
- [ ] Porsi Indonesia 10% / 20% / 30%
- [ ] Annealing 10% akhir dengan data edukatif vs tanpa

Gerbang: resep final dipilih berdasarkan bpb per sumber, dicatat di `docs/experiments/`.

## F3. Lauca-100M base

- [ ] Pretraining 10.000 step (~5,2 miliar token), 2 sesi Kaggle per minggu
- [ ] Ukur `tok_s` sesi pertama, hitung ulang estimasi minggu
- [ ] Eval tiap sesi: bpb per sumber, HumanEval & MBPP pass@1
- [ ] Rilis `aryasep-a/lauca-100m` (safetensors + GGUF + model card)

Gerbang (target jujur untuk 100M / 5B token): bpb turun stabil di semua sumber; HumanEval
pass@1 >= 2%; MBPP pass@1 >= 3%; FIM menghasilkan kode yang ter-parse.

## F4. Lauca-100M-Instruct (SFT)

- [ ] Susun data SFT tanpa distilasi: CommitPackFT, MBPP train, APPS, CodeContests
- [ ] Tulis 300-1000 contoh Indonesia sendiri (jelaskan kode, debugging, review, unit test),
      sebagian dengan field `reasoning`
- [ ] Bangun HumanEval-ID (terjemahan manual 164 docstring)
- [ ] SFT + eval golden + eval kode

Gerbang: `indonesian_rate` >= 0,8; `format_rate` naik dari base; HumanEval/MBPP tidak turun
lebih dari 1 poin dari base.

## F5. Belajar dari eksekusi

- [ ] Putaran expert iteration: sampling -> jalankan test -> simpan yang lolos -> SFT ulang
- [ ] Data prediksi output dari eksekusi fungsi korpus (gaya CRUXEval)
- [ ] Eval CRUXEval dan MultiPL-E

Gerbang: setiap putaran menaikkan pass@1 pada benchmark yang tidak dipakai latihan; berhenti
saat kenaikan < 0,5 poin dua putaran berturut-turut.

## F6. Skala

- [ ] Ajukan TPU Research Cloud dengan hasil F3-F5 sebagai portofolio
- [ ] Lauca-300M, konteks 4-8k, pretraining tingkat repo (`<|repo_name|>`, `<|file_sep|>`)
- [ ] Eval CrossCodeEval (antarfile) dan SWE-bench Lite
- [ ] Lauca-1B bila komputasi tersedia

Gerbang: 300M mengungguli 100M di semua benchmark dengan resep yang sama.

## F7. Agen (lapisan di atas model inti)

- [ ] Format `<|tool_call|>` / `<|tool_result|>` untuk terminal, baca/tulis file, menjalankan test
- [ ] Sandbox eksekusi aman untuk latihan dan evaluasi agen
- [ ] Trajektori agen diverifikasi test, bukan disalin dari model lain

Gerbang: menyelesaikan tugas multi-langkah di repo uji tanpa bantuan manusia.
