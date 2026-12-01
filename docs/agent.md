# Jalur menuju Lauca Agent

Lauca Agent adalah **model Lauca yang sama** dengan kemampuan tambahan: merencanakan langkah,
memanggil alat (terminal, file system, test runner, dev tools), membaca hasilnya, dan
memperbaiki langkah berikutnya. Kemampuan ini dilatih ke dalam bobot, bukan ditulis sebagai
aturan atau script. Program pembungkus (harness) hanya menjalankan alat yang diminta model dan
mengembalikan hasilnya.

Agent baru dikerjakan di **F8**, setelah Lauca 300M lolos gerbang kode, pengetahuan, dan bahasa.
Sebelum itu yang disiapkan hanya format dan token.

## Format (rencana)

Token spesial sudah ada di tokenizer sejak v0.3 (ID 12-15):

```
<|user|>Test di tests/test_api.py gagal, tolong perbaiki.<|end|>
<|assistant|><|think|>Lihat dulu pesan error test-nya.<|/think|>
<|tool_call|>{"tool": "shell", "cmd": "pytest tests/test_api.py -x -q"}<|end|>
<|tool_result|>FAILED tests/test_api.py::test_create - KeyError: 'id' ...<|end|>
<|assistant|><|think|>Respons tidak punya kunci id. Cek handler create.<|/think|>
<|tool_call|>{"tool": "read_file", "path": "app/api.py"}<|end|>
...
<|assistant|>Penyebabnya ... Sudah diperbaiki di app/api.py, semua test lolos.<|end|>
```

Alat awal (sengaja sedikit): `shell`, `read_file`, `write_file`, `list_dir`, `run_tests`.
Loss SFT hanya dihitung pada giliran asisten (pikiran, panggilan alat, jawaban), tidak pada
`<|tool_result|>`. Pola berpikir-bertindak-mengamati mengikuti
[ReAct](https://arxiv.org/abs/2210.03629).

## Lingkungan (sandbox)

- Container sekali pakai, tanpa jaringan, batas CPU/memori/waktu, file system sementara.
- Setiap tugas = repo kecil + instruksi + test yang menentukan berhasil atau tidak.
- Lingkungan bertingkat:
  1. **Satu file**: perbaiki fungsi sampai test lolos (soal MBPP/APPS yang dirusak sengaja).
  2. **Satu repo kecil**: bug antar beberapa file, konfigurasi, dependensi.
  3. **Sysadmin & DevOps**: konfigurasi server, Dockerfile, CI, perintah Linux, dicek oleh skrip verifikasi.
  4. **Repo nyata**: issue dari proyek open source dengan test, seperti
     [SWE-Gym](https://arxiv.org/abs/2412.21139) (2.438 tugas Python dengan lingkungan yang bisa dijalankan).

## Data tanpa distilasi

1. **Trajektori buatan manusia**: rekaman sesi terminal dan perbaikan bug yang ditulis sendiri
   (puluhan sampai ratusan contoh, Indonesia + Inggris) untuk mengajarkan format.
2. **Rejection sampling di sandbox**: Lauca mencoba tugas berkali-kali; hanya trajektori yang
   membuat test lolos yang disimpan untuk SFT putaran berikutnya (perluasan bagian 10.7 PLAN).
3. **Reinforcement learning dengan hadiah terverifikasi** (nanti, bila komputasi cukup): hadiah =
   test lolos, penalti untuk langkah berlebihan atau perintah berbahaya.

Trajektori yang dibuat model lain (misalnya yang dirilis bersama SWE-Gym) **tidak dipakai**,
karena itu termasuk distilasi. Yang dipakai dari SWE-Gym hanya lingkungan dan test-nya.

## Evaluasi

| Benchmark | Mengukur |
|---|---|
| Lauca-AgentBench (buatan sendiri) | tugas bertingkat 1-3 di atas, dengan test tersembunyi |
| SWE-bench Lite ([arXiv:2310.06770](https://arxiv.org/abs/2310.06770)) | memperbaiki issue nyata di repo Python |
| Terminal-Bench ([arXiv:2601.11868](https://arxiv.org/abs/2601.11868)) | tugas terminal realistis (sysadmin, build, data, keamanan) |

Gerbang agent: tingkat keberhasilan naik di Lauca-AgentBench **dan** metrik model inti (HumanEval,
MBPP, MMLU teknik, golden set) tidak turun dibanding Lauca Instruct.

## Keamanan

- Harness menolak perintah di luar sandbox dan tidak pernah memberi akses ke kredensial.
- Data latih agent memuat contoh menolak perintah destruktif tanpa konfirmasi (`rm -rf /`,
  menghapus database produksi) dan meminta konfirmasi untuk tindakan yang tidak bisa dibatalkan.
- Evaluasi keamanan agent menjadi bagian gerbang rilis.
