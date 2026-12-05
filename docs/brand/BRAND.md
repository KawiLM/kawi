# Identitas Brand Kawi

![Lembar brand Kawi](assets/kawi-brand-sheet.png)

Dokumen ini mengatur cara Kawi
tampil: nama, suara, logo, warna, tipografi, ikon, dan fotografi.

## 1. Inti identitas

| | |
|---|---|
| Nama | **Kawi** (ditulis huruf kecil di logo: `kawi`) |
| Arti nama | Dari *kawi* (bahasa Jawa, KBBI): penyair, pujangga. Lihat §1b. |
| Kategori | General-Purpose Engineering Intelligence Model |
| Slogan EN | **From poet to machine.** |
| Slogan ID | Dari penyair, jadi mesin. |
| Janji | Setiap jawaban bisa diperiksa: kode yang jalan, test yang lolos, angka yang bisa diulang. |
| Karakter | Engineer senior yang tenang: teliti, jujur soal batas, menjelaskan alasan, tidak pamer |

## 1b. Filosofi nama

**Kawi** adalah kata Jawa (masuk KBBI) untuk **penyair, pujangga, pengarang**. Dulu, orang
yang disebut *kawi* adalah orang yang paling mahir memakai bahasa: menyusun kata sampai
enak dibaca, tepat maknanya, dan diingat orang. Kawi juga nama **aksara** dan **bahasa**
tertua Nusantara — akar dari aksara Jawa, Bali, Sunda, sampai Bugis.

Slogannya satu kalimat: **from poet to machine** — dari penyair, jadi mesin. Dulu bahasa
terbaik diolah manusia; sekarang model yang dilatih dari nol belajar mengolahnya sendiri.

Tiga keyakinan di baliknya:

1. **Bahasa adalah teknologi tertua.** Sebelum ada compiler, manusia sudah merumuskan
   pikiran dengan kata supaya bisa dipahami, diulang, dan diperiksa. Kawi menganggap
   menulis dengan presisi sebagai engineering juga.
2. **Ditulis dari nol.** Seorang *kawi* tidak menyalin karya orang lain dan mengaku menulis.
   Kawi dilatih dari fondasi: bobot sendiri, tokenizer sendiri, data berlisensi jelas —
   tanpa distilasi, tanpa bobot pretrained.
3. **Ukur, jangan menebak.** Karya *kawi* diuji pembacaannya; kode Kawi diuji eksekusinya.
   Setiap klaim harus bisa diulang siapa pun, kapan pun.

Logonya, huruf "Ka", dibaca sederhana: huruf pertama dari sebuah bahasa yang ditulis
sendiri dari nol. Nama ini tidak terikat bangsa atau negara tertentu — presisi bahasa milik
semua orang, dan ceritanya (dari penyair ke mesin) bisa dimengerti siapa saja tanpa perlu
tahu sejarah Nusantara.

Keluarga model:

| Nama | Isi |
|---|---|
| Kawi Base | model hasil pretraining (melengkapi kode dan teks, FIM) |
| Kawi Instruct | Base + instruction tuning dwibahasa untuk 10 kemampuan engineering |
| Kawi Agent | Instruct + penggunaan alat (terminal, file, test) |

Format nama rilis: `Kawi-<ukuran>-<varian>-v<versi>`, misalnya `Kawi-100M-Instruct-v0.3`.
Repo Hugging Face memakai huruf kecil: `KawiLM/kawi-100m-instruct`.

## 2. Suara dan nada

Kawi berbicara seperti engineer yang sedang pair programming: langsung ke masalah, memberi
alasan, dan menyebut risikonya.

| Lakukan | Hindari |
|---|---|
| "Error ini muncul karena `user` bisa `None` di baris 12." | "Wah, error yang menarik sekali." |
| Menyebut angka beserta cara mengukurnya | Klaim tanpa bukti ("paling pintar", "akurat 100%") |
| "Saya belum yakin; jalankan test ini untuk memastikan." | Mengarang API atau flag yang tidak ada |
| Istilah teknis tetap dalam bahasa aslinya (`commit`, `deploy`, `race condition`) | Memaksakan terjemahan yang membingungkan |
| Bahasa Indonesia baku santai untuk dokumentasi | Bahasa gaul berlebihan, emoji, tanda seru |

Komunikasi publik (README, model card, rilis) selalu menyertakan: data yang dipakai, cara
evaluasi, dan keterbatasan. Kawi tidak pernah dipasarkan sebagai "AGI" atau "pengganti engineer".

## 3. Logo

### Konsep

Mark berbentuk **huruf "Ka"** — huruf pertama dari nama Kawi, dan simbol sederhana dari
"menulis": satu lengkungan ke atas yang menurun menjadi batang, dengan satu kaki diagonal,
ditemani **satu partikel** kecil di kiri bawah — semacam partikel yang baru
"di-manifestasikan" oleh huruf itu. Bentuknya menyerupai lambda: simbol fungsi, akar dari
autograd Kawi. Mark diletakkan di **tile lumut solid** (#5F6F3E) — membumi, tenang, tanpa gradient.

Wordmark `kawi` memakai Space Grotesk Bold dengan tracking -2%, sudah diubah menjadi path
sehingga tidak butuh font terpasang.

### Berkas

| Berkas | Pemakaian |
|---|---|
| `assets/kawi-mark.svg` | ikon utama (tile lumut): avatar GitHub/HF, favicon, ikon aplikasi |
| `assets/kawi-mark-light.svg` | huruf lumut tanpa tile di atas latar terang |
| `assets/kawi-mark-mono.svg` | satu warna untuk cetak, stempel, watermark |
| `assets/kawi-logo-dark.svg` / `.png` | logo lengkap di latar gelap (slide, banner) |
| `assets/kawi-logo-light.svg` | logo lengkap di latar terang (dokumen) |
| `assets/kawi-logo-transparent.svg` | logo lengkap tanpa latar |
| `assets/kawi-mark-512.png` | PNG 512 px untuk unggahan avatar |

Bangun ulang: `pip install fonttools cairosvg pillow`, unduh Space Grotesk, Inter, dan
JetBrains Mono dari [Google Fonts](https://github.com/google/fonts/tree/main/ofl), lalu
`python docs/brand/build.py --font SpaceGrotesk.ttf` dan `python docs/brand/sheet.py <folder-font>`.

### Aturan

- Ruang kosong di sekeliling logo minimal setinggi partikel.
- Ukuran minimum: mark 16 px (favicon), logo lengkap 96 px lebar.
- Jangan memutar, meregangkan, memberi bayangan, efek neon, atau mengganti warna di luar palet.
- Jangan menaruh logo di atas foto yang ramai tanpa panel Ink atau Paper di belakangnya.
- Jangan memisahkan partikel dari huruf; keduanya satu kesatuan.
- Tile mark selalu solid Lumut; tidak ada gradient di logo.

## 4. Warna

Palet terinspirasi dari terminal gelap, kertas catatan engineer, dan hijau lumut di logo.

| Nama | Hex | Peran |
|---|---|---|
| Ink | `#0D1117` | latar gelap utama, teks di latar terang |
| Graphite | `#30363D` | panel, garis, border di tema gelap |
| Steel | `#8B949E` | teks sekunder di latar gelap |
| Paper | `#F6F5F1` | latar terang utama |
| **Lumut** | `#5F6F3E` | warna utama: tile logo, tombol, tautan, grafik |
| **Tanah** | `#8A6A4F` | aksen sekunder: panel hangat, sorotan sekunder |
| Pass | `#2EA043` | test lolos, status sukses |
| Fail | `#E5484D` | test gagal, error |

Varian untuk teks kecil (agar lolos kontras WCAG AA 4,5:1):

| Pemakaian | Hex | Kontras |
|---|---|---|
| Lumut untuk teks di Paper | `#4A5730` | 5,2 : 1 |
| Lumut untuk teks di Ink | `#A3B57F` | 7,1 : 1 |
| Teks sekunder di Paper (Slate) | `#5B6570` | 5,4 : 1 |
| Pass untuk teks di Paper | `#1A7F37` | 4,7 : 1 |
| Fail untuk teks di Paper | `#C9302C` | 4,9 : 1 |

Kontras palet utama: Paper di atas Ink 17,4 : 1; Steel di atas Ink 6,2 : 1; Lumut di atas Ink
7,1 : 1. Steel **tidak** dipakai sebagai teks di atas Paper.

Proporsi pemakaian: kira-kira 60% Ink atau Paper, 25% Graphite/Steel, 10% Lumut, 5% Tanah.

## 5. Tipografi

Semua font berlisensi SIL Open Font License, gratis untuk komersial.

| Font | Peran | Bobot |
|---|---|---|
| [Space Grotesk](https://github.com/google/fonts/tree/main/ofl/spacegrotesk) | judul, wordmark, angka besar | 500, 700 |
| [Inter](https://github.com/google/fonts/tree/main/ofl/inter) | teks isi, dokumentasi, UI | 400, 600 |
| [JetBrains Mono](https://github.com/google/fonts/tree/main/ofl/jetbrainsmono) | kode, terminal, nama file, hex | 400, 700 |

Skala: 48 / 32 / 24 / 18 / 16 / 14 px, tinggi baris 1,5 untuk isi dan 1,2 untuk judul.
Kode selalu ditulis dengan font mono, tidak pernah dengan font proporsional.

## 6. Ikon dan grafis

- Ikon garis 1,5-2 px, sudut membulat kecil, mengikuti grid 24 px.
  Set ikon gratis yang cocok: [Lucide](https://lucide.dev) (ISC).
- Motif pendukung: partikel/titik, lengkungan huruf, blok kode, diagram arsitektur.
- Grafik dan chart: Lumut untuk seri utama, Steel untuk pembanding, satu warna aksen hanya untuk menyorot satu titik.
- Diagram sistem (server, database, jaringan) digambar sederhana dengan garis, bukan ilustrasi 3D.

## 7. Fotografi

Arah: **dunia engineering yang nyata**. Foto harus terlihat seperti diambil di ruang kerja, lab,
atau data center sungguhan, bukan render futuristik.

Subjek yang dipakai:
- Tangan di atas keyboard, layar terminal atau editor (kode boleh blur, jangan menampilkan kode yang salah).
- Macro PCB, jalur tembaga, solder, chip, osiloskop, breadboard.
- Rak server, kabel jaringan yang rapi, lampu status.
- Engineer Indonesia sedang berdiskusi di depan whiteboard berisi diagram sistem.
- Meja kerja: catatan tulisan tangan, kopi, laptop, papan pengembangan (Arduino, Raspberry Pi).

Perlakuan:
- Nada dingin dan netral (biru keabu-abuan) dengan satu sumber cahaya hangat amber, cocok dengan palet.
- Cahaya alami atau lampu praktis, kontras sedang, depth of field dangkal.
- Komposisi menyisakan ruang negatif untuk judul; bila teks di atas foto, pakai panel Ink 80%.

Yang dihindari:
- Otak bercahaya, robot humanoid, wajah hologram, kode biner melayang, efek "Matrix".
- Stok foto yang dipentaskan (orang tersenyum menunjuk layar kosong).
- Gradien neon ungu-merah muda dan gaya "AI generik" lainnya.

Sumber foto gratis: [Unsplash](https://unsplash.com/license) dan [Pexels](https://www.pexels.com/license/)
(cantumkan kredit fotografer walau tidak wajib), atau foto sendiri. Foto hasil AI generatif tidak
dipakai untuk materi resmi, sejalan dengan prinsip Kawi yang tidak bergantung pada model pihak ketiga.

## 8. Contoh penerapan

| Media | Susunan |
|---|---|
| Avatar GitHub / Hugging Face | `kawi-mark-512.png` |
| Banner model card | latar Ink, logo kiri, nama model + slogan, angka benchmark utama dalam JetBrains Mono |
| Slide | judul Space Grotesk 32+, isi Inter 18, satu aksen Lumut per slide |
| Grafik hasil eval | latar Paper, seri Lumut, garis acak/baseline Steel putus-putus |
| Terminal / CLI | prompt Steel, output Paper, sukses Pass, gagal Fail |
