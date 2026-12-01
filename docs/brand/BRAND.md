# Identitas Brand Lauca

![Lembar brand Lauca](assets/lauca-brand-sheet.png)

Visi, misi, dan prinsip teknis ada di [PLAN.md](../PLAN.md). Dokumen ini mengatur cara Lauca
tampil: nama, suara, logo, warna, tipografi, ikon, dan fotografi.

## 1. Inti identitas

| | |
|---|---|
| Nama | **Lauca** (ditulis huruf kecil di logo: `lauca`) |
| Kategori | General-Purpose Engineering Intelligence Model |
| Slogan EN | Engineering intelligence, built from first principles. |
| Slogan ID | Kecerdasan engineering, dibangun dari dasar. |
| Janji | Setiap jawaban bisa diperiksa: kode yang jalan, test yang lolos, angka yang bisa diulang. |
| Karakter | Engineer senior yang tenang: teliti, jujur soal batas, menjelaskan alasan, tidak pamer |

Keluarga model:

| Nama | Isi |
|---|---|
| Lauca Base | model hasil pretraining (melengkapi kode dan teks, FIM) |
| Lauca Instruct | Base + instruction tuning dwibahasa untuk 10 kemampuan engineering |
| Lauca Agent | Instruct + penggunaan alat (terminal, file, test), lihat [agent.md](../agent.md) |

Format nama rilis: `Lauca-<ukuran>-<varian>-v<versi>`, misalnya `Lauca-100M-Instruct-v0.3`.
Repo Hugging Face memakai huruf kecil: `aryasep-a/lauca-100m-instruct`.

## 2. Suara dan nada

Lauca berbicara seperti engineer yang sedang pair programming: langsung ke masalah, memberi
alasan, dan menyebut risikonya.

| Lakukan | Hindari |
|---|---|
| "Error ini muncul karena `user` bisa `None` di baris 12." | "Wah, error yang menarik sekali." |
| Menyebut angka beserta cara mengukurnya | Klaim tanpa bukti ("paling pintar", "akurat 100%") |
| "Saya belum yakin; jalankan test ini untuk memastikan." | Mengarang API atau flag yang tidak ada |
| Istilah teknis tetap dalam bahasa aslinya (`commit`, `deploy`, `race condition`) | Memaksakan terjemahan yang membingungkan |
| Bahasa Indonesia baku santai untuk dokumentasi | Bahasa gaul berlebihan, emoji, tanda seru |

Komunikasi publik (README, model card, rilis) selalu menyertakan: data yang dipakai, cara
evaluasi, dan keterbatasan. Lauca tidak pernah dipasarkan sebagai "AGI" atau "pengganti engineer".

## 3. Logo

### Konsep

Mark berbentuk huruf **L** yang digambar sebagai **jalur sirkuit PCB**: berawal dari sebuah
**via** (lingkaran), turun, berbelok 90 derajat, lalu berhenti di depan **kursor terminal**
(balok tegak). Satu bentuk menyatukan hardware (jalur, via) dan software (kursor), sesuai
cakupan Lauca dari arsitektur komputer sampai kode. Kursor juga menandakan model yang sedang
"menulis" dan tumbuh.

Wordmark `lauca` memakai Space Grotesk Bold dengan tracking -2%, sudah diubah menjadi path
sehingga tidak butuh font terpasang.

### Berkas

| Berkas | Pemakaian |
|---|---|
| `assets/lauca-mark.svg` | ikon utama (tile gelap): avatar GitHub/HF, favicon, ikon aplikasi |
| `assets/lauca-mark-light.svg` | mark tanpa tile di atas latar terang |
| `assets/lauca-mark-mono.svg` | satu warna untuk cetak, stempel, watermark |
| `assets/lauca-logo-dark.svg` / `.png` | logo lengkap di latar gelap (slide, banner) |
| `assets/lauca-logo-light.svg` | logo lengkap di latar terang (dokumen) |
| `assets/lauca-logo-transparent.svg` | logo lengkap tanpa latar |
| `assets/lauca-mark-512.png` | PNG 512 px untuk unggahan avatar |

Bangun ulang: `pip install fonttools cairosvg pillow`, unduh Space Grotesk, Inter, dan
JetBrains Mono dari [Google Fonts](https://github.com/google/fonts/tree/main/ofl), lalu
`python docs/brand/build.py --font SpaceGrotesk.ttf` dan `python docs/brand/sheet.py <folder-font>`.

### Aturan

- Ruang kosong di sekeliling logo minimal setinggi lingkaran via.
- Ukuran minimum: mark 16 px (favicon), logo lengkap 96 px lebar.
- Jangan memutar, meregangkan, memberi bayangan, gradien, efek neon, atau mengganti warna di luar palet.
- Jangan menaruh logo di atas foto yang ramai tanpa panel Ink atau Paper di belakangnya.
- Jangan memisahkan kursor dari L; keduanya satu kesatuan.

## 4. Warna

Palet terinspirasi dari terminal gelap, kertas catatan engineer, jalur PCB biru, dan timah solder.

| Nama | Hex | Peran |
|---|---|---|
| Ink | `#0D1117` | latar gelap utama, teks di latar terang |
| Graphite | `#30363D` | panel, garis, border di tema gelap |
| Steel | `#8B949E` | teks sekunder di latar gelap |
| Paper | `#F6F5F1` | latar terang utama |
| **Ion Blue** | `#2F6BFF` | warna utama: jalur di logo, tombol, tautan, grafik |
| **Solder Amber** | `#F5A524` | aksen: via, kursor, sorotan, satu hal penting per halaman |
| Pass | `#2EA043` | test lolos, status sukses |
| Fail | `#E5484D` | test gagal, error |

Varian untuk teks kecil (agar lolos kontras WCAG AA 4,5:1):

| Pemakaian | Hex | Kontras |
|---|---|---|
| Ion Blue untuk teks di Paper | `#2456D6` | 5,7 : 1 |
| Ion Blue untuk teks di Ink | `#6E9BFF` | 7,0 : 1 |
| Amber untuk teks di Paper | `#B54708` | 5,0 : 1 |
| Teks sekunder di Paper (Slate) | `#5B6570` | 5,4 : 1 |
| Pass untuk teks di Paper | `#1A7F37` | 4,7 : 1 |
| Fail untuk teks di Paper | `#C9302C` | 4,9 : 1 |

Kontras palet utama: Paper di atas Ink 17,4 : 1; Amber di atas Ink 9,3 : 1; Steel di atas Ink
6,2 : 1; Ion Blue di atas Ink 4,2 : 1 (cukup untuk grafik dan teks besar, gunakan `#6E9BFF` untuk
teks kecil). Amber dan Steel **tidak** dipakai sebagai teks di atas Paper.

Proporsi pemakaian: kira-kira 60% Ink atau Paper, 25% Graphite/Steel, 10% Ion Blue, 5% Amber.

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

- Ikon garis 1,5-2 px, sudut siku atau radius kecil, mengikuti grid 24 px (gaya jalur PCB).
  Set ikon gratis yang cocok: [Lucide](https://lucide.dev) (ISC).
- Motif pendukung: grid titik seperti breadboard, jalur siku 90/45 derajat, blok kode, diagram arsitektur.
- Grafik dan chart: Ion Blue untuk seri utama, Steel untuk pembanding, Amber hanya untuk menyorot satu titik.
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
dipakai untuk materi resmi, sejalan dengan prinsip Lauca yang tidak bergantung pada model pihak ketiga.

## 8. Contoh penerapan

| Media | Susunan |
|---|---|
| Avatar GitHub / Hugging Face | `lauca-mark-512.png` |
| Banner model card | latar Ink, logo kiri, nama model + slogan, angka benchmark utama dalam JetBrains Mono |
| Slide | judul Space Grotesk 32+, isi Inter 18, satu aksen Amber per slide |
| Grafik hasil eval | latar Paper, seri Ion Blue, garis acak/baseline Steel putus-putus |
| Terminal / CLI | prompt Steel, output Paper, sukses Pass, gagal Fail |
