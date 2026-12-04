# Panduan Penulisan Konten Wiki

Dokumen ini menetapkan standar penulisan seluruh berkas di dalam `knowledge/wiki/`.

## 1. Bahasa dan Gaya Penulisan

- Gunakan **Bahasa Indonesia** yang jelas, ringkas, dan informatif.
- Setiap halaman harus berfokus pada **satu konsep, entitas, panduan, atau sintesis** (*atomic note*).
- Hindari penyalinan mentah satu dokumen secara utuh dari `knowledge/raw/`. Sarikan intisarinya, hubungkan dengan konsep lain, dan cantumkan rujukan sumber.

## 2. Konvensi Nama Berkas dan ID

- Gunakan huruf kecil dengan tanda hubung (*kebab-case*) untuk nama berkas Markdown, misalnya `open-knowledge-format.md`.
- Format `id` mengikuti pola `okf:<tipe>:<slug>`, contoh:
  - `okf:concept:open-knowledge-format`
  - `okf:guide:alur-ingest-harian`
  - `okf:synthesis:perbandingan-okf-dan-rag`

## 3. Penautan Internal (`[[wikilinks]]`)

- Gunakan sintaks `[[slug]]` atau `[[slug|Teks Tampilan]]` untuk menautkan ke halaman lain di `knowledge/wiki/`.
- Pastikan setiap target `[[wikilinks]]` mengarah ke `slug` (nama berkas tanpa `.md`) atau `id` halaman yang benar-benar ada.
- Periksa kembali tautan dengan menjalankan `wikiz lint`.

## 4. Nilai Status dan Kepercayaan (`confidence`)

| `status` | Arti |
| :--- | :--- |
| `draft` | Draf awal hasil ekstraksi otomatis yang belum ditinjau. |
| `active` | Konsep aktif yang tervalidasi oleh minimal satu sumber tepercaya. |
| `verified` | Sudah diverifikasi manusia atau lintas sumber konsisten. |
| `disputed` | Terdapat kontradiksi antar-sumber yang perlu rekonsiliasi. |
| `deprecated` | Informasi usang dan digantikan oleh halaman lain. |

Rentang `confidence` berada pada `0.0` hingga `1.0`:
- `0.80 - 1.00`: Didukung langsung oleh sumber primer atau dokumentasi resmi.
- `0.50 - 0.79`: Sintesis atau interpretasi dari sumber sekunder/catatan.
- `< 0.50`: Hipotesis awal atau klaim berstatus `disputed`.
