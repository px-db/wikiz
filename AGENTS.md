# AGENTS.md — Pedoman Agen AI Pemelihara Wikiz

Dokumen ini adalah panduan operasional wajib bagi setiap agen LLM (misalnya Claude Code, Cursor, Codex, atau pipeline `wikiz`) yang membaca atau memelihara basis pengetahuan **Wikiz**.

## 1. Aturan Bahasa Wajib

- **Seluruh konten wiki** di dalam `knowledge/wiki/` (`index.md`, `log.md`, `concepts/`, `guides/`, `syntheses/`), ringkasan, perbandingan, dan dokumentasi agen **WAJIB ditulis dalam Bahasa Indonesia** yang baku, teknis, namun mudah dipahami.
- Istilah teknis yang tidak memiliki padanan mapan boleh dipertahankan dalam bahasa Inggris dengan cetak miring atau konteks jelas (misalnya *frontmatter*, *pipeline*, *backlink*).
- **Pengidentifikasi kode dan skema tetap dalam bahasa Inggris**, termasuk kunci YAML/JSON (`id`, `title`, `type`, `status`, `confidence`, `tags`, `created_at`, `updated_at`, `sources`, `relations`), perintah CLI, serta jalur berkas.

## 2. Arsitektur Tiga Lapisan

1. **Lapisan Sumber Mentah (`knowledge/raw/`) — TIDAK BOLEH DIUBAH (*Immutable*)**
   - Berisi dokumen sumber asli: artikel, transkrip, catatan lapangan, potongan kode, atau data awal.
   - Agen **DILARANG** menyunting, menghapus, atau menulis ulang berkas apa pun di dalam `knowledge/raw/`.
2. **Lapisan Wiki Terkompilasi (`knowledge/wiki/`) — Dipelihara LLM**
   - Berisi halaman Markdown atomik yang saling tertaut menggunakan `[[wikilinks]]` (contoh: `[[konsep/open-knowledge-format|Open Knowledge Format]]` atau `[[open-knowledge-format]]`).
   - Direktori khusus:
     - `knowledge/wiki/index.md` — Peta topik utama, daftar seluruh halaman beserta ringkasan satu baris.
     - `knowledge/wiki/log.md` — Catatan kronologis *append-only* setiap operasi `ingest`, `query` (sintesis), `sync-okf`, dan `lint`.
     - `knowledge/wiki/concepts/` — Halaman konsep, entitas, sistem, atau tokoh.
     - `knowledge/wiki/guides/` — Panduan praktis, *playbook*, dan alur kerja.
     - `knowledge/wiki/syntheses/` — Halaman sintesis atau perbandingan hasil `query` yang bernilai jangka panjang.
3. **Lapisan Terstruktur OKF (`knowledge/okf/`) — Grafik Pengetahuan & Kontrak Skema**
   - `entities/` — Representasi terstruktur YAML/JSON untuk setiap entitas.
   - `relations/` — Daftar sisi graf (*graph edges*) antar-entitas.
   - `schemas/` — Berkas JSON Schema untuk memvalidasi *frontmatter* wiki maupun objek OKF.

## 3. Kontrak Frontmatter OKF

Setiap berkas konten di `knowledge/wiki/` (selain `index.md` dan `log.md`) wajib memiliki blok *YAML frontmatter* dengan kolom berikut:

```yaml
---
id: okf:concept:contoh-konsep
title: Contoh Konsep
type: concept            # concept | entity | guide | synthesis | system | person
status: active           # draft | active | verified | disputed | deprecated
confidence: 0.85         # angka desimal 0.0 - 1.0
tags:
  - arsitektur
  - pengetahuan
created_at: "2026-12-04T10:00:00Z"
updated_at: "2026-12-04T10:00:00Z"
sources:
  - path: raw/catatan-awal.md
    title: Catatan Awal
    credibility: high    # low | medium | high
relations:
  - target: okf:concept:konsep-lain
    type: relates_to     # relates_to | depends_on | part_of | contradicts | implements | extends
    note: Keterangan singkat relasi
---
```

Jika ditemukan klaim yang saling bertentangan antar-sumber, tandai halaman atau bagian terkait dengan `status: disputed`, jelaskan kedua sudut pandang beserta sumbernya, dan catat di `knowledge/wiki/log.md`.

## 4. Tiga Alur Kerja Inti

### A. `ingest` (Penyerapan Sumber Baru)
1. Baca berkas baru atau yang berubah di `knowledge/raw/` tanpa memodifikasinya.
2. Ekstrak entitas, konsep inti, relasi, dan klaim penting.
3. Periksa halaman yang sudah ada di `knowledge/wiki/` melalui `knowledge/wiki/index.md` agar tidak terjadi duplikasi konsep.
4. Buat halaman baru atau perbarui halaman yang relevan di `knowledge/wiki/` dalam Bahasa Indonesia lengkap dengan *frontmatter* OKF dan `[[wikilinks]]`.
5. Sinkronkan entitas dan relasi ke `knowledge/okf/` (`wikiz sync-okf`).
6. Perbarui `knowledge/wiki/index.md` (`wikiz build-index`) dan tambahkan entri baru ke `knowledge/wiki/log.md`.

### B. `query` (Tanya-Jawab & Sintesis)
1. Mulai pencarian dengan membaca `knowledge/wiki/index.md` dan melakukan pencarian hibrida (kata kunci + relasi entitas OKF).
2. Baca halaman wiki yang relevan serta telusuri relasi terkait.
3. Jawab pertanyaan pengguna dalam Bahasa Indonesia dengan menyertakan rujukan halaman `[[wikilinks]]` dan sumber `raw/`.
4. Jika sintesis atau perbandingan tersebut bernilai untuk disimpan jangka panjang, simpan sebagai halaman baru di `knowledge/wiki/syntheses/` (dengan `type: synthesis`), perbarui `index.md`, dan catat di `log.md`.

### C. `lint` (Audit Kesehatan Pengetahuan)
Jalankan secara berkala atau sebelum *commit* Git untuk mendeteksi:
1. Ketidaksesuaian skema *frontmatter* OKF (kolom wajib, tipe data, rentang `confidence`).
2. Tautan `[[wikilinks]]` rusak yang tidak mengarah ke halaman valid.
3. Halaman yatim (*orphan pages*) yang tidak memiliki tautan masuk maupun relasi OKF.
4. Halaman berstatus `disputed` atau berkas mentah di `raw/` yang belum di-`ingest`.
5. Kandidat penggabungan (*merge*) untuk halaman dengan judul atau *tag* yang sangat mirip.
