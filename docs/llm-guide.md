# Panduan Operasional LLM untuk Wikiz

Panduan ini menjelaskan cara agen LLM berinteraksi dengan *prompt* di `knowledge/prompts/` dan perintah CLI `wikiz`.

## 1. Siklus Ingest (`wikiz ingest`)

1. Agen memeriksa berkas baru di `knowledge/raw/` yang belum tercatat di `.ingest-state.json` (atau belum dirujuk oleh `sources` halaman wiki).
2. Agen menggunakan templat `knowledge/prompts/ingest.md` untuk mengekstrak:
   - Ringkasan dalam Bahasa Indonesia.
   - Daftar entitas/konsep kandidat lengkap dengan `type`, `tags`, dan `confidence`.
   - Relasi antar-konsep (`relates_to`, `implements`, `depends_on`, `contradicts`, dll.).
3. Jika konsep sudah ada, agen menggabungkan informasi baru (*reconcile*) menggunakan `knowledge/prompts/reconcile.md` tanpa menghapus riwayat sumber lama.
4. Sistem memperbarui `knowledge/okf/`, membangun ulang `knowledge/wiki/index.md`, dan mencatat ringkasan operasi ke `knowledge/wiki/log.md`.

## 2. Siklus Query (`wikiz query`)

1. Kueri pengguna dipetakan ke kata kunci dan entitas di `knowledge/okf/entities/`.
2. Penelusuran hibrida mengambil halaman wiki dengan skor leksikal tertinggi lalu memperluas konteks lewat graf relasi OKF dan `[[wikilinks]]`.
3. LLM menyusun jawaban berbahasa Indonesia berdasarkan templat `knowledge/prompts/query.md`.
4. Jika opsi `--save-synthesis` diaktifkan, jawaban disimpan ke `knowledge/wiki/syntheses/` dengan `type: synthesis` agar menjadi pengetahuan permanen.

## 3. Siklus Lint (`wikiz lint`)

1. Validasi setiap *frontmatter* halaman wiki terhadap `knowledge/okf/schemas/wiki-frontmatter.schema.json`.
2. Validasi seluruh entitas & relasi di `knowledge/okf/` terhadap skema JSON masing-masing.
3. Deteksi `[[wikilinks]]` yang putus, halaman yatim (*orphan pages*), klaim `disputed`, sumber `raw/` yang belum di-`ingest`, serta kandidat penggabungan halaman yang mirip.
