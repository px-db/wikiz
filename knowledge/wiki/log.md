# Log Kronologis Wikiz

> Catatan kronologis *append-only* untuk seluruh operasi `ingest`, `query`, `sync-okf`, dan `lint`.

## [2026-12-26T00:00:00Z] QUERY — Menambahkan glosarium istilah Transformer (satu istilah satu berkas Markdown)
- Membuat `concepts/Transformer Architecture and LLM/appendices/glossary/index.md` dan 45 berkas istilah Transformer dan LLM (dari `activation-function.md` hingga `vocabulary.md`) lengkap dengan frontmatter OKF dan `[[wikilinks]]`.
- Memperbarui tautan navigasi pada `concepts/Transformer Architecture and LLM/appendices/index.md` dan `toc.md`.

## [2026-12-25T00:00:00Z] QUERY — Mengubah ringkasan struktur Laravel PHP menjadi tree
- Mengganti tabel peran bagian repositori PHP pada `concepts/laravel/structure-repo-framework.md` dengan peta `tree` beranotasi.

## [2026-12-25T00:00:00Z] QUERY — Melengkapi modul facade Laravel Rust
- Memperluas tree `src/` pada `concepts/laravel/structure-repo-framework.md` dengan direktori domain dan berkas modul facade yang diberikan pengguna.
- Menjelaskan hubungan modul facade pada `src/` dengan implementasi yang tersebar di crate workspace.

## [2026-12-25T00:00:00Z] QUERY — Melengkapi daftar direktori Illuminate
- Melengkapi tree `src/Illuminate/` di `concepts/laravel/structure-repo-framework.md` dengan direktori komponen yang belum tercantum, mengikuti daftar yang diberikan pengguna.

## [2026-12-25T00:00:00Z] QUERY — Mengubah ringkasan struktur Laravel Rust menjadi tree
- Mengganti tabel peran bagian repositori Rust pada `concepts/laravel/structure-repo-framework.md` dengan peta `tree` beranotasi agar seirama dengan bagian struktur PHP.

## [2026-12-25T00:00:00Z] QUERY — Merinci struktur direktori sumber framework Laravel
- Memperluas `concepts/laravel/structure-repo-framework.md` dengan peta namespace `src/Illuminate/` untuk PHP serta peran crate dan `src/` pada framework Rust.
- Menambahkan contoh pemisahan kode framework dengan `src/` milik skeleton aplikasi dan rujukan dokumentasi/pohon kode crate Rust.

## [2026-12-25T00:00:00Z] QUERY — Menyusun materi struktur repositori framework Laravel
- Membuat `concepts/laravel/structure-repo-framework.md` dengan peta folder, perbandingan, panduan penelusuran kode, serta diagram Mermaid untuk repositori framework PHP dan Rust.
- Mencatat bahwa pohon `main` Rust tidak tersedia pada pemeriksaan ini; deskripsi Rust mengikuti daftar repositori yang dapat dibaca pada branch `0.x`.

## [2026-12-25T00:00:00Z] QUERY — Memperjelas peran laravel/rust-framework
- Memperbarui `concepts/laravel/source-code.md` agar membedakan `laravel/rust` sebagai skeleton aplikasi Rust dan `laravel/rust-framework` sebagai kode inti framework.
- Memperbarui tabel, diagram, sumber, dan ringkasan indeks wiki.

## [2026-12-25T00:00:00Z] QUERY — Menambahkan istilah Illuminate ke glosarium Laravel
- Membuat `concepts/laravel/glossary/illuminate.md` untuk menjelaskan namespace dan kelompok paket komponen Illuminate.
- Menambahkan tautan istilah pada indeks glosarium.

## [2026-12-25T00:00:00Z] QUERY — Menyusun workflow kerja Laravel
- Mengisi `concepts/laravel/workflow.md` dengan alur pengembangan fitur dari analisis kebutuhan sampai deployment dan observabilitas.
- Menambahkan diagram Mermaid, daftar periksa fitur, dan entri indeks dengan rujukan dokumentasi Laravel 13.x.

## [2026-12-25T00:00:00Z] QUERY — Menyusun panduan instalasi Laravel
- Membuat `concepts/laravel/installation.md` untuk instalasi Laravel 13.x, dengan langkah Windows/PowerShell, prasyarat, pembuatan proyek, konfigurasi basis data, dan pemecahan masalah.
- Menambahkan diagram alur dan tautan ke indeks wiki; rujukan utama menggunakan dokumentasi resmi Laravel 13.x.

## [2026-12-25T00:00:00Z] QUERY — Menambahkan pembahasan repositori Laravel Rust
- Memperluas `concepts/laravel/source-code.md` dengan posisi `laravel/rust`, perbandingan PHP dan Rust, serta jalur dependency Cargo.
- Menambahkan rujukan ke README dan manifest Cargo repositori Laravel Rust.

## [2026-12-25T00:00:00Z] QUERY — Membuat templat PRD aplikasi Laravel
- Mengisi `concepts/laravel/PRD.md` dengan templat PRD generik, kebutuhan produk, kriteria penerimaan, nonfungsional, dan pemetaan awal ke fasilitas Laravel.
- Menambahkan halaman ke indeks wiki; bagian domain produk tetap berupa isian agar dapat disesuaikan dengan aplikasi yang direncanakan.

## [2026-12-25T00:00:00Z] QUERY — Menambahkan istilah Dependensi Composer ke glosarium
- Membuat `concepts/laravel/glossary/dependensi-composer.md` untuk menjelaskan deklarasi paket, `composer.lock`, dan direktori `vendor/`.
- Menambahkan tautan di indeks glosarium dan menghubungkan istilah dari halaman Skeleton.

## [2026-12-25T00:00:00Z] QUERY — Menambahkan definisi Skeleton pada glosarium Laravel
- Membuat `concepts/laravel/glossary/skeleton.md` dengan definisi application skeleton dan pembedaan repositori `laravel/laravel` dari framework inti.
- Menambahkan tautan istilah pada indeks glosarium.

## [2026-12-25T00:00:00Z] QUERY — Memperjelas peran repositori laravel/laravel
- Menambahkan penjelasan bahwa `laravel/laravel` adalah application skeleton untuk memulai aplikasi dan membedakannya dari paket inti `laravel/framework`.

## [2026-12-25T00:00:00Z] QUERY — Menambahkan tautan kode sumber GitHub pada padanan istilah Laravel
- Menambah kolom kode sumber pada 30 istilah dan menautkan implementasi Laravel Framework 12.x atau skeleton aplikasi bila relevan.
- Mencatat repositori framework dan skeleton Laravel sebagai sumber halaman.

## [2026-12-25T00:00:00Z] QUERY — Menyusun padanan istilah Laravel
- Membuat `concepts/laravel/fiture-equivalent.md` yang memetakan istilah Laravel ke konsep umum dan contoh serupa di ekosistem lain.
- Menambahkan tabel perbandingan, diagram Mermaid, rujukan dokumentasi resmi, serta entri indeks wiki.

## [2026-12-25T00:00:00Z] QUERY — Menormalkan glosarium Laravel ke halaman OKF atomik
- Mengubah `concepts/laravel/glossary/index.md` menjadi indeks navigasi ber-frontmatter OKF.
- Memisahkan 84 istilah menjadi halaman Markdown individual dengan frontmatter, sumber, dan relasi OKF.

## [2026-12-25T00:00:00Z] QUERY — Membuat glosarium istilah Laravel
- Membuat `concepts/laravel/glossary/index.md` berisi istilah Laravel yang dikelompokkan alfabetis dan tabel istilah yang sering tertukar.
- Menambahkan glosarium ke indeks wiki; definisi dirujukkan ke dokumentasi resmi Laravel 12.x.

## [2026-12-25T00:00:00Z] QUERY — Menyusun materi siklus hidup permintaan Laravel
- Membuat `concepts/laravel/lifecycle.md` dengan tahapan HTTP, diagram Mermaid, jalur pengecualian, dan panduan penelusuran.
- Menambahkan halaman ke indeks wiki dengan rujukan dokumentasi resmi Laravel 12.x.

## [2026-12-25T00:00:00Z] QUERY — Membandingkan proyek Laravel dan framework di GitHub
- Membuat `concepts/laravel/source-code.md` untuk membedakan skeleton aplikasi `laravel/laravel` dari kode inti paket `laravel/framework`.
- Menambahkan tabel perbandingan, diagram Mermaid, panduan lokasi kode, dan rujukan repositori resmi ke indeks wiki.

## [2026-12-25T00:00:00Z] QUERY — Menyusun materi struktur proyek Laravel
- Membuat `concepts/laravel/struktur-project.md` dengan peta direktori, uraian tanggung jawab, panduan penelusuran, dan dua diagram Mermaid.
- Menambahkan halaman ke indeks wiki; rujukan utama menggunakan dokumentasi resmi Laravel 12.x.

## [2026-12-25T00:00:00Z] QUERY — Menyusun materi arsitektur Laravel
- Melengkapi `concepts/laravel/arsitektur-laravel.md` dengan uraian komponen, diagram Mermaid, dan tautan ke halaman serta dokumentasi terkait.
- Menambahkan halaman arsitektur Laravel ke indeks wiki.
## [2026-12-25T00:00:00Z] QUERY — Menyusun materi pengantar Laravel
- Membuat concepts/laravel/laravel.md dalam Bahasa Indonesia dengan ringkasan, siklus permintaan, komponen inti, dan praktik pengembangan.
- Memperbarui knowledge/wiki/index.md; rujukan utama menggunakan dokumentasi resmi Laravel 12.x.


## [2026-12-04T13:00:00Z] INIT â€” Inisialisasi Basis Pengetahuan Wikiz
- Menambahkan 2 sumber mentah awal ke `knowledge/raw/` (`okf-overview.md`, `karpathy-llm-wiki.md`).
- Mengompilasi 4 halaman wiki awal dalam Bahasa Indonesia:
  - `concepts/open-knowledge-format.md`
  - `concepts/llm-wiki.md`
  - `guides/alur-kerja-wikiz.md`
  - `syntheses/perbandingan-llm-wiki-dan-rag.md`
- Membangun `knowledge/wiki/index.md` dan menyinkronkan lapisan `knowledge/okf/`.


## [2026-12-04T14:48:00Z] INGEST â€” Penyerapan 4 Makalah arXiv (Transformer, Transformer Explainer, LittleBit, LittleBit-2)
- Sumber diproses dari `knowledge/raw/` (tanpa modifikasi berkas mentah):
  - `raw/arXiv-1706.03762v7/` (*Attention Is All You Need*)
  - `raw/arXiv-2408.04619v2/` (*Transformer Explainer*)
  - `raw/arXiv-2506.13771v5/` (*LittleBit*)
  - `raw/arXiv-2603.00042v2/` (*LittleBit-2*)
- Halaman wiki baru dalam Bahasa Indonesia:
  - `concepts/arsitektur-transformer.md`
  - `concepts/mekanisme-self-attention.md`
  - `concepts/transformer-explainer.md`
  - `concepts/kuantisasi-sub-1-bit.md`
  - `concepts/littlebit.md`
  - `concepts/littlebit-2.md`
  - `syntheses/evolusi-transformer-ke-kuantisasi-sub-1-bit.md`
- Menyinkronkan 11 entitas dan graf relasi OKF ke `knowledge/okf/`, membangun ulang `knowledge/wiki/index.md`, dan memverifikasi dengan `wikiz lint --strict`.

## [2026-12-12T11:14:00Z] LINT â€” Memperbaiki jalur sumber setelah pemindahan folder
- Memperbarui `sources.path` pada halaman Transformer, Self-Attention, Transformer Explainer, LittleBit, LittleBit-2, Kuantisasi Sub-1-Bit, dan sintesis terkait agar menunjuk ke `raw/papers/`.
- Memverifikasi perubahan dengan `wikiz lint`; seluruh peringatan `MISSING_RAW_SOURCE` telah hilang.

## [2026-12-13T04:44:38Z] INGEST â€” Penyerapan 7 sumber mentah
- Sumber diproses: raw/papers/arXiv-2104.09864v5/License.txt, raw/papers/arXiv-2104.09864v5/README.md, raw/papers/arXiv-2305.16264v5/00README.json, raw/papers/arXiv-2307.09288v2/README.md, raw/papers/arXiv-2408.04619v2/00README.json, raw/papers/arXiv-2506.13771v5/00README.json, raw/papers/arXiv-2603.00042v2/00README.json
- Halaman baru: concepts/license.md, concepts/description.md, concepts/00readme.md
- Halaman diperbarui: concepts/description.md, concepts/00readme.md

## [2026-12-13] STRUKTUR â€” Memecah daftar isi Transformer dan LLM menjadi halaman bertopik
- Membuat halaman topik berdasarkan penomoran dalam `concepts/Transformer Architecture and LLM/toc.md`.
- Menata direktori dan nama berkas dengan huruf kecil serta tanda hubung, tanpa nomor pada nama.
- Menambahkan `index.md` bernomor pada direktori utama, setiap bagian, bab, dan subbab bertingkat.

## [2026-12-19] STRUKTUR â€” Menambahkan daftar isi dan indeks OKF pada pohon Transformer dan LLM
- Membuat `toc.md` untuk setiap direktori dan subdirektori di `concepts/Transformer Architecture and LLM`, dengan nomor urut pada daftar pembahasan.
- Menyeragamkan `index.md` di tiap direktori sebagai peta navigasi berisi tautan relatif ke direktori anak dan halaman konsep langsung, mengikuti pola indeks OKF.
- Urutan halaman yang telah tersedia pada indeks lama dipertahankan; direktori lain mengikuti urutan nama berkas.

# Directory Update Log

## 2026-12-20
* **Creation**: Membuat konsep [Implementasi Transformer Sederhana Menggunakan PyTorch](concepts/Transformer Architecture and LLM/transformer-architecture/complete-transformer-architecture/implementasi-transformer-sederhana-menggunakan-pytorch.md) beserta kode pendamping [transformer.py](concepts/Transformer Architecture and LLM/appendices/script/transformer.py).
