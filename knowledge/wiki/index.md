# Indeks Basis Pengetahuan Wikiz

> Dokumen ini dikelola otomatis oleh `wikiz build-index`. Seluruh ringkasan ditulis dalam Bahasa Indonesia.

Total halaman terindeks: **14** | Total entitas OKF: **14**

## Konsep (`concepts/`)

- [[laravel/laravel|Laravel]] (`okf:concept:laravel`, status: `active`, confidence: `0.91`) — Kerangka kerja aplikasi web berbasis PHP untuk membangun situs full-stack dan API dengan fasilitas terpadu.
- [[laravel/arsitektur-laravel|Arsitektur Laravel]] (`okf:concept:arsitektur-laravel`, status: `active`, confidence: `0.92`) — Alur permintaan dan tanggung jawab komponen dalam aplikasi Laravel.
- [[laravel/struktur-project|Struktur Proyek Laravel]] (`okf:concept:struktur-project-laravel`, status: `active`, confidence: `0.94`) — Peta direktori Laravel, peran bagian proyek, dan kaitannya dengan alur permintaan.
- [[laravel/source-code|Kode Sumber Laravel: Skeleton dan Framework PHP/Rust]] (`okf:concept:kode-sumber-laravel`, status: `active`, confidence: `0.96`) — Perbandingan skeleton aplikasi dan repositori framework inti Laravel pada ekosistem PHP serta Rust.
- [[laravel/structure-repo-framework|Struktur Repositori Framework Laravel PHP dan Rust]] (`okf:concept:struktur-repositori-framework-laravel`, status: `active`, confidence: `0.94`) — Peta folder dan peran komponen pada repositori inti Laravel PHP dan Laravel Rust.
- [[laravel/lifecycle|Siklus Hidup Permintaan Laravel]] (`okf:concept:siklus-permintaan-laravel`, status: `active`, confidence: `0.96`) — Urutan pemrosesan permintaan HTTP Laravel dari bootstrap, middleware, routing, hingga respons.
- [[laravel/glossary/index|Glosarium Laravel]] (`okf:concept:glosarium-laravel`, status: `active`, confidence: `0.94`) — Definisi istilah umum Laravel, PHP web, routing, basis data, keamanan, dan layanan aplikasi.
- [[laravel/fiture-equivalent|Padanan Istilah Laravel dalam Praktik Pemrograman]] (`okf:concept:padanan-istilah-laravel`, status: `active`, confidence: `0.95`) — Memetakan nama fitur Laravel seperti Eloquent, Blade, dan Artisan ke kategori konsep pemrograman yang lebih umum.
- [[laravel/PRD|Templat PRD Aplikasi Laravel]] (`okf:guide:prd-aplikasi-laravel`, status: `active`, confidence: `0.94`) — Templat kebutuhan produk generik untuk merancang aplikasi berbasis Laravel.
- [[laravel/installation|Instalasi Laravel]] (`okf:guide:instalasi-laravel`, status: `active`, confidence: `0.96`) — Panduan menyiapkan PHP, Composer, Laravel CLI, membuat proyek, mengatur basis data, dan menjalankan aplikasi.
- [[laravel/workflow|Workflow Kerja dengan Laravel]] (`okf:guide:workflow-kerja-laravel`, status: `active`, confidence: `0.95`) — Alur pengembangan fitur Laravel dari memahami kebutuhan hingga pengujian, review, deployment, dan pemantauan.

- [[00readme|00Readme]] (`okf:concept:00readme`, status: `draft`, confidence: `0.75`) â€” Ringkasan sumber raw/papers/arXiv-2305.16264v5/00README.json mengenai 00Readme: {
- [[arsitektur-transformer|Arsitektur Transformer]] (`okf:concept:arsitektur-transformer`, status: `verified`, confidence: `0.97`) â€” Arsitektur Transformer yang diperkenalkan oleh Vaswani dkk. (2017) dalam makalah Attention Is All You Need adalah model transduksi urutan (sequence transduction) yang sepenuhnya...
- [[description|Description:]] (`okf:concept:description`, status: `draft`, confidence: `0.75`) â€” Ringkasan sumber raw/papers/arXiv-2104.09864v5/README.md mengenai Description:: The project hosts an aesthetic and simple LaTeX style suitable for "preprint" publications such a...
- [[kuantisasi-sub-1-bit|Kuantisasi Sub-1-Bit untuk LLM]] (`okf:concept:kuantisasi-sub-1-bit`, status: `verified`, confidence: `0.95`) â€” Kuantisasi Sub-1-Bit adalah teknik kompresi ekstrem pada Large Language Models (LLM) untuk menekan rata-rata bit efektif per bobot (bits per weight / BPW) menjadi kurang dari $1...
- [[license|License]] (`okf:concept:license`, status: `draft`, confidence: `0.75`) â€” Ringkasan sumber raw/papers/arXiv-2104.09864v5/License.txt mengenai License: MIT License
- [[littlebit|LittleBit (Kuantisasi Ultra Rendah-Bit via Faktorisasi Laten)]] (`okf:system:littlebit`, status: `verified`, confidence: `0.96`) â€” LittleBit (Lee dkk., NeurIPS 2025) adalah kerangka kerja kuantisasi sub-1-bit untuk LLM yang mampu mengompresi bobot hingga $0{,}1$ bit per bobot (BPW) melalui faktorisasi matri...
- [[littlebit-2|LittleBit-2 (Penyelarasan Geometri Laten Sub-1-Bit)]] (`okf:system:littlebit-2`, status: `verified`, confidence: `0.96`) â€” LittleBit-2 (Lee & Kim, ICML 2026) adalah kerangka kerja lanjutan dari LittleBit yang mengatasi Latent Geometry Misalignment pada faktor SVD melalui rotasi ortogonal internal (J...
- [[mekanisme-self-attention|Mekanisme Self-Attention]] (`okf:concept:mekanisme-self-attention`, status: `verified`, confidence: `0.96`) â€” Mekanisme Self-Attention memetakan himpunan vektor query ($Q$), key ($K$), dan value ($V$) yang berasal dari urutan yang sama untuk menghitung representasi kontekstual setiap to...
- [[open-knowledge-format|Open Knowledge Format (OKF)]] (`okf:concept:open-knowledge-format`, status: `verified`, confidence: `0.95`) â€” Open Knowledge Format (OKF) adalah spesifikasi terbuka dan ringan berbasis berkas Markdown dengan YAML frontmatter untuk membangun basis pengetahuan yang mudah dibaca oleh manus...
- [[llm-wiki|Pola LLM Wiki (Andrej Karpathy)]] (`okf:concept:llm-wiki`, status: `verified`, confidence: `0.94`) â€” Pola LLM Wiki yang diperkenalkan oleh Andrej Karpathy adalah pendekatan pengelolaan basis pengetahuan di mana agen LLM secara aktif dan inkremental mengompilasi sumber mentah me...
- [[transformer-explainer|Transformer Explainer]] (`okf:system:transformer-explainer`, status: `verified`, confidence: `0.94`) â€” Transformer Explainer (Cho dkk., CHI '26) adalah alat bantu visualisasi interaktif berbasis peramban (web-based) yang menjalankan instansi model GPT-2 secara langsung (live) unt...

## Panduan (`guides/`)

- [[alur-kerja-wikiz|Alur Kerja Wikiz]] (`okf:guide:alur-kerja-wikiz`, status: `active`, confidence: `0.90`) â€” Panduan ini menjelaskan siklus kerja harian untuk memelihara basis pengetahuan Wikiz menggunakan perintah CLI maupun agen AI.

## Sintesis (`syntheses/`)

- [[evolusi-transformer-ke-kuantisasi-sub-1-bit|Evolusi dari Arsitektur Transformer hingga Kuantisasi Sub-1-Bit]] (`okf:synthesis:evolusi-transformer-ke-kuantisasi-sub-1-bit`, status: `active`, confidence: `0.94`) â€” Sintesis ini merangkum benang merah antara empat makalah riset yang tersimpan di knowledge/raw/, mulai dari lahirnya Arsitektur Transformer, upaya demokratisasi pemahamannya lew...
- [[perbandingan-llm-wiki-dan-rag|Perbandingan LLM Wiki dan RAG Tradisional]] (`okf:synthesis:perbandingan-llm-wiki-dan-rag`, status: `active`, confidence: `0.88`) â€” Sintesis ini membandingkan pola LLM Wiki yang diperkaya metadata OKF dengan pendekatan Retrieval-Augmented Generation (RAG) konvensional.

