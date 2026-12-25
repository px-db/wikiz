---
id: okf:concept:kode-sumber-laravel
title: Kode Sumber Laravel: Aplikasi dan Framework
type: concept
status: active
confidence: 0.96
tags:
  - laravel
  - php
  - source-code
  - framework
  - github
created_at: "2026-12-25T00:00:00Z"
updated_at: "2026-12-25T00:00:00Z"
sources:
  - path: https://github.com/laravel/framework
    title: Repositori resmi laravel/framework
    credibility: high
  - path: https://github.com/laravel/laravel
    title: Repositori aplikasi kerangka laravel/laravel
    credibility: high
  - path: https://github.com/laravel/rust
    title: Laravel Rust
    credibility: high
  - path: https://laravel.com/docs/12.x/structure
    title: Struktur Direktori Laravel 12.x
    credibility: high
relations:
  - target: okf:concept:laravel
    type: relates_to
    note: Laravel terdiri atas framework dan aplikasi yang memakainya.
  - target: okf:concept:struktur-project-laravel
    type: relates_to
    note: Struktur proyek aplikasi berbeda tujuan dari kode sumber framework.
  - target: okf:concept:arsitektur-laravel
    type: relates_to
    note: Framework menyediakan komponen yang menjalankan arsitektur aplikasi.
---

## Ringkasan

Istilah “proyek Laravel” biasanya berarti aplikasi yang dibuat dengan Laravel. Istilah “framework Laravel di GitHub” dapat berarti kode inti framework pada repositori `laravel/framework`. Keduanya berhubungan, tetapi memiliki tujuan dan susunan kode berbeda.

Repositori [`laravel/laravel`](https://github.com/laravel/laravel) adalah kerangka awal aplikasi (*application skeleton*) yang menjadi dasar saat membuat proyek. Repositori [`laravel/framework`](https://github.com/laravel/framework) memuat implementasi komponen inti Laravel. Aplikasi memasang framework sebagai dependensi Composer; pengembang aplikasi umumnya menulis fitur di kode aplikasi, bukan mengubah kode paket framework.

Repositori [`laravel/rust`](https://github.com/laravel/rust) adalah proyek berbeda: sebuah framework web *full-stack* yang ditulis untuk ekosistem Rust. Nama “Laravel” menghubungkannya dengan ekosistem dan pendekatan produk Laravel, tetapi repositori ini bukan versi Rust dari paket PHP `laravel/framework` dan bukan skeleton untuk aplikasi PHP. README repositori mencantumkan routing, validasi, ORM, migrasi, antrean, pekerjaan konkuren, workflow tahan-gagal, serta integrasi frontend React atau Vue melalui Inertia sebagai kemampuan yang dituju.

## Perbandingan Singkat

| Aspek | Aplikasi PHP (`laravel/laravel`) | Framework PHP (`laravel/framework`) | Laravel Rust (`laravel/rust`) |
| --- | --- | --- | --- |
| Tujuan | Kerangka awal untuk aplikasi web atau API tertentu. | Komponen inti yang digunakan banyak aplikasi Laravel PHP. | Framework web *full-stack* dalam ekosistem Rust. |
| Bahasa dan pengelola paket | PHP dan Composer. | PHP dan Composer. | Rust dan Cargo. |
| Isi utama | `app/`, `routes/`, `resources/`, `database/`, `config/`, `public/`, serta berkas konfigurasi proyek. | Implementasi paket framework, terutama kode di `src/Illuminate/`, bersama pengujian dan berkas pengembangan paket. | `src/`, `tests/`, `Cargo.toml`, `build.rs`, serta aset dan konfigurasi proyek. |
| Cara menggunakan | Dibuat sebagai dasar lalu dikembangkan menjadi aplikasi produk. | Dipasang oleh aplikasi PHP sebagai dependensi Composer. | Digunakan untuk membangun aplikasi Rust dengan crate dan toolchain Rust. `Cargo.toml` repositorinya mencantumkan `laravel-rust` sebagai dependensi. |
| Hasil | Kode produk aplikasi PHP. | Paket komponen framework PHP. | Framework dan aplikasi contoh/skeleton Rust yang dikelola dalam repositori tersebut. |

Repositori `laravel/laravel` sendiri adalah templat untuk memulai aplikasi. Setelah aplikasi dibuat, folder lokalnya menjadi proyek milik pengembang dan dapat berkembang terpisah dari repositori skeleton tersebut. Susunan repositori dapat berubah seiring versi Laravel.

## Hubungan Keduanya

```mermaid
flowchart LR
    Skeleton["laravel/laravel\nKerangka awal aplikasi"] -->|membuat dasar| Project["Proyek aplikasi\napp/, routes/, resources/..."]
    Project -->|mendeklarasikan dependensi| Composer["Composer\ncomposer.json dan composer.lock"]
    Composer -->|memasang paket| Framework["laravel/framework\nKode inti Laravel"]
    Project -->|memakai layanan dan API| Framework
    Framework --> Components["Routing, container, HTTP,\nEloquent, queue, dan lainnya"]
    Components --> Project
    RustRepo["laravel/rust\nFramework web Rust"] --> Cargo["Cargo.toml\ncrate laravel-rust"]
    Cargo --> RustApp["Aplikasi Rust"]
```

Diagram tersebut memisahkan jalur proyek PHP dan Rust. `laravel/laravel` memberi susunan awal aplikasi PHP, sedangkan `laravel/framework` menjadi dependensi inti yang dipasang melalui Composer. `laravel/rust` berada pada jalur Rust yang memakai Cargo dan crate `laravel-rust`; ia tidak masuk ke dependency graph Composer aplikasi PHP hanya karena memakai nama Laravel. Pada instalasi Composer, kode framework PHP umumnya berada di `vendor/laravel/framework/`.

## Gambaran Lokasi Kode

### `laravel/laravel` dan kode aplikasi

Repositori [`laravel/laravel`](https://github.com/laravel/laravel) adalah *application skeleton*: kerangka awal yang dipakai untuk membuat aplikasi Laravel baru. Isinya memberi susunan dan berkas awal seperti `app/`, `bootstrap/`, `config/`, `routes/`, `resources/`, `database/`, `public/`, serta `artisan`. Repositori ini bukan kode inti framework.

Saat aplikasi dibuat dari skeleton tersebut, berkas awalnya menjadi dasar proyek lokal. Pengembang kemudian menambahkan fitur, model domain, controller, rute, tampilan, dan migrasi sesuai kebutuhan. Proyek aplikasi yang telah berkembang merupakan kode produk tersendiri; ia tidak harus terus mengikuti perubahan pada repositori skeleton secara otomatis. `composer.json` proyek mencantumkan `laravel/framework` sebagai dependensi yang menyediakan kemampuan inti Laravel.

Dengan kata lain, `laravel/laravel` menjawab “bagaimana aplikasi baru dimulai?”, sedangkan `laravel/framework` menjawab “komponen inti apa yang dipakai aplikasi saat berjalan?”.

- `routes/` menyatakan URL atau jalur perintah aplikasi.
- `app/Http/Controllers/` menangani permintaan HTTP pada tingkat aplikasi.
- `app/Models/` menampung model Eloquent milik domain aplikasi.
- `resources/views/` berisi tampilan Blade, sedangkan API dapat membentuk JSON.
- `database/migrations/` dan `database/seeders/` mendefinisikan skema serta data awal aplikasi.
- `tests/` menguji perilaku aplikasi.

### Di framework

Repositori `laravel/framework` berisi implementasi kemampuan yang dapat dipakai lintas proyek, bukan model dan controller khusus produk pengguna. Repositori tersebut menyediakan kode sumber, konfigurasi paket, tipe, dan rangkaian pengujian framework. Aplikasi menggunakan API yang disediakan paket melalui autoload Composer.

### Di Laravel Rust

Repositori [`laravel/rust`](https://github.com/laravel/rust) memiliki susunan proyek Rust. `Cargo.toml` mendefinisikan paket aplikasi dan dependensinya, sedangkan `src/` menampung kode Rust. Pada manifest yang terlihat di repositori, paket bernama `laravel-rust-skeleton` menggunakan crate `laravel-rust` dan mengaktifkan fitur seperti dukungan PostgreSQL, Redis, dan SQS. Artinya, saat mempelajari sumbernya, gunakan toolchain Cargo/Rust dan dokumentasi Laravel Rust; instruksi Composer dan jalur `vendor/laravel/framework/` berlaku untuk aplikasi Laravel PHP.

Repositori berada pada jalur versi `0.x` saat dirujuk. Periksa README dan dokumentasi repo sebelum memulai proyek karena cakupan, API, dan tingkat kesiapan dapat berkembang.

## Bagaimana Aplikasi Memakai Framework

1. Proyek memiliki metadata dependensi di `composer.json` dan versi terpasang yang direkam oleh `composer.lock`.
2. Composer mengambil `laravel/framework` beserta dependensinya ke direktori `vendor/`.
3. Titik masuk aplikasi memuat autoloader Composer dan bootstrap aplikasi.
4. Kode di `routes/` dan `app/` memanggil kemampuan framework, misalnya routing, validasi, Eloquent, dan pembentukan respons.
5. Framework menjalankan komponen bersama; aplikasi menentukan aturan domain dan hasil yang khusus untuk produknya.

## Perumpamaan

Framework dapat dibayangkan sebagai perkakas dan mekanisme dasar sebuah bengkel. Proyek aplikasi adalah barang tertentu yang dirakit menggunakan perkakas tersebut. `laravel/laravel` menyediakan pola meja kerja awal agar aplikasi baru cepat dibentuk; `laravel/framework` menyediakan mekanisme yang dipakai saat aplikasi berjalan.

## Kapan Membuka Repositori yang Mana?

- Untuk membangun situs, API, atau panel tertentu, kerjakan repositori aplikasi dan dokumentasi Laravel.
- Untuk melihat bagaimana fitur inti dibuat, telusuri `laravel/framework` dan pengujiannya.
- Untuk membangun aplikasi Rust dengan framework Laravel Rust, mulai dari [`laravel/rust`](https://github.com/laravel/rust) dan ikuti dokumentasi serta instruksi Cargo yang disediakan repositori.
- Untuk melaporkan atau mengirim perbaikan pada framework, ikuti panduan kontribusi repositori framework dan buat perubahan yang relevan di repositori itu.
- Jangan memperbaiki masalah aplikasi dengan menyunting berkas di `vendor/`; perubahan tersebut dapat hilang saat Composer memasang ulang dependensi. Jika masalah berasal dari framework, telusuri versi paket, reproduksi minimal, dan proses kontribusi framework.

## Hubungan dengan Halaman Lain

- [[laravel/laravel|Laravel]] menjelaskan framework beserta kemampuan utamanya.
- [[laravel/struktur-project|Struktur Proyek Laravel]] menjelaskan folder aplikasi yang umum.
- [[laravel/arsitektur-laravel|Arsitektur Laravel]] menjelaskan alur permintaan dan hubungan antarkomponen.

## Sumber

- [Repositori kode inti Laravel (`laravel/framework`)](https://github.com/laravel/framework)
- [Repositori skeleton aplikasi Laravel (`laravel/laravel`)](https://github.com/laravel/laravel)
- [Repositori Laravel Rust (`laravel/rust`)](https://github.com/laravel/rust)
- [README Laravel Rust](https://github.com/laravel/rust/blob/0.x/README.md)
- [Manifest Cargo Laravel Rust](https://github.com/laravel/rust/blob/0.x/Cargo.toml)
- [Dokumentasi struktur direktori Laravel 12.x](https://laravel.com/docs/12.x/structure)
