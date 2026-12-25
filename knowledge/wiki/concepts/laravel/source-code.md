---
id: okf:concept:kode-sumber-laravel
title: Kode Sumber Laravel: Skeleton dan Framework PHP/Rust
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
    title: Skeleton aplikasi Laravel Rust
    credibility: high
  - path: https://github.com/laravel/rust-framework
    title: Kode inti Laravel Rust Framework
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

Ekosistem Laravel Rust juga membagi skeleton aplikasi dan kode inti ke dua repositori. [`laravel/rust`](https://github.com/laravel/rust) adalah repositori aplikasi awal/skeleton Rust, sedangkan [`laravel/rust-framework`](https://github.com/laravel/rust-framework) memuat kode inti framework Laravel for Rust. README `rust-framework` menyebut repositori itu berisi core framework dan mengarahkan pembuat aplikasi ke `laravel/rust`. Framework Rust menyediakan kemampuan seperti routing, validasi, ORM, migrasi, antrean, task konkuren, workflow tahan-gagal, broadcasting, dan integrasi Inertia. Keduanya menggunakan Rust dan Cargo, bukan PHP dan Composer.

## Perbandingan Singkat

| Aspek | Skeleton PHP (`laravel/laravel`) | Framework PHP (`laravel/framework`) | Skeleton Rust (`laravel/rust`) | Framework Rust (`laravel/rust-framework`) |
| --- | --- | --- | --- | --- |
| Tujuan | Kerangka awal untuk aplikasi web atau API PHP. | Komponen inti yang digunakan banyak aplikasi Laravel PHP. | Kerangka awal/contoh aplikasi Laravel for Rust. | Implementasi inti framework web Laravel for Rust. |
| Bahasa dan pengelola paket | PHP dan Composer. | PHP dan Composer. | Rust dan Cargo. | Rust dan Cargo. |
| Isi utama | `app/`, `routes/`, `resources/`, `database/`, `config/`, `public/`, serta berkas konfigurasi proyek. | Implementasi paket framework, terutama kode di `src/Illuminate/`, bersama pengujian dan berkas pengembangan paket. | `src/`, `tests/`, `Cargo.toml`, `build.rs`, serta aset dan konfigurasi aplikasi. | `crates/`, `src/`, `macros/`, `tests/`, dokumentasi, serta manifest Cargo. |
| Cara menggunakan | Dibuat sebagai dasar lalu dikembangkan menjadi aplikasi PHP. | Dipasang oleh aplikasi PHP sebagai dependensi Composer. | Menjadi titik awal untuk membangun aplikasi Rust dan memakai crate `laravel-rust`. | Menyediakan crate dan komponen yang dipakai skeleton maupun aplikasi Laravel Rust. |
| Hasil | Kode produk aplikasi PHP. | Paket komponen framework PHP. | Proyek aplikasi/skeleton Rust. | Kode sumber framework Rust. |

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
    RustSkeleton["laravel/rust\nSkeleton aplikasi Rust"] --> RustApp["Aplikasi Laravel Rust"]
    RustApp -->|mendeklarasikan dependensi| Cargo["Cargo.toml"]
    Cargo -->|memasang crate| RustFramework["laravel/rust-framework\nKode inti framework Rust"]
    RustFramework --> RustComponents["Routing, ORM, migration, queue, broadcasting"]
    RustComponents --> RustApp
```

Diagram tersebut menunjukkan pola serupa pada dua ekosistem dengan toolchain berbeda: skeleton memulai aplikasi, lalu aplikasi menggunakan framework sebagai dependensi. Pada PHP, dependensi dipasang lewat Composer dan umumnya berada di `vendor/laravel/framework/`. Pada Rust, Cargo mengelola crate yang disediakan Laravel Rust Framework. Keduanya bukan dependency graph yang sama dan paket Rust tidak dipasang sebagai dependensi Composer.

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

Repositori [`laravel/rust`](https://github.com/laravel/rust) adalah tempat memulai atau mempelajari aplikasi Laravel Rust. Manifest `Cargo.toml` pada repositori tersebut mendefinisikan paket skeleton aplikasi dan menggunakan crate `laravel-rust` sebagai dependensi.

Repositori [`laravel/rust-framework`](https://github.com/laravel/rust-framework) adalah kode inti framework tersebut. Isinya mencakup beberapa crate, makro, kode sumber, pengujian, dan dokumentasi. Buka repo ini untuk memahami atau menelusuri implementasi framework; buka `laravel/rust` untuk melihat skeleton aplikasi yang memakainya. Keduanya berada pada jalur versi `0.x` saat dirujuk, sehingga periksa dokumentasi dan instruksi repo untuk perubahan API serta tingkat kesiapan terbaru.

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
- Untuk mempelajari kode inti framework Rust, telusuri [`laravel/rust-framework`](https://github.com/laravel/rust-framework); untuk aplikasi awal, gunakan `laravel/rust`.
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
- [Repositori kode inti Laravel Rust Framework (`laravel/rust-framework`)](https://github.com/laravel/rust-framework)
- [README Laravel Rust Framework](https://github.com/laravel/rust-framework/blob/0.x/README.md)
- [Manifest Cargo Laravel Rust Framework](https://github.com/laravel/rust-framework/blob/0.x/Cargo.toml)
- [Dokumentasi struktur direktori Laravel 12.x](https://laravel.com/docs/12.x/structure)
