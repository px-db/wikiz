---
id: okf:concept:struktur-repositori-framework-laravel
title: Struktur Repositori Framework Laravel PHP dan Rust
type: concept
status: active
confidence: 0.94
tags:
  - laravel
  - php
  - rust
  - struktur-repositori
  - framework
created_at: "2026-12-25T00:00:00Z"
updated_at: "2026-12-25T00:00:00Z"
sources:
  - path: https://github.com/laravel/framework/tree/master
    title: Pohon repositori laravel/framework pada branch master
    credibility: high
  - path: https://github.com/laravel/rust-framework/tree/main
    title: Tautan pohon laravel/rust-framework yang diminta
    credibility: high
  - path: https://github.com/laravel/rust-framework
    title: Repositori Laravel Rust Framework
    credibility: high
  - path: https://github.com/laravel/rust-framework/blob/0.x/README.md
    title: README Laravel Rust Framework pada branch 0.x
    credibility: high
relations:
  - target: okf:concept:kode-sumber-laravel
    type: relates_to
    note: Halaman ini memperinci struktur kode inti framework PHP dan Rust.
  - target: okf:concept:struktur-project-laravel
    type: relates_to
    note: Struktur repositori framework berbeda dari struktur aplikasi Laravel.
  - target: okf:concept:laravel-skeleton
    type: relates_to
    note: Repositori skeleton aplikasi memakai framework sebagai dependensi.
---

## Ringkasan

Halaman ini membandingkan susunan kode inti pada dua repositori: Laravel Framework berbasis PHP (`laravel/framework`) dan Laravel Rust Framework (`laravel/rust-framework`). Keduanya merupakan repositori implementasi framework, bukan skeleton aplikasi produk.

Struktur Laravel PHP yang diringkas di sini mengikuti pohon branch `master` pada tautan yang diberikan. Tautan `laravel/rust-framework/tree/main` tidak dapat dibaca pada pemeriksaan ini; GitHub menampilkan repositori Rust pada branch `0.x`. Karena itu, uraian Rust di bawah memakai struktur `0.x` yang tersedia. Periksa branch aktif sebelum mengandalkan nama atau isi folder karena repositori terus berubah.


## Peta Struktur Tingkat Atas PHP

### `laravel/framework` — PHP

```text
laravel/framework/
├── .github/             # otomasi CI, templat kontribusi, dan konfigurasi GitHub
├── bin/                 # skrip bantu pengembangan dan pemeliharaan
├── config/              # konfigurasi untuk pengembangan/pengujian framework
├── config-stubs/        # templat konfigurasi yang dapat diterbitkan ke aplikasi
├── src/
│   └── Illuminate/      # kode inti framework, dikelompokkan menurut namespace
├── tests/               # pengujian unit dan integrasi perilaku framework
├── types/               # deklarasi tipe untuk IDE dan analisis statis
└── composer.json        # metadata paket, dependensi, autoload, dan skrip Composer
```

`src/Illuminate/` merupakan pusat implementasi paket. Nama direktori mengikuti namespace PHP; misalnya komponen database berada pada kelompok namespace `Illuminate\Database`. Aplikasi konsumen biasanya menerima paket ini melalui Composer di `vendor/laravel/framework/` dan menaruh kode domainnya sendiri di direktori aplikasi seperti `app/`.

### Rincian `src/Illuminate/`

Folder `Illuminate/` dipecah menurut komponen dan tanggung jawab framework. Peta berikut mencantumkan direktori yang dibahas pada branch Laravel yang dirujuk; daftar dapat berubah pada branch atau versi lain.

```text
src/Illuminate/
├── Auth/             # autentikasi, guard, dan penyedia pengguna
├── Broadcasting/     # broadcasting event ke koneksi real-time
├── Bus/              # dispatch command/job
├── Cache/            # store cache dan repository
├── Collections/      # koleksi dan operasi atas kumpulan data
├── Concurrency/      # menjalankan tugas secara konkuren
├── Conditionable/    # perilaku kondisional yang dapat dipakai ulang
├── Config/           # akses dan pengelolaan konfigurasi
├── Console/          # aplikasi Artisan dan command
├── Container/        # service container dan resolusi dependensi
├── Contracts/        # kontrak/interface lintas komponen
├── Cookie/           # pembuatan dan pengelolaan cookie HTTP
├── Database/         # koneksi, query builder, Eloquent, dan migration
├── Encryption/       # enkripsi dan dekripsi data
├── Events/           # event dan listener
├── Filesystem/       # abstraksi filesystem dan storage
├── Foundation/       # integrasi inti aplikasi Laravel
├── Hashing/          # hashing kata sandi dan data
├── Http/             # request, response, middleware, dan kernel HTTP
├── Image/            # abstraksi pemrosesan gambar
├── JsonSchema/       # dukungan schema JSON
├── Log/              # logging
├── Macroable/        # dukungan penambahan macro pada kelas
├── Mail/             # pengiriman dan penyusunan email
├── Notifications/    # notifikasi lintas kanal
├── Pagination/       # paginasi hasil data
├── Pipeline/         # pemrosesan berantai melalui tahapan
├── Process/          # menjalankan proses eksternal
├── Queue/            # antrean dan worker
├── Redis/            # integrasi Redis
├── Reflection/       # utilitas introspeksi/reflection
├── Routing/          # route, dispatcher, dan route middleware
├── Session/          # sesi pengguna
├── Support/          # utilitas bersama dan facade pendukung
├── Testing/          # alat bantu pengujian aplikasi/framework
├── Translation/      # penerjemahan dan pengelolaan bahasa
├── Validation/       # validasi data
└── View/             # render view dan integrasi Blade
```

Pembagian ini adalah pemetaan namespace, bukan satu folder untuk setiap fitur aplikasi. Beberapa kemampuan tersusun lintas namespace: misalnya kontrak berada di `Contracts/`, implementasinya di komponen seperti `Database/` atau `Queue/`, dan integrasi aplikasi dapat berada di `Foundation/`. Saat mencari perilaku, telusuri kontrak, implementasi, dan tesnya; jangan menganggap nama folder saja menjelaskan keseluruhan alur.

## Peran Bagian Repositori Rust

### `laravel/rust-framework` — Rust

```text
laravel/rust-framework/
├── .cargo/                  # pengaturan Cargo untuk workspace
├── .github/workflows/       # otomasi build, pemeriksaan, dan CI
├── crates/                  # crate implementasi yang membagi kemampuan framework
├── docs/                    # panduan penggunaan dan pengembangan framework
├── macros/                  # crate makro prosedural untuk sintaks dan registrasi
├── resources/views/         # templat bawaan untuk kemampuan tampilan
├── scripts/                 # skrip pemeliharaan dan pengembangan
├── src/                     # crate facade/root dan API publik framework
├── tests/                   # pengujian integrasi lintas-komponen
├── Cargo.toml               # workspace, crate, fitur, dan dependensi
├── Cargo.lock               # versi dependensi yang dikunci
├── CHANGELOG.md             # catatan perubahan versi
└── UPGRADE.md               # panduan penyesuaian saat meningkatkan versi
```

Di Laravel Rust, aplikasi konsumennya berada pada repositori skeleton `laravel/rust`; framework inti dipakai melalui crate Cargo `laravel-rust`. Struktur ini berbeda dari Laravel PHP yang memakai paket Composer `laravel/framework`.

### Rincian `src/` dan crate Rust

Pada repositori framework Rust, `src/` di akar adalah sumber untuk crate facade/utama yang dipublikasikan sebagai `laravel-rust` (nama library yang diimpor aplikasi adalah `laravel`). Folder ini menjadi pintu API publik: ia merangkai dan mengekspos API dari crate implementasi di `crates/`, sehingga aplikasi umumnya memakai `laravel::...` alih-alih bergantung langsung pada setiap crate internal.

```text
laravel/rust-framework/
├── src/                         # crate facade/root: API publik dan ekspor modul
│   ├── auth/                    # API autentikasi
│   ├── cache/                   # API cache
│   ├── container/               # API container dan resolusi layanan
│   ├── crypt/                   # API kriptografi/enkripsi
│   ├── db/                      # API basis data
│   ├── feature/                 # API fitur framework
│   ├── foundation/              # API fondasi aplikasi
│   ├── http/                    # API HTTP
│   ├── lang/                    # API lokalisasi dan bahasa
│   ├── model/                   # API model
│   ├── session/                 # API sesi
│   ├── testing/                 # dukungan pengujian
│   ├── tests/                   # pengujian yang berada di crate root
│   ├── validation/              # API validasi
│   ├── ai.rs                    # API integrasi AI
│   ├── broadcast.rs             # API broadcasting
│   ├── config.rs                # API konfigurasi
│   ├── console.rs               # API command-line
│   ├── context.rs               # konteks eksekusi aplikasi
│   ├── cookie.rs                # API cookie
│   ├── embed.rs                 # dukungan penyematan resource
│   ├── errors.rs                # tipe dan penanganan error
│   ├── event.rs                 # API event
│   ├── hash.rs                  # API hashing
│   ├── head.rs                  # API metadata/header dokumen
│   ├── http.rs                  # modul HTTP tingkat facade
│   ├── inertia.rs               # integrasi Inertia
│   ├── lang.rs                  # modul bahasa tingkat facade
│   ├── lib.rs                   # titik masuk library dan ekspor modul
│   ├── lottery.rs               # pemilihan probabilistik/lotre
│   ├── mail.rs                  # API email
│   ├── notification.rs          # API notifikasi
│   ├── numeric.rs               # utilitas numerik
│   ├── pagination.rs            # API paginasi
│   ├── prelude.rs               # ekspor umum untuk pemakai crate
│   ├── process.rs               # API proses eksternal
│   ├── queue.rs                 # API antrean
│   ├── rate_limit.rs            # pembatasan laju permintaan
│   ├── redis.rs                 # API Redis
│   ├── reverb.rs                # integrasi real-time/Reverb
│   ├── routing.rs               # API routing
│   ├── schedule.rs              # penjadwalan tugas
│   ├── search.rs                # API pencarian
│   ├── slack.rs                 # integrasi Slack
│   ├── sms.rs                   # integrasi SMS
│   ├── storage.rs               # API penyimpanan berkas
│   ├── str.rs                   # utilitas string
│   ├── stream.rs                # API streaming
│   ├── task.rs                  # API tugas konkuren/asinkron
│   ├── testing.rs               # utilitas pengujian tingkat facade
│   ├── time.rs                  # utilitas waktu
│   ├── url.rs                   # utilitas URL
│   ├── view.rs                  # API tampilan/template
│   └── workflow.rs              # API workflow
├── crates/
│   ├── core/src/                # fondasi aplikasi, konteks, konfigurasi, layanan
│   ├── http/src/                # HTTP, routing, middleware, dan respons
│   ├── database/src/            # koneksi, query, model, dan migration
│   ├── cache/src/               # abstraksi serta driver cache
│   ├── queue/src/               # antrean dan pemrosesan job
│   ├── events/src/              # event dan mekanisme dispatch
│   ├── console/src/             # command-line dan command aplikasi
│   ├── client/src/              # klien HTTP
│   ├── notifications/src/       # notifikasi
│   ├── schedule/src/            # penjadwalan tugas
│   ├── workflow/src/            # workflow tahan lama
│   ├── redis/src/               # integrasi Redis
│   ├── reverb/src/              # komunikasi real-time/broadcasting
│   ├── search/src/              # kemampuan pencarian
│   └── feature/src/             # dukungan fitur framework
└── macros/                      # crate makro prosedural pendamping
```

Direktori dan berkas di `src/` adalah lapisan facade yang mengelompokkan API berdasarkan domain dan meneruskannya ke crate implementasi terkait. Beberapa domain memiliki bentuk direktori sekaligus berkas modul (misalnya `http/` dan `http.rs`): direktori menampung submodul, sedangkan berkas menjadi deklarasi atau titik ekspor modul pada crate root. `lib.rs` menjadi titik awal untuk melihat susunan modul, dan `prelude.rs` mengumpulkan impor yang umum dipakai. Contoh kode implementasi yang lebih dalam dapat berada di `crates/database/src/db/migrations/`; karena itu, jangan menganggap semua implementasi tinggal langsung di `src/` root.

Nama dan jumlah crate atau modul dapat berubah mengikuti versi. `Cargo.toml` root adalah sumber acuan untuk anggota workspace dan dependensi. Makro prosedural berada di `macros/` karena perlu dikompilasi sebagai crate tersendiri, bukan sebagai submodul biasa dari facade.

Jangan samakan `src/` framework dengan `src/` pada skeleton aplikasi. Di skeleton, `src/app.rs`, `src/routes/`, `src/models/`, dan modul sejenis berisi konfigurasi serta kode produk. Di repositori framework, `src/` root dan `crates/*/src/` berisi implementasi kemampuan framework.

## Perbandingan Konsep

| Aspek | Laravel PHP | Laravel Rust |
| --- | --- | --- |
| Bahasa | PHP | Rust |
| Pengelola dependensi | Composer | Cargo |
| Titik pusat kode framework | `src/Illuminate/` | Workspace `crates/` beserta `src/` dan `macros/` |
| Pengujian | `tests/` dengan ekosistem PHPUnit dan alat PHP lainnya | `tests/` dan tes pada crate dengan Cargo/Rust |
| Metadata dan resolusi dependensi | `composer.json`, biasanya bersama `composer.lock` pada aplikasi | `Cargo.toml` dan `Cargo.lock` |
| Aplikasi pemakai | Skeleton PHP `laravel/laravel` | Skeleton Rust `laravel/rust` |
| Lokasi sumber terpasang | Umumnya `vendor/laravel/framework/` | Dikelola registry/cache Cargo dan workspace aplikasi sesuai konfigurasi |

Nama folder yang sama tidak menjamin tugas dan API yang sama. Misalnya, `tests/` ada di keduanya karena sama-sama menjadi tempat pengujian, sedangkan `Illuminate` adalah susunan namespace PHP dan tidak menjadi direktori utama Rust.

## Diagram Hubungan Repo dan Aplikasi

```mermaid
flowchart LR
    PhpAppSkeleton["laravel/laravel\nSkeleton PHP"] --> PhpApp["Aplikasi PHP"]
    PhpApp -->|Composer| PhpFramework["laravel/framework\nsrc/Illuminate"]
    PhpFramework --> PhpTests["tests/ dan konfigurasi framework"]

    RustFramework["laravel/rust-framework\ncrates/, src/, macros/"] -->|Cargo crate laravel-rust| RustApp["Aplikasi Rust"]
    RustAppSkeleton["laravel/rust\nSkeleton Rust"] --> RustApp
    RustFramework --> RustTests["tests/ dan docs/"]
```

## Cara Menelusuri Kode

### Jika menelusuri Laravel PHP

1. Mulai dari `composer.json` untuk melihat paket, autoload, dan batas versi PHP.
2. Cari komponen di `src/Illuminate/` berdasarkan namespace, misalnya `Database`, `Routing`, atau `View`.
3. Cari tes yang berkaitan di `tests/` untuk memahami perilaku yang dijanjikan.
4. Periksa `config-stubs/` bila perubahan menyangkut konfigurasi yang diterbitkan ke aplikasi.
5. Gunakan dokumentasi versi Laravel yang sesuai dengan branch atau tag yang sedang dipelajari.

### Jika menelusuri Laravel Rust

1. Mulai dari `Cargo.toml` untuk memahami workspace, crate, fitur, dan dependensi.
2. Cari implementasi pada `crates/`, `src/`, atau `macros/` sesuai crate yang dituju.
3. Gunakan `docs/` untuk memahami perilaku publik dan cara penggunaan.
4. Ikuti tes di `tests/` atau di dalam crate untuk menemukan contoh pemanggilan API.
5. Bandingkan dengan skeleton `laravel/rust` jika ingin memahami cara aplikasi mengonsumsi framework.

## Hal yang Perlu Diingat

- `laravel/framework` dan `laravel/rust-framework` adalah repositori kode inti framework; `laravel/laravel` dan `laravel/rust` adalah skeleton aplikasi.
- Branch `master`, `main`, atau `0.x` adalah referensi bergerak. Untuk analisis yang dapat direproduksi, catat commit SHA atau tag rilis yang dipakai.
- Versi Rust Laravel masih berada pada jalur `0.x` dalam sumber yang dapat dibaca saat penulisan; perubahan minor dapat memerlukan penyesuaian API.
- Jangan mengedit kode dependency di `vendor/` atau cache Cargo untuk mengubah perilaku produk. Buat perubahan pada aplikasi atau kontribusikan perbaikan ke repositori framework yang tepat.

## Sumber

- [Pohon `laravel/framework` pada branch master](https://github.com/laravel/framework/tree/master)
- [Pohon `laravel/rust-framework` yang diminta pada branch main](https://github.com/laravel/rust-framework/tree/main)
- [Repositori Laravel Rust Framework](https://github.com/laravel/rust-framework)
- [README Laravel Rust Framework pada branch 0.x](https://github.com/laravel/rust-framework/blob/0.x/README.md)
- [Panduan paket Laravel Rust pada branch 0.x](https://github.com/laravel/rust-framework/blob/0.x/docs/packages.md)
- [Contoh struktur crate database Laravel Rust](https://github.com/laravel/rust-framework/blob/0.x/crates/database/src/db/migrations/schema_dump.rs)
- [[laravel/source-code|Kode Sumber Laravel: Skeleton dan Framework PHP/Rust]]
- [[laravel/struktur-project|Struktur Proyek Laravel]]
