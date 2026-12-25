---
id: okf:concept:siklus-permintaan-laravel
title: Siklus Hidup Permintaan Laravel
type: concept
status: active
confidence: 0.96
tags:
  - laravel
  - php
  - http
  - lifecycle
  - arsitektur
created_at: "2026-12-25T00:00:00Z"
updated_at: "2026-12-25T00:00:00Z"
sources:
  - path: https://laravel.com/docs/12.x/lifecycle
    title: Siklus Permintaan Laravel 12.x
    credibility: high
  - path: https://laravel.com/docs/12.x/middleware
    title: Middleware Laravel 12.x
    credibility: high
  - path: https://laravel.com/docs/12.x/providers
    title: Service Provider Laravel 12.x
    credibility: high
relations:
  - target: okf:concept:laravel
    type: part_of
    note: Siklus permintaan adalah alur runtime aplikasi Laravel.
  - target: okf:concept:arsitektur-laravel
    type: relates_to
    note: Siklus permintaan memperlihatkan urutan kerja komponen arsitektur.
  - target: okf:concept:struktur-project-laravel
    type: relates_to
    note: Tahapan siklus permintaan menggunakan berkas dan direktori proyek.
---

## Ringkasan

Siklus hidup permintaan (*request lifecycle*) menjelaskan perjalanan permintaan HTTP sejak diterima server web hingga respons dikirim kembali kepada klien. Dalam Laravel, permintaan biasanya masuk melalui `public/index.php`, aplikasi dimuat dari `bootstrap/app.php`, layanan disiapkan, router memilih rute, middleware melakukan pemeriksaan, lalu controller atau penangan menghasilkan respons.

Memahami siklus ini membantu menemukan lokasi kode yang tepat saat menelusuri fitur, mendiagnosis masalah, atau menentukan apakah suatu perilaku termasuk tanggung jawab middleware, controller, layanan aplikasi, atau framework. Uraian ini mengikuti dokumentasi Laravel 12.x; detail bootstrap dan konfigurasi dapat berubah antarversi. Lihat [[laravel/arsitektur-laravel|Arsitektur Laravel]] dan [[laravel/struktur-project|Struktur Proyek Laravel]].

## Diagram Siklus Permintaan HTTP

```mermaid
flowchart TD
    Client[Klien] --> Server[Server web]
    Server --> Entry["public/index.php"]
    Entry --> Autoload["Autoloader Composer"]
    Autoload --> Bootstrap["bootstrap/app.php\nMembuat instance aplikasi"]
    Bootstrap --> Providers["Service provider\nregister lalu boot"]
    Providers --> Kernel["Penangan HTTP aplikasi\nbootstrap dan middleware"]
    Kernel --> GlobalMW["Middleware global"]
    GlobalMW --> Router["Router mencocokkan metode dan URI"]
    Router --> RouteMW["Middleware rute / grup"]
    RouteMW --> Handler["Controller atau closure"]
    Handler --> Logic["Validasi, otorisasi, aturan aplikasi"]
    Logic --> Data["Model, query, atau layanan eksternal"]
    Data --> Response["Respons HTML, JSON, redirect, atau lainnya"]
    Response --> OutMW["Middleware saat respons kembali"]
    OutMW --> Send["Respons dikirim ke klien"]
    Send --> Client
    GlobalMW -. pengecualian .-> Exception["Penanganan pengecualian"]
    Router -. rute tidak ditemukan .-> Exception
    Handler -. kegagalan .-> Exception
    Exception --> Response
```

Diagram ini bersifat konseptual. Laravel menangani detail seperti konversi pengecualian ke respons, sesi, CSRF, dan format respons berdasarkan konfigurasi serta jenis rute.

## Tahapan Utama

### 1. Server meneruskan permintaan ke titik masuk

Server web mengarahkan permintaan aplikasi ke `public/index.php`. Berkas ini memuat autoloader yang dibuat Composer dan mengambil instance aplikasi dari `bootstrap/app.php`. Kode aplikasi tidak perlu menambahkan logika fitur ke titik masuk tersebut.

### 2. Aplikasi melakukan bootstrap

Laravel membuat instance aplikasi dan menyiapkan layanan yang diperlukan untuk menangani permintaan. Proses bootstrap menyiapkan konfigurasi, lingkungan aplikasi, pencatatan log, penanganan kesalahan, serta komponen framework. Pada versi modern, konfigurasi aplikasi dan integrasi HTTP berpusat pada `bootstrap/app.php`.

### 3. Service provider mendaftarkan layanan

Service provider menghubungkan komponen dengan *service container* dan menyiapkannya sebelum digunakan. Metode `register` mendaftarkan binding atau layanan; setelah provider terdaftar, metode `boot` menjalankan konfigurasi yang memerlukan layanan tersebut. Provider aplikasi biasanya berada di `app/Providers/`.

### 4. Middleware memeriksa permintaan

Permintaan melewati middleware global dan middleware yang terkait dengan rute atau grup rute. Middleware dapat menangani sesi, memeriksa mode pemeliharaan, memverifikasi token CSRF, autentikasi, atau pembatasan laju. Middleware dapat menghentikan alur dan mengembalikan respons lebih awal jika pemeriksaan tidak lolos.

### 5. Router memilih rute dan penangan

Router mencocokkan metode HTTP dan URI dengan definisi pada `routes/`. Rute yang cocok diarahkan ke closure atau metode controller. Middleware khusus rute juga dijalankan sebelum penangan utama. Jika tidak ada rute yang cocok, Laravel mengembalikan respons kesalahan yang sesuai.

### 6. Penangan menjalankan pekerjaan aplikasi

Controller atau closure mengoordinasikan pekerjaan untuk permintaan. Di tahap ini aplikasi dapat memvalidasi masukan, mengotorisasi tindakan, menjalankan aturan bisnis, mengakses model Eloquent atau query builder, serta memakai layanan lain. Controller dapat mengembalikan HTML melalui Blade, JSON, redirect, berkas, atau jenis respons lain.

### 7. Respons melewati middleware kembali

Respons dari penangan bergerak keluar melalui lapisan middleware yang relevan. Middleware dapat menambahkan atau menyesuaikan header dan melakukan pekerjaan penutup seperti menyimpan sesi. Setelah itu, aplikasi mengirim isi dan status respons kepada klien.

## Jalur Pengecualian dan Galat

Pengecualian dapat muncul pada berbagai tahap, misalnya saat validasi gagal, pengguna tidak terautentikasi, rute tidak ditemukan, atau layanan data mengalami kegagalan. Laravel menangkap pengecualian melalui mekanisme penanganan kesalahan, mencatatnya sesuai konfigurasi, lalu mengubahnya menjadi respons HTTP yang cocok. Pada produksi, konfigurasi debug perlu dimatikan agar detail internal tidak ditampilkan ke pengguna.

## Siklus Console secara Ringkas

Perintah Artisan tidak mengikuti jalur HTTP. Titik masuk CLI adalah berkas `artisan`; aplikasi dimuat, lalu perintah konsol ditangani melalui jalur console. Perintah dapat didefinisikan sebagai kelas di `app/Console/Commands/` atau, sesuai versi dan konfigurasi, melalui definisi konsol pada `routes/console.php`. Perintah terjadwal dan pekerjaan antrean dapat memanggil layanan aplikasi tanpa permintaan peramban.

## Lokasi Berkas untuk Penelusuran

| Bagian alur | Lokasi yang sering diperiksa |
| --- | --- |
| Titik masuk dan bootstrap | `public/index.php`, `bootstrap/app.php` |
| Provider dan layanan | `app/Providers/`, konfigurasi service provider |
| Rute | `routes/web.php`, `routes/api.php` bila tersedia |
| Middleware | `bootstrap/app.php`, `app/Http/Middleware/` bila digunakan |
| Controller dan request | `app/Http/Controllers/`, `app/Http/Requests/` |
| Model dan skema | `app/Models/`, `database/migrations/` |
| View dan respons | `resources/views/`, resource API, atau kode pembentuk JSON |
| Galat dan log | konfigurasi penanganan pengecualian, `storage/logs/` |

Nama serta keberadaan berkas dapat berbeda tergantung versi Laravel dan cara proyek dibuat.

## Cara Menelusuri Satu Permintaan

1. Temukan metode dan URI pada definisi di `routes/`.
2. Catat middleware yang berlaku untuk rute dan periksa apakah ada yang dapat menghentikan permintaan lebih awal.
3. Buka controller atau closure tujuan, lalu ikuti validasi, otorisasi, dan layanan yang dipanggil.
4. Telusuri akses data ke model, query, atau layanan eksternal.
5. Tentukan bagaimana respons dibuat dan apakah middleware mengubah respons saat kembali.
6. Jika hasilnya berupa galat, periksa log dan penanganan pengecualian sebelum menyimpulkan sumber masalah.

## Bacaan Lanjutan

- [Siklus Permintaan Laravel 12.x](https://laravel.com/docs/12.x/lifecycle)
- [Middleware Laravel 12.x](https://laravel.com/docs/12.x/middleware)
- [Service Provider Laravel 12.x](https://laravel.com/docs/12.x/providers)
- [[laravel/arsitektur-laravel|Arsitektur Laravel]]
- [[laravel/struktur-project|Struktur Proyek Laravel]]
