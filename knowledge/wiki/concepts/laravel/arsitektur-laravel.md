---
id: okf:concept:arsitektur-laravel
title: Arsitektur Laravel
type: concept
status: active
confidence: 0.92
tags:
  - laravel
  - php
  - arsitektur
  - web-development
created_at: "2026-12-25T00:00:00Z"
updated_at: "2026-12-25T00:00:00Z"
sources:
  - path: https://laravel.com/docs/12.x/lifecycle
    title: Siklus Permintaan Laravel 12.x
    credibility: high
  - path: https://laravel.com/docs/12.x/structure
    title: Struktur Direktori Laravel 12.x
    credibility: high
relations:
  - target: okf:concept:laravel
    type: part_of
    note: Halaman ini menguraikan arsitektur framework Laravel.
---

## Ringkasan

Arsitektur Laravel mengatur bagaimana aplikasi PHP menerima permintaan, memilih penangan, menjalankan aturan aplikasi, berinteraksi dengan layanan dan basis data, lalu mengirim respons. Framework menyediakan alur dan komponen umum; pengembang tetap menentukan batas domain serta cara mengatur kode aplikasi.

Halaman ini melengkapi pengenalan [[laravel/laravel|Laravel]] dengan fokus pada alur runtime dan tanggung jawab komponen.

## Diagram Arsitektur Permintaan

```mermaid
flowchart TD
    Client[Klien: peramban atau aplikasi] --> WebServer[Server web]
    WebServer --> Entry[public/index.php]
    Entry --> Bootstrap[Bootstrap aplikasi dan service provider]
    Bootstrap --> Router[Router: routes/web.php atau routes/api.php]
    Router --> Middleware[Middleware: sesi, CSRF, autentikasi, pembatasan laju]
    Middleware --> Controller[Controller atau closure]
    Controller --> Validation[Validasi dan otorisasi]
    Validation --> AppService[Layanan dan aturan aplikasi]
    AppService --> Model[Eloquent model atau query builder]
    Model --> Database[(Basis data)]
    Database --> Model
    Model --> AppService
    AppService --> Controller
    Controller --> Response[Respons: Blade, JSON, redirect, atau berkas]
    Response --> Middleware
    Middleware --> Client
```

Diagram menunjukkan alur konseptual. Rincian yang dilewati dapat berbeda menurut versi Laravel, konfigurasi aplikasi, serta jenis respons.

## Tanggung Jawab Komponen

### Titik Masuk dan Bootstrap

Untuk permintaan HTTP, `public/index.php` menjadi titik masuk web. Aplikasi dimuat melalui bootstrap, konfigurasi dibaca, dan penyedia layanan (*service providers*) menyiapkan binding maupun integrasi yang diperlukan. Pada skeleton aplikasi Laravel modern, pengaturan awal seperti pendaftaran rute dan middleware dilakukan melalui `bootstrap/app.php`.

### Router dan Middleware

Router memilih rute berdasarkan metode HTTP dan URI. Berkas `routes/web.php` lazim digunakan untuk halaman web dengan middleware web; rute API dapat disiapkan sesuai kebutuhan aplikasi. Middleware menjalankan pemeriksaan lintas-potong sebelum atau sesudah penangan utama, seperti sesi, CSRF, autentikasi, dan pembatasan laju. Middleware tidak menggantikan otorisasi terhadap objek atau aturan bisnis.

### Controller, Validasi, dan Layanan

Controller menjadi batas antara permintaan HTTP dan pekerjaan aplikasi. Controller menerima data yang telah diproses framework, memicu validasi dan pemeriksaan hak akses, lalu mengoordinasikan operasi domain. Untuk menjaga controller tetap mudah dipahami, aturan bisnis yang dipakai berulang dapat ditempatkan pada kelas layanan atau objek domain yang sesuai.

Validasi memastikan bentuk dan batas masukan, sedangkan otorisasi menentukan apakah aktor boleh melakukan tindakan. Keduanya menjawab pertanyaan yang berbeda dan perlu diterapkan sesuai konteks.

### Akses Data

Model Eloquent merepresentasikan entitas dan relasi data melalui pola *Active Record*. Query builder menyediakan penyusunan kueri yang lebih langsung, dan SQL dapat dipakai ketika diperlukan. Migration menyimpan evolusi skema sebagai kode. Operasi yang melibatkan beberapa perubahan terkait sebaiknya memakai transaksi agar data tidak tertinggal dalam keadaan setengah selesai.

### Pembentukan Respons

Penangan dapat mengembalikan tampilan Blade, JSON, pengalihan, atau respons lain. Respons bergerak kembali melewati middleware yang relevan sebelum dikirim kepada klien. Aplikasi API biasanya mengembalikan JSON, sementara aplikasi web tradisional dapat merender HTML di server.

## Siklus Eksekusi Ringkas

1. Server web meneruskan permintaan ke titik masuk Laravel.
2. Bootstrap menyiapkan aplikasi dan layanan yang terdaftar.
3. Router menemukan rute, lalu middleware memeriksa permintaan.
4. Controller atau penangan menjalankan validasi, otorisasi, dan aturan aplikasi.
5. Komponen aplikasi membaca atau mengubah data melalui Eloquent, query builder, atau layanan lain.
6. Laravel membentuk respons dan mengirimkannya kembali melalui middleware ke klien.

## Peta Berkas Umum

| Lokasi | Tanggung jawab umum |
| --- | --- |
| `app/Http/Controllers/` | Controller untuk permintaan HTTP |
| `app/Http/Middleware/` | Middleware buatan aplikasi |
| `app/Models/` | Model Eloquent |
| `app/Providers/` | Penyedia layanan aplikasi |
| `bootstrap/app.php` | Konfigurasi bootstrap aplikasi dan integrasi HTTP |
| `config/` | Konfigurasi framework dan aplikasi |
| `database/migrations/` | Perubahan skema basis data |
| `resources/views/` | Templat Blade |
| `routes/` | Definisi rute aplikasi |

Struktur aktual bisa bertambah atau berbeda berdasarkan versi, starter kit, dan perintah Artisan yang telah dijalankan.

## Relasi dengan Konsep Lain

- [[laravel/laravel|Laravel]] menjelaskan framework dan komponen utamanya secara umum.
- [[laravel/lifecycle|Siklus Hidup Permintaan Laravel]] menjabarkan urutan bootstrap hingga respons; rujukan primer tersedia di [dokumentasi resmi](https://laravel.com/docs/12.x/lifecycle).
- [Struktur Direktori Laravel](https://laravel.com/docs/12.x/structure) merinci tujuan direktori aplikasi.
- [Routing](https://laravel.com/docs/12.x/routing) dan [Middleware](https://laravel.com/docs/12.x/middleware) menjelaskan lapisan penerimaan permintaan.
- [Eloquent ORM](https://laravel.com/docs/12.x/eloquent) menjelaskan akses data berbasis model.
