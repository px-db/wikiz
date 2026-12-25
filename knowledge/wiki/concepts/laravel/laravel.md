---
id: okf:concept:laravel
title: Laravel
type: concept
status: active
confidence: 0.91
tags:
  - php
  - framework
  - web-development
  - backend
created_at: "2026-12-25T00:00:00Z"
updated_at: "2026-12-25T00:00:00Z"
sources:
  - path: https://laravel.com/docs/12.x
    title: Dokumentasi Resmi Laravel 12.x
    credibility: high
relations: []
---

## Ringkasan

**Laravel** adalah kerangka kerja aplikasi web berbasis PHP yang menyediakan pola dan layanan siap pakai untuk membangun aplikasi sisi server, situs *full-stack*, maupun API. Kerangka ini menggabungkan perutean HTTP, validasi, akses basis data, autentikasi, antrean pekerjaan, penyimpanan berkas, dan fitur lain melalui antarmuka yang konsisten.

Laravel cocok ketika tim ingin membangun aplikasi PHP dengan struktur yang jelas dan ekosistem terpadu. Pilihan arsitektur antarmuka dapat berupa Blade yang dirender di server, pendekatan hibrida seperti Inertia, atau Laravel sebagai backend API untuk klien terpisah.

## Siklus Permintaan

Permintaan masuk melalui titik masuk aplikasi, lalu aplikasi dimuat dan dikonfigurasi. *Router* mencocokkan metode HTTP dan URI dengan rute yang terdaftar. Middleware yang terkait dapat memeriksa atau menyaring permintaan, misalnya untuk autentikasi, perlindungan CSRF, atau pembatasan laju. Setelah lolos, rute menjalankan *controller* atau fungsi penangan; aplikasi kemudian membentuk respons yang kembali ke klien.

```text
Klien → public/index.php → bootstrap aplikasi → router → middleware
      → controller/aksi → layanan dan model → respons HTTP → klien
```

## Komponen Utama

### Routing dan Controller

Definisi rute umumnya berada di `routes/web.php` untuk antarmuka web dan, bila diaktifkan, `routes/api.php` untuk API. Rute dapat diberi nama agar URL dan pengalihan dibangun secara konsisten. Controller mengelompokkan penanganan permintaan; validasi masukan dapat dilakukan dengan fasilitas validasi Laravel sebelum data diteruskan ke proses bisnis.

### Middleware

Middleware memeriksa atau mengubah permintaan sebelum mencapai penangan utama, dan dapat memeriksa respons saat respons bergerak kembali. Middleware dapat dipasang pada satu rute atau kelompok rute. Gunakan middleware untuk batas lintas-potong seperti autentikasi dan pembatasan laju, bukan untuk menumpuk seluruh aturan domain aplikasi.

### Eloquent dan Migrasi

Eloquent adalah ORM Laravel dengan pendekatan *Active Record*: model mewakili data dan menyediakan operasi untuk membaca, membuat, memperbarui, serta menghapus rekaman. Relasi model membantu menyatakan hubungan antarentitas. *Migration* mencatat perubahan skema basis data dalam kode sehingga struktur dapat diterapkan secara berulang di berbagai lingkungan. Untuk alur kompleks atau kebutuhan khusus, *query builder* maupun SQL langsung tetap tersedia.

### Blade dan Antarmuka

Blade adalah mesin templat Laravel untuk merender HTML di server. Ia menyediakan tata letak, bagian templat, dan sintaks ekspresi yang terintegrasi dengan data aplikasi. Aplikasi juga dapat memakai frontend JavaScript atau pendekatan hibrida; pilihan ini ditentukan oleh kebutuhan interaksi, distribusi tanggung jawab frontend-backend, dan kemampuan tim.

### Artisan, Konfigurasi, dan Layanan

`php artisan` adalah antarmuka CLI untuk menjalankan perintah framework, membuat kelas umum, mengelola migrasi, dan membantu pekerjaan pengembangan. Konfigurasi aplikasi disimpan dalam berkas `config/`, sementara nilai khusus lingkungan biasanya dipasok melalui variabel lingkungan seperti yang dicontohkan oleh `.env`. Rahasia dan konfigurasi lokal tidak seharusnya dimasukkan ke kontrol versi.

Laravel juga menyediakan *service container* untuk menyusun dependensi, serta *service provider* untuk mendaftarkan layanan saat aplikasi dimulai. Mekanisme ini mendukung injeksi dependensi dan membuat komponen lebih mudah diuji maupun diganti.

## Praktik Pengembangan

- Validasi semua masukan dari klien dan terapkan otorisasi pada tindakan terhadap sumber daya.
- Simpan rahasia di konfigurasi lingkungan dan gunakan konfigurasi produksi yang sesuai.
- Gunakan migrasi untuk perubahan skema, serta transaksi untuk operasi data yang harus berhasil atau gagal sebagai satu kesatuan.
- Waspadai kueri berulang akibat pemuatan relasi; muat relasi secara eksplisit ketika daftar data membutuhkannya.
- Pindahkan pekerjaan yang lambat atau dapat diproses belakangan ke antrean bila pola aplikasi membutuhkannya.
- Ikuti dokumentasi versi Laravel yang benar-benar dipakai proyek; struktur bawaan dan cara konfigurasi dapat berbeda antarversi mayor.

## Kapan Digunakan

Laravel merupakan pilihan yang kuat untuk aplikasi bisnis, panel administrasi, situs berbasis basis data, dan API yang memerlukan autentikasi serta integrasi layanan server. Sebelum memilihnya, evaluasi versi PHP yang didukung, kebutuhan performa dan skala, pengalaman tim, serta kebutuhan deployment. Laravel menyediakan banyak fasilitas, sehingga proyek sederhana mungkin perlu menetapkan batas penggunaan agar kompleksitas tetap terkendali.

## Bacaan Lanjutan

- [Pengenalan dan instalasi Laravel](https://laravel.com/docs/12.x)
- [Siklus permintaan](https://laravel.com/docs/12.x/lifecycle)
- [Struktur direktori](https://laravel.com/docs/12.x/structure)
- [Routing](https://laravel.com/docs/12.x/routing)
- [Middleware](https://laravel.com/docs/12.x/middleware)
- [Eloquent ORM](https://laravel.com/docs/12.x/eloquent)
- [Pengembangan frontend](https://laravel.com/docs/12.x/frontend)
