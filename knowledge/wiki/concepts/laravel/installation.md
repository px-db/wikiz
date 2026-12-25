---
id: okf:guide:instalasi-laravel
title: Instalasi Laravel
type: guide
status: active
confidence: 0.96
tags:
  - laravel
  - instalasi
  - php
  - composer
  - windows
created_at: "2026-12-25T00:00:00Z"
updated_at: "2026-12-25T00:00:00Z"
sources:
  - path: https://laravel.com/docs/13.x/installation
    title: Instalasi Laravel 13.x
    credibility: high
  - path: https://laravel.com/docs/13.x/deployment
    title: Persyaratan PHP Laravel 13.x
    credibility: high
relations:
  - target: okf:concept:laravel
    type: relates_to
    note: Panduan ini menjelaskan cara menyiapkan aplikasi Laravel baru.
  - target: okf:concept:struktur-project-laravel
    type: relates_to
    note: Instalasi menghasilkan struktur proyek Laravel.
  - target: okf:guide:prd-aplikasi-laravel
    type: relates_to
    note: Kebutuhan produk dapat direncanakan sebelum instalasi proyek.
---

## Tujuan

Panduan ini menjelaskan cara menyiapkan lingkungan pengembangan dan membuat aplikasi Laravel baru. Isinya mengacu pada Laravel 13.x, versi yang didokumentasikan saat panduan ini disusun. Jika proyek menggunakan versi mayor lain, ikuti persyaratan versi tersebut karena kebutuhan PHP dan langkah setup dapat berbeda.

Langkah utama berlaku untuk Windows, macOS, dan Linux. Contoh perintah khusus Windows menggunakan PowerShell.

## Prasyarat

Laravel 13 memerlukan PHP **8.3 atau lebih baru**. Siapkan juga:

- Composer untuk memasang paket PHP;
- Laravel CLI untuk membuat proyek baru;
- Node.js dan npm, atau Bun, untuk memasang dan membangun aset frontend;
- terminal yang dapat menjalankan alat-alat tersebut melalui `PATH`.

Pastikan PHP memiliki ekstensi yang dibutuhkan Laravel, termasuk Ctype, cURL, DOM, Fileinfo, Filter, Hash, Mbstring, OpenSSL, PCRE, PDO, Session, Tokenizer, dan XML. Dukungan driver tertentu dapat memerlukan ekstensi tambahan, misalnya `pdo_mysql` untuk MySQL.

Periksa instalasi yang sudah tersedia:

```powershell
php -v
composer --version
node --version
npm --version
```

Jika satu perintah tidak ditemukan, pasang alat tersebut atau perbaiki `PATH`, lalu buka terminal baru.

## Menyiapkan PHP dan Alat Laravel di Windows

### Pilihan A: Laravel Herd

Laravel Herd menyediakan lingkungan PHP dan alat pengembangan Laravel untuk Windows. Setelah memasang Herd dan menyelesaikan onboarding, buka PowerShell baru lalu periksa `php`, `composer`, `laravel`, `node`, dan `npm`. Jika perintah `laravel` belum tersedia, gunakan instruksi instalasi Laravel CLI di bawah.

### Pilihan B: PHP dan Composer sudah tersedia

Jika PHP dan Composer sudah terpasang serta memenuhi persyaratan, cukup pasang Laravel CLI. Perintah resmi PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://laravel.com/install.ps1 | iex"
```

Buka terminal baru, kemudian pastikan perintah berikut menampilkan Laravel CLI yang terpasang:

```powershell
laravel --version
```

Jika ada beberapa executable bernama `laravel`, periksa urutan pencarian PowerShell:

```powershell
Get-Command laravel -All
```

Pastikan direktori Laravel CLI berada di `PATH` sebelum instalasi CLI lama atau alat lain yang menyediakan perintah bernama sama.

## Membuat Aplikasi Baru

1. Pindah ke direktori tempat proyek akan disimpan.
2. Jalankan Laravel CLI dengan nama proyek. Opsi `--php` memilih aplikasi PHP tanpa menampilkan prompt pemilihan bahasa.
3. Ikuti prompt untuk memilih starter kit, sistem pengujian, basis data, dan layanan yang diperlukan.

```powershell
cd D:\Projects
laravel new my-app --php
```

Nama direktori sebaiknya memakai huruf kecil dan tanda hubung. Hindari membuat proyek di dalam direktori aplikasi lain yang sudah ada.

## Memasang Aset dan Menjalankan Aplikasi

Masuk ke direktori proyek, pasang dependensi frontend, lalu jalankan skrip pengembangan Composer:

```powershell
cd my-app
npm install
npm run build
composer run dev
```

Pada skeleton Laravel modern, `composer run dev` menjalankan proses pengembangan yang dikonfigurasi proyek, termasuk server aplikasi dan proses frontend yang diperlukan. Buka alamat lokal yang ditampilkan terminal; dokumentasi Laravel menggunakan `http://localhost:8000` sebagai alamat akses.

Untuk menghentikan proses, tekan `Ctrl+C` pada terminal yang sedang menjalankannya.

```mermaid
flowchart TD
    Prasyarat["Pasang PHP, Composer, Node.js/npm"] --> CLI["Pasang Laravel CLI"]
    CLI --> Create["laravel new my-app --php"]
    Create --> Choice["Pilih starter kit, test, dan database"]
    Choice --> Frontend["npm install lalu npm run build"]
    Frontend --> Dev["composer run dev"]
    Dev --> Browser["Buka alamat lokal dari terminal"]
```

## Konfigurasi Awal

### Kunci aplikasi dan berkas lingkungan

Proyek baru menyediakan `.env` untuk nilai konfigurasi lokal seperti koneksi basis data. Periksa bahwa `APP_KEY` sudah terisi; aplikasi baru biasanya menyiapkannya saat proses pembuatan. Jika belum ada kunci, dari direktori proyek jalankan:

```powershell
php artisan key:generate
```

Jangan commit `.env` yang berisi kredensial atau rahasia. Simpan `.env.example` tanpa nilai rahasia untuk menunjukkan nama konfigurasi yang dibutuhkan.

### Basis data

Instalasi Laravel 13 secara bawaan menyiapkan SQLite untuk aplikasi baru, termasuk berkas basis data dan migrasi awal. Untuk proyek yang memakai pilihan ini, periksa `DB_CONNECTION` di `.env` dan pastikan SQLite tersedia pada PHP.

Untuk menggunakan MySQL, buat basis data terlebih dahulu, lalu isi konfigurasi seperti berikut sesuai kredensial lokal:

```dotenv
DB_CONNECTION=mysql
DB_HOST=127.0.0.1
DB_PORT=3306
DB_DATABASE=my_app
DB_USERNAME=root
DB_PASSWORD=
```

Setelah server dan basis data siap, jalankan migrasi dari direktori proyek:

```powershell
php artisan migrate
```

Konfigurasi PostgreSQL memakai `DB_CONNECTION=pgsql` dengan host, port, nama basis data, nama pengguna, dan kata sandi yang sesuai.

## Memastikan Instalasi Berfungsi

Di terminal proyek, jalankan beberapa pemeriksaan dasar:

```powershell
php artisan about
php artisan route:list
php artisan test
```

Kemudian buka aplikasi di peramban dan pastikan halaman awal tampil. `about` merangkum konfigurasi aplikasi, `route:list` menampilkan rute yang terdaftar, dan `test` menjalankan suite pengujian proyek.

## Mengklon Proyek Laravel yang Sudah Ada

Untuk menjalankan proyek tim yang sudah ada, jangan membuat skeleton baru. Klon repositori aplikasi lalu pasang dependensi sesuai manifest dan lock file:

```powershell
git clone <alamat-repositori> my-app
cd my-app
composer install
```

Siapkan `.env` lokal dari `.env.example` bila tersedia, buat atau isi konfigurasi basis data, lalu jalankan migrasi sesuai panduan proyek. Untuk aset frontend, gunakan package manager dan skrip yang tercantum pada `package.json`. Jalankan `composer run dev` jika proyek menyediakan skrip tersebut.

## Masalah Umum

| Gejala | Pemeriksaan dan tindakan |
| --- | --- |
| `php` atau `composer` tidak dikenal | Pastikan alat terpasang, masuk ke `PATH`, lalu mulai terminal baru. Periksa executable yang ditemukan dengan `Get-Command php -All` atau `Get-Command composer -All`. |
| `laravel` tidak dikenal | Pasang Laravel CLI, buka terminal baru, lalu periksa `%USERPROFILE%\.laravel\bin` di `PATH`. |
| Versi PHP tidak memenuhi syarat | Periksa `php -v`; Laravel 13 membutuhkan PHP 8.3+. Pastikan terminal menggunakan executable PHP yang benar. |
| Composer gagal karena ekstensi PHP | Aktifkan ekstensi yang disebut pesan kesalahan pada konfigurasi PHP yang sedang digunakan, lalu buka terminal baru. |
| Frontend tidak tampil atau aset gagal dimuat | Periksa instalasi Node/npm, jalankan `npm install` dan `npm run build`, serta lihat keluaran terminal Vite. |
| Koneksi basis data gagal | Periksa service basis data, nama basis data, port, kredensial, dan driver PHP yang sesuai. |
| Ada beberapa Laravel CLI di `PATH` | Jalankan `Get-Command laravel -All` dan atur urutan direktori `PATH` agar CLI yang diinginkan ditemukan lebih dahulu. |

## Keamanan dan Praktik Baik

- Gunakan versi PHP dan Laravel yang didukung oleh proyek.
- Jangan menaruh `.env` atau kredensial pada repositori.
- Jalankan aplikasi lokal dari direktori proyek dan arahkan server web ke direktori `public/` saat menyiapkan server web sendiri.
- Gunakan `composer install` saat menyiapkan proyek yang memiliki `composer.lock`; jangan memperbarui semua dependensi tanpa alasan perubahan yang jelas.
- Periksa pilihan starter kit dan paket sebelum menyertakannya, terutama jika proyek memiliki kebutuhan autentikasi atau frontend tertentu.
- Untuk produksi, ikuti panduan deployment versi Laravel yang digunakan; `composer run dev` adalah alur pengembangan lokal.

## Bacaan Lanjutan

- [Dokumentasi Instalasi Laravel 13.x](https://laravel.com/docs/13.x/installation)
- [Persyaratan dan deployment Laravel 13.x](https://laravel.com/docs/13.x/deployment)
- [Dokumentasi struktur proyek](https://laravel.com/docs/13.x/structure)
- [[laravel/struktur-project|Struktur Proyek Laravel]]
- [[laravel/lifecycle|Siklus Hidup Permintaan Laravel]]
- [[laravel/PRD|Templat PRD Aplikasi Laravel]]
