---
id: okf:concept:struktur-project-laravel
title: Struktur Proyek Laravel
type: concept
status: active
confidence: 0.94
tags:
  - laravel
  - php
  - struktur-proyek
  - web-development
created_at: "2026-12-25T00:00:00Z"
updated_at: "2026-12-25T00:00:00Z"
sources:
  - path: https://laravel.com/docs/12.x/structure
    title: Struktur Direktori Laravel 12.x
    credibility: high
relations:
  - target: okf:concept:laravel
    type: part_of
    note: Struktur proyek menjelaskan susunan aplikasi Laravel.
  - target: okf:concept:arsitektur-laravel
    type: relates_to
    note: Direktori aplikasi mendukung alur runtime Laravel.
---

## Ringkasan

Struktur proyek Laravel memisahkan kode aplikasi, konfigurasi, rute, aset antarmuka, data basis data, berkas hasil proses, dan dependensi. Susunan bawaan memberi titik awal yang konsisten, tetapi Laravel tidak mengharuskan semua kelas aplikasi berada di lokasi tertentu selama Composer dapat memuat kelas tersebut.

Uraian ini mengacu pada Laravel 12.x. Direktori seperti `app/Console`, `app/Jobs`, atau `app/Policies` bisa belum ada pada proyek baru dan biasanya muncul saat diperlukan, misalnya setelah kelas dibuat dengan Artisan. Karena itu, pohon direktori aktual dapat berbeda menurut versi, starter kit, dan kebutuhan proyek. Lihat juga [[laravel/laravel|Laravel]] dan [[laravel/arsitektur-laravel|Arsitektur Laravel]].

## Peta Direktori Tingkat Atas

```mermaid
flowchart TD
    Root["Proyek Laravel"] --> App["app/ — kode inti aplikasi"]
    Root --> Bootstrap["bootstrap/ — bootstrap dan cache framework"]
    Root --> Config["config/ — konfigurasi"]
    Root --> Database["database/ — migrasi, factory, seeder"]
    Root --> Public["public/ — index.php dan aset publik"]
    Root --> Resources["resources/ — view dan aset sumber"]
    Root --> Routes["routes/ — definisi rute"]
    Root --> Storage["storage/ — log dan berkas hasil proses"]
    Root --> Tests["tests/ — pengujian"]
    Root --> Vendor["vendor/ — dependensi Composer"]
    Root --> Composer["composer.json — dependensi dan autoload"]
    Root --> Env[".env — konfigurasi khusus lingkungan"]
```

Bagian berikut menjelaskan tujuan tiap lokasi umum. Isi direktori tidak harus persis sama pada setiap instalasi.

## Direktori dan Berkas Penting

| Lokasi | Peran |
| --- | --- |
| `app/` | Kode inti aplikasi, seperti HTTP controller, middleware, model, dan provider. Kelas tambahan dapat dikelompokkan sesuai tanggung jawab aplikasi. |
| `bootstrap/` | Proses awal pemuatan aplikasi; `bootstrap/app.php` mengonfigurasi aplikasi dan `bootstrap/cache/` menyimpan cache yang dihasilkan framework. |
| `config/` | Berkas konfigurasi aplikasi dan framework. Nilai yang bergantung pada lingkungan umumnya bersumber dari variabel lingkungan. |
| `database/` | Migrasi skema, model factory, dan seeder. Folder ini juga dapat menyimpan basis data SQLite pada konfigurasi tertentu. |
| `public/` | Akar dokumen web dan titik masuk `index.php`. Hanya berkas yang memang dimaksudkan untuk diakses publik yang seharusnya tersedia di sini. |
| `resources/` | View Blade serta aset sumber seperti CSS dan JavaScript sebelum dikompilasi atau dibundel. |
| `routes/` | Definisi rute. `web.php` menangani rute web; `console.php` mendefinisikan perintah konsol berbasis closure dan penjadwalan. Berkas `api.php` bersifat opsional dan dapat ditambahkan melalui Artisan. |
| `storage/` | Log, cache, sesi berbasis berkas, templat Blade hasil kompilasi, dan berkas aplikasi. `storage/app/public` dapat dipublikasikan melalui tautan simbolis `public/storage`. |
| `tests/` | Pengujian unit dan fitur, misalnya menggunakan PHPUnit atau Pest. |
| `vendor/` | Paket pihak ketiga yang dipasang Composer; umumnya tidak diedit langsung. |
| `composer.json` | Metadata paket PHP, dependensi, skrip, dan aturan autoload Composer. |
| `.env` | Nilai konfigurasi lokal atau lingkungan, termasuk kredensial. Jangan memasukkan rahasia ke repositori. |

### Isi Umum `app/`

| Lokasi | Tanggung jawab umum |
| --- | --- |
| `app/Http/Controllers/` | Menghubungkan permintaan HTTP dengan proses aplikasi dan membentuk respons. |
| `app/Http/Middleware/` | Pemeriksaan lintas-potong sebelum atau setelah penangan permintaan. |
| `app/Http/Requests/` | Validasi dan otorisasi masukan melalui *form request*, bila digunakan. |
| `app/Models/` | Model Eloquent untuk membaca dan mengubah data serta menyatakan relasi. |
| `app/Providers/` | Pendaftaran dan konfigurasi layanan aplikasi melalui *service provider*. |
| `app/Console/`, `app/Jobs/`, `app/Policies/` | Perintah, pekerjaan antrean, dan kebijakan otorisasi; dapat dibuat saat kebutuhan muncul. |

Pembagian ini merupakan konvensi awal, bukan kewajiban untuk menaruh semua aturan bisnis di controller atau model. Tim dapat menambahkan direktori seperti `Actions/` atau `Services/` bila membantu menjaga batas tanggung jawab tetap jelas.

## Hubungan Direktori dengan Alur Permintaan

```mermaid
sequenceDiagram
    participant Klien
    participant Web as Server web
    participant Public as public/index.php
    participant Boot as bootstrap/ dan config/
    participant Routes as routes/
    participant App as app/Http dan logika aplikasi
    participant Data as database/ dan layanan data
    participant View as resources/views atau JSON
    participant Store as storage/

    Klien->>Web: Permintaan HTTP
    Web->>Public: Teruskan ke titik masuk
    Public->>Boot: Muat aplikasi dan konfigurasi
    Boot->>Routes: Siapkan rute dan middleware
    Routes->>App: Pilih controller atau penangan
    App->>Data: Baca atau ubah data bila diperlukan
    Data-->>App: Hasil operasi
    App->>View: Siapkan respons HTML atau JSON
    App->>Store: Tulis log atau berkas bila diperlukan
    View-->>Klien: Respons HTTP
```

Diagram ini menyederhanakan alur konseptual. `database/` terutama berisi kode migrasi, factory, dan seeder; koneksi runtime menuju layanan basis data dilakukan oleh lapisan aplikasi melalui konfigurasi. Tidak semua permintaan memakai view, basis data, atau penyimpanan berkas.

## Cara Menelusuri Proyek

1. Mulai dari `routes/` untuk menemukan URL atau perintah yang memicu suatu fitur.
2. Ikuti rute menuju controller atau penangan pada `app/Http/`.
3. Periksa validasi, otorisasi, serta layanan atau model yang dipanggil.
4. Telusuri `resources/views/` untuk HTML Blade, atau bentuk respons JSON untuk API.
5. Periksa migrasi di `database/migrations/` untuk memahami bentuk data, dan `config/` untuk perilaku yang dapat diatur.
6. Untuk perilaku yang diharapkan, cari pengujian terkait di `tests/`.

## Praktik Pemeliharaan

- Biarkan `public/` hanya berisi titik masuk dan aset yang memang boleh diakses publik.
- Jangan menyunting paket langsung di `vendor/`; ubah dependensi melalui Composer.
- Simpan rahasia di konfigurasi lingkungan dan pastikan berkas lingkungan lokal tidak dipublikasikan.
- Gunakan migrasi untuk evolusi skema agar perubahan dapat direplikasi pada lingkungan lain.
- Hindari menambah lapisan direktori tanpa kebutuhan; konsistensi tim lebih penting daripada mengikuti pola tambahan secara mekanis.
- Periksa dokumentasi versi proyek, sebab berkas rute opsional dan struktur bawaan berubah antarversi.

## Bacaan Lanjutan

- [Struktur Direktori Laravel 12.x](https://laravel.com/docs/12.x/structure)
- [Siklus Permintaan Laravel 12.x](https://laravel.com/docs/12.x/lifecycle)
- [Konfigurasi Laravel 12.x](https://laravel.com/docs/12.x/configuration)
- [[laravel/arsitektur-laravel|Arsitektur Laravel]]
