---
id: okf:guide:workflow-kerja-laravel
title: Workflow Kerja dengan Laravel
type: guide
status: active
confidence: 0.95
tags:
  - laravel
  - workflow
  - pengembangan-perangkat-lunak
  - testing
  - deployment
created_at: "2026-12-25T00:00:00Z"
updated_at: "2026-12-25T00:00:00Z"
sources:
  - path: https://laravel.com/docs/13.x/installation
    title: Instalasi Laravel 13.x
    credibility: high
  - path: https://laravel.com/docs/13.x/testing
    title: Pengujian Laravel 13.x
    credibility: high
  - path: https://laravel.com/docs/13.x/migrations
    title: Migrasi basis data Laravel 13.x
    credibility: high
  - path: https://laravel.com/docs/13.x/deployment
    title: Deployment Laravel 13.x
    credibility: high
relations:
  - target: okf:concept:laravel
    type: relates_to
    note: Panduan ini menyusun alur kerja pengembangan aplikasi Laravel.
  - target: okf:guide:prd-aplikasi-laravel
    type: depends_on
    note: Pekerjaan fitur sebaiknya mengikuti kebutuhan produk dan kriteria penerimaan.
  - target: okf:guide:instalasi-laravel
    type: relates_to
    note: Lingkungan pengembangan disiapkan mengikuti panduan instalasi.
  - target: okf:concept:siklus-permintaan-laravel
    type: relates_to
    note: Pengembangan fitur HTTP mengikuti alur permintaan Laravel.
---

## Tujuan

Panduan ini merangkum workflow pengembangan aplikasi Laravel dari memahami kebutuhan sampai merilis perubahan. Contoh dan rujukan memakai Laravel 13.x; sesuaikan perintah serta konvensi dengan versi dan konfigurasi proyek yang sebenarnya.

Alur ini berlaku untuk fitur web dan API. Ia dimaksudkan sebagai urutan kerja yang dapat diulang, bukan aturan bahwa setiap perubahan harus membuat semua jenis kelas atau lapisan.

## Alur Umum

```mermaid
flowchart TD
    Need["Pahami kebutuhan dan kriteria penerimaan"] --> Setup["Siapkan branch dan lingkungan lokal"]
    Setup --> Design["Tentukan alur, akses, data, dan respons"]
    Design --> TestPlan["Tentukan pengujian yang membuktikan kebutuhan"]
    TestPlan --> Implement["Implementasi rute, validasi, logika, dan antarmuka"]
    Implement --> Verify["Jalankan pengujian dan pemeriksaan kualitas"]
    Verify --> Pass{Lulus dan kriteria terpenuhi?}
    Pass -- Tidak --> Fix[Perbaiki dan ulangi pemeriksaan]
    Fix --> Verify
    Pass -- Ya --> Review[Tinjauan kode dan keamanan]
    Review --> Merge[Gabungkan perubahan]
    Merge --> Deploy[Deploy dan verifikasi setelah rilis]
    Deploy --> Observe[Pantau metrik, log, dan umpan balik]
    Observe --> Need
```

## 1. Pahami Pekerjaan Sebelum Mengubah Kode

- Baca kebutuhan produk, alur pengguna, dan kriteria penerimaan. Jika belum ada, catat siapa pengguna, pekerjaan yang perlu diselesaikan, kondisi sukses, dan kasus gagal.
- Periksa versi PHP dan Laravel, paket yang terpasang, pola folder, konvensi nama, serta pengujian yang telah ada.
- Telusuri jalur fitur dari rute ke middleware, controller, layanan/model, dan respons. Jangan mengasumsikan semua logika berada di satu lokasi.
- Tentukan batas pekerjaan: apa yang termasuk, apa yang ditunda, dan sistem eksternal mana yang dibutuhkan.

Untuk kebutuhan produk, gunakan [[laravel/PRD|Templat PRD Aplikasi Laravel]]. Untuk memahami lokasi kode, lihat [[laravel/struktur-project|Struktur Proyek Laravel]] dan [[laravel/lifecycle|Siklus Hidup Permintaan Laravel]].

## 2. Siapkan Lingkungan dan Branch

Mulai dari branch kerja terpisah dan pastikan kondisi repositori diketahui:

```bash
git status --short
git switch -c feature/nama-singkat
composer install
```

Jika branch atau perubahan lokal sudah ada, ikuti workflow tim dan jangan menimpa perubahan yang belum disimpan. Setelah dependensi PHP terpasang, siapkan konfigurasi lokal dan dependensi frontend sesuai `composer.json`, `composer.lock`, `package.json`, dan panduan proyek.

Periksa bahwa konfigurasi lokal tidak berisi kredensial yang akan di-commit. Gunakan basis data dan layanan lokal atau lingkungan pengujian yang disepakati.

## 3. Rancang Perubahan dari Alur Pengguna

Sebelum menulis implementasi, buat sketsa singkat tentang:

1. siapa yang memulai aksi dan sumber daya apa yang diubah;
2. rute atau titik masuk yang dibutuhkan;
3. autentikasi dan aturan otorisasi untuk setiap aksi;
4. data masuk, aturan validasi, dan respons sukses maupun gagal;
5. perubahan basis data atau integrasi eksternal;
6. pekerjaan yang perlu dijalankan di antrean atau sesuai jadwal;
7. pengujian yang membuktikan perilaku utama dan batas akses.

Pilih komponen hanya bila tanggung jawabnya diperlukan. Contohnya, gunakan Form Request saat aturan validasi dan otorisasi permintaan layak dikelompokkan; gunakan job/queue saat pekerjaan perlu diproses di luar respons utama.

## 4. Implementasikan Fitur Secara Vertikal

Bangun satu irisan fungsi yang dapat ditelusuri dari masukan sampai hasil, lalu perluas bertahap. Untuk fitur HTTP yang umum, urutannya dapat berupa:

1. **Rute:** daftarkan metode dan URI yang dibutuhkan di `routes/`.
2. **Akses:** pasang middleware untuk autentikasi atau batas lintas-potong, lalu terapkan otorisasi terhadap sumber daya di sisi server.
3. **Validasi:** tolak masukan yang tidak sesuai aturan dan tampilkan pesan yang dapat ditindaklanjuti.
4. **Logika aplikasi:** koordinasikan aturan bisnis di controller dan layanan/domain object yang sesuai pola proyek.
5. **Data:** buat migration untuk perubahan skema, lalu gunakan Eloquent atau query builder sesuai kebutuhan.
6. **Respons:** kembalikan Blade, JSON, redirect, atau respons lain sesuai jenis klien.
7. **Efek samping:** gunakan event, job, notification, atau storage hanya bila kebutuhan fitur memang memerlukannya.

Untuk perubahan skema, buat migration dan pastikan dapat diterapkan pada basis data pengembangan baru. Jangan mengandalkan modifikasi manual yang tidak tercatat dalam kode.

## 5. Tambahkan Pengujian Bersama Fitur

Pilih tingkat pengujian yang memberi bukti atas perilaku penting:

- **Unit:** aturan atau objek kecil yang dapat diuji tanpa menjalankan seluruh HTTP stack.
- **Feature/HTTP:** rute, respons, validasi, autentikasi, otorisasi, dan interaksi basis data.
- **Browser/end-to-end:** alur antarmuka lintas halaman ketika perilaku peramban menjadi risiko utama.

Untuk setiap aksi penting, sertakan keadaan normal, masukan tidak valid, pengguna tanpa izin, data tidak ditemukan, serta kegagalan dependensi bila relevan. Pengujian harus memeriksa hasil yang terlihat dan keadaan data yang diharapkan, bukan sekadar membuktikan bahwa kode dapat dipanggil.

Contoh perintah proyek:

```bash
php artisan test
```

Jalankan subset pengujian yang terkait selama iterasi, lalu suite yang ditentukan tim sebelum integrasi.

## 6. Periksa Kualitas, Keamanan, dan Performa

Sebelum meminta tinjauan:

- baca ulang diff untuk memastikan perubahan hanya menyentuh kebutuhan yang dimaksud;
- periksa validasi dan otorisasi pada server untuk semua data dan tindakan sensitif;
- pastikan rahasia tidak masuk ke repositori dan pesan kesalahan tidak membocorkan rincian internal;
- tinjau transaksi untuk operasi multi-langkah yang harus atomik;
- periksa kueri berulang, pemuatan relasi, paginasi, indeks, dan ukuran respons;
- jalankan formatter, analisis statis, pengujian, dan pemeriksaan dependency yang digunakan proyek;
- pastikan migration aman untuk data yang sudah ada serta dapat diterapkan pada lingkungan kosong.

Jangan menganggap keberhasilan satu tes sebagai bukti bahwa seluruh kriteria penerimaan terpenuhi.

## 7. Tinjauan Kode dan Integrasi

Saat membuka pull request atau meminta review, sertakan:

- masalah atau tujuan perubahan;
- ringkasan perilaku yang berubah;
- keputusan desain penting dan risiko yang masih terbuka;
- cara memverifikasi, hasil pengujian, dan tangkapan layar bila antarmuka berubah;
- migration, perubahan konfigurasi, dan langkah operasi yang diperlukan.

Tanggapi review dengan memperbarui implementasi atau menjelaskan alasan keputusan. Setelah disetujui, gabungkan sesuai kebijakan branch, pipeline, dan release tim.

## 8. Deployment dan Verifikasi Setelah Rilis

Sebelum deployment, pastikan konfigurasi produksi tersedia, rahasia disimpan di secret manager/lingkungan deployment, aset dibangun, dan prosedur migration serta rollback dipahami. Arahkan server web ke `public/`, bukan root repositori.

Setelah deployment:

- verifikasi health check dan alur pengguna utama;
- periksa antrean, scheduler, koneksi basis data, log, dan error rate;
- amati metrik keberhasilan produk yang ditetapkan pada PRD;
- siapkan rollback atau mitigasi jika indikator penting memburuk;
- catat perubahan yang relevan bagi pengguna dan tim operasi.

## Siklus Kerja Harian

```bash
git status --short
git switch -c feature/nama-singkat

# Kerjakan fitur dan pengujian yang berkaitan.
php artisan test
git diff --check
git diff

git add <berkas-yang-diperlukan>
git commit -m "Jelaskan perubahan"
```

Perintah dalam blok ini adalah contoh alur. Ikuti aturan branch, commit, formatter, dan CI proyek. Periksa isi staging sebelum commit agar perubahan yang tidak terkait tidak ikut masuk.

## Daftar Periksa Fitur

- [ ] Kebutuhan dan kriteria penerimaan jelas.
- [ ] Rute dan middleware sesuai dengan jenis klien.
- [ ] Validasi dan otorisasi dilakukan di sisi server.
- [ ] Migration dan aturan data tercatat di kode.
- [ ] Respons sukses, gagal, dan kosong memiliki perilaku yang jelas.
- [ ] Pengujian mencakup jalur utama serta batas akses.
- [ ] Pengujian dan pemeriksaan kualitas proyek berhasil.
- [ ] Diff tidak berisi rahasia atau perubahan di luar lingkup.
- [ ] Panduan rilis, operasi, atau pengguna diperbarui bila diperlukan.

## Bacaan Lanjutan

- [Instalasi Laravel 13.x](https://laravel.com/docs/13.x/installation)
- [Testing Laravel 13.x](https://laravel.com/docs/13.x/testing)
- [Migrations Laravel 13.x](https://laravel.com/docs/13.x/migrations)
- [Deployment Laravel 13.x](https://laravel.com/docs/13.x/deployment)
- [[laravel/installation|Instalasi Laravel]]
- [[laravel/PRD|Templat PRD Aplikasi Laravel]]
- [[laravel/arsitektur-laravel|Arsitektur Laravel]]
