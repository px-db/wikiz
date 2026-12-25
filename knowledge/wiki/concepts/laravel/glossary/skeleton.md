---
id: okf:concept:laravel-skeleton
title: Skeleton
type: concept
status: active
confidence: 0.94
tags:
  - laravel
  - glosarium
  - struktur-proyek
  - application-skeleton
created_at: "2026-12-25T00:00:00Z"
updated_at: "2026-12-25T00:00:00Z"
sources:
  - path: https://github.com/laravel/laravel
    title: Skeleton aplikasi Laravel
    credibility: high
  - path: https://laravel.com/docs/12.x/structure
    title: Struktur Direktori Laravel 12.x
    credibility: high
relations:
  - target: okf:concept:glosarium-laravel
    type: part_of
    note: Istilah ini menjadi bagian dari glosarium Laravel.
  - target: okf:concept:kode-sumber-laravel
    type: relates_to
    note: Repositori laravel/laravel menyediakan skeleton awal aplikasi.
---

## Definisi

**Skeleton** (*application skeleton*) adalah kerangka awal proyek yang menyediakan susunan direktori, berkas konfigurasi, titik masuk, dan dependensi dasar agar aplikasi baru dapat mulai dikembangkan. Skeleton memberi bentuk awal proyek; fitur dan aturan khusus produk ditambahkan oleh pengembang.

Dalam Laravel, repositori [`laravel/laravel`](https://github.com/laravel/laravel) berfungsi sebagai skeleton aplikasi. Isinya menjadi dasar saat aplikasi Laravel baru dibuat. Repositori ini berbeda dari `laravel/framework`, yang berisi implementasi inti framework dan dipasang sebagai [[laravel/glossary/dependensi-composer|dependensi Composer]].

## Contoh Penggunaan

- `laravel/laravel` — skeleton resmi untuk memulai aplikasi Laravel.
- `laravel/framework` — paket framework yang digunakan oleh aplikasi; bukan skeleton aplikasi bisnis.
- Skeleton bukan aplikasi yang sudah memiliki seluruh fitur produk. Ia menyediakan titik awal dan konvensi struktur.

## Rujukan

- [Repositori skeleton Laravel](https://github.com/laravel/laravel)
- [Dokumentasi struktur direktori Laravel 12.x](https://laravel.com/docs/12.x/structure)
- [[laravel/source-code|Kode Sumber Laravel: Aplikasi dan Framework]]
- [[laravel/glossary/index|Glosarium Laravel]]
