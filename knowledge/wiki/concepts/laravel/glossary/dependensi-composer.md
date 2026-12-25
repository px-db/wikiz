---
id: okf:concept:laravel-dependensi-composer
title: Dependensi Composer
type: concept
status: active
confidence: 0.95
tags:
  - laravel
  - glosarium
  - composer
  - dependensi
created_at: "2026-12-25T00:00:00Z"
updated_at: "2026-12-25T00:00:00Z"
sources:
  - path: https://getcomposer.org/doc/01-basic-usage.md
    title: Composer — Basic Usage
    credibility: high
  - path: https://laravel.com/docs/12.x
    title: Dokumentasi Laravel 12.x
    credibility: high
relations:
  - target: okf:concept:glosarium-laravel
    type: part_of
    note: Istilah ini menjadi bagian dari glosarium Laravel.
  - target: okf:concept:laravel-composer
    type: relates_to
    note: Composer mengelola dependensi paket PHP pada proyek.
  - target: okf:concept:laravel-skeleton
    type: relates_to
    note: Skeleton Laravel mendeklarasikan paket framework sebagai dependensi proyek.
---

## Definisi

**Dependensi Composer** adalah paket PHP yang dibutuhkan proyek dan dideklarasikan dalam `composer.json`, biasanya pada bagian `require` atau `require-dev`, bersama batasan versi yang dapat diterima. Composer menyelesaikan versi paket dan dependensi turunannya; berkas `composer.lock` mencatat versi tepat hasil resolusi agar instalasi proyek konsisten.

Perintah `composer install` memasang paket sesuai `composer.lock` bila berkas itu tersedia, sedangkan `composer update` menyelesaikan ulang versi yang memenuhi batasan di `composer.json` dan memperbarui lock file. Berkas paket yang terpasang biasanya berada di `vendor/`; kode di sana dikelola Composer dan bukan tempat utama untuk menulis fitur aplikasi.

Pada aplikasi Laravel, `laravel/framework` merupakan dependensi utama framework. Paket lain dapat menyediakan fitur tambahan. Dependensi pengembangan seperti alat analisis statis atau pengujian biasanya dicantumkan di `require-dev`.

## Contoh

```json
{
  "require": {
    "laravel/framework": "^12.0"
  }
}
```

Contoh tersebut menyatakan batas versi paket framework yang dapat dipilih Composer; versi persis yang dipasang direkam di `composer.lock`.

## Rujukan

- [Composer: Basic Usage](https://getcomposer.org/doc/01-basic-usage.md)
- [Dokumentasi Laravel 12.x](https://laravel.com/docs/12.x)
- [[laravel/glossary/composer|Composer]]
- [[laravel/glossary/dependency|Dependency]]
- [[laravel/glossary/index|Glosarium Laravel]]
