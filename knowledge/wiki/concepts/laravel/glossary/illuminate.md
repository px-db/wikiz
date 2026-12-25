---
id: okf:concept:laravel-illuminate
title: Illuminate
type: concept
status: active
confidence: 0.96
tags:
  - laravel
  - glosarium
  - php
  - namespace
created_at: "2026-12-25T00:00:00Z"
updated_at: "2026-12-25T00:00:00Z"
sources:
  - path: https://github.com/laravel/framework/tree/13.x/src/Illuminate
    title: Direktori komponen Illuminate pada Laravel Framework 13.x
    credibility: high
  - path: https://github.com/laravel/framework/blob/13.x/composer.json
    title: Manifest Composer Laravel Framework 13.x
    credibility: high
relations:
  - target: okf:concept:glosarium-laravel
    type: part_of
    note: Istilah ini menjadi bagian dari glosarium Laravel.
  - target: okf:concept:laravel
    type: relates_to
    note: Illuminate adalah prefiks namespace yang digunakan komponen Laravel.
  - target: okf:concept:kode-sumber-laravel
    type: relates_to
    note: Banyak komponen framework Laravel berada di bawah namespace Illuminate.
---

## Definisi

**Illuminate** adalah prefiks namespace PHP yang dipakai oleh banyak komponen inti Laravel. Contohnya, kelas dapat berada di namespace `Illuminate\Database\Eloquent`, `Illuminate\Routing`, atau `Illuminate\Support\Facades`. Dalam repositori `laravel/framework`, kumpulan kode komponen tersebut berada terutama di `src/Illuminate/`.

Nama ini juga muncul pada nama paket-paket komponen Laravel, misalnya `illuminate/support` atau `illuminate/database`. Aplikasi dapat memakai komponen melalui paket framework Laravel atau, pada konteks tertentu, memasang paket komponen yang diperlukan. Karena itu, `Illuminate` sendiri bukan satu kelas, satu fitur, ataupun nama untuk seluruh proyek aplikasi; ia adalah bagian dari penamaan dan pengorganisasian kode/paket Laravel.

## Contoh

```php
use Illuminate\Support\Facades\Route;
use Illuminate\Database\Eloquent\Model;
```

Pada contoh tersebut, `Illuminate\Support\Facades\Route` dan `Illuminate\Database\Eloquent\Model` adalah nama kelas lengkap (*fully qualified class name*). Bagian `Illuminate` adalah namespace induknya.

## Rujukan

- [Kode komponen `src/Illuminate` pada Laravel Framework 13.x](https://github.com/laravel/framework/tree/13.x/src/Illuminate)
- [Manifest Composer Laravel Framework 13.x](https://github.com/laravel/framework/blob/13.x/composer.json)
- [Glosarium Laravel](index.md)
- [[laravel/source-code|Kode Sumber Laravel: Aplikasi dan Framework]]
