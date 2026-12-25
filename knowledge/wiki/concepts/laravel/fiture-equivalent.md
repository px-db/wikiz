---
id: okf:concept:padanan-istilah-laravel
title: Padanan Istilah Laravel dalam Praktik Pemrograman
type: concept
status: active
confidence: 0.95
tags:
  - laravel
  - php
  - framework
  - istilah-teknis
  - perbandingan
created_at: "2026-12-25T00:00:00Z"
updated_at: "2026-12-25T00:00:00Z"
sources:
  - path: https://laravel.com/docs/12.x
    title: Dokumentasi resmi Laravel 12.x
    credibility: high
  - path: https://laravel.com/docs/12.x/eloquent
    title: Eloquent ORM Laravel 12.x
    credibility: high
  - path: https://laravel.com/docs/12.x/container
    title: Service Container Laravel 12.x
    credibility: high
  - path: https://laravel.com/docs/12.x/blade
    title: Blade Templates Laravel 12.x
    credibility: high
  - path: https://github.com/laravel/framework/tree/12.x/src/Illuminate
    title: Kode sumber komponen Laravel Framework 12.x
    credibility: high
  - path: https://github.com/laravel/laravel/tree/12.x
    title: Skeleton aplikasi Laravel 12.x
    credibility: high
relations:
  - target: okf:concept:laravel
    type: relates_to
    note: Halaman ini menerangkan nama fitur Laravel melalui konsep pemrograman umum.
  - target: okf:concept:glosarium-laravel
    type: relates_to
    note: Glosarium mendefinisikan istilah Laravel yang dirangkum di sini.
  - target: okf:concept:arsitektur-laravel
    type: relates_to
    note: Padanan fitur membantu memahami tanggung jawab komponen arsitektur Laravel.
---

## Ringkasan

Laravel memberi nama khusus pada banyak fitur, tetapi sebagian besar fitur tersebut menjalankan pola atau kategori yang juga ditemukan pada bahasa dan framework lain. Contohnya, **Eloquent** adalah nama ORM Laravel, **Blade** adalah template engine, dan **Artisan** adalah antarmuka baris perintah (*CLI*).

Kolom “padanan konsep” di bawah menjelaskan fungsi yang dikenal luas dalam praktik pemrograman. Padanan itu bukan jaminan bahwa API, implementasi internal, atau semua perilaku sama persis di framework lain. Beberapa nama adalah merek produk Laravel; kategori di baliknya merupakan konsep umum.

## Peta Istilah dan Padanan Konsep

Setiap tautan pada kolom terakhir menuju implementasi Laravel pada cabang `12.x` di GitHub. Untuk bagian yang dibuat oleh aplikasi, tautan mengarah ke titik masuk atau kelas dasar yang disediakan Laravel; kode fitur spesifik tetap berada di proyek aplikasi.

| Istilah Laravel | Padanan konsep umum | Fungsi dalam praktik | Contoh konsep serupa di ekosistem lain | Kode sumber Laravel |
| --- | --- | --- | --- | --- |
| **Eloquent** | ORM (*Object-Relational Mapper*), dengan pola *Active Record* | Menghubungkan kelas model dengan rekaman basis data serta menyediakan operasi dan relasi data. | Django ORM; Active Record pada Rails. Doctrine ORM juga ORM, tetapi lazim menggunakan pendekatan *Data Mapper*. | [Eloquent](https://github.com/laravel/framework/tree/12.x/src/Illuminate/Database/Eloquent) |
| **Blade** | Mesin templat sisi server | Menggabungkan templat dengan data untuk menghasilkan HTML; mendukung tata letak dan komponen tampilan. | Twig, Django Templates, ERB. Sintaks dan aturan keamanan masing-masing berbeda. | [Blade compiler](https://github.com/laravel/framework/blob/12.x/src/Illuminate/View/Compilers/BladeCompiler.php) |
| **`php artisan` / Artisan** | CLI, konsol perintah, dan generator kode | Menjalankan tugas pengembangan dan operasi aplikasi, seperti membuat kelas, menjalankan migrasi, atau mengelola cache. | Symfony Console, Django `manage.py`, Rails CLI. | [Console](https://github.com/laravel/framework/tree/12.x/src/Illuminate/Console) · [titik masuk CLI aplikasi](https://github.com/laravel/laravel/blob/12.x/artisan) |
| **Routing / routes** | Pemetaan endpoint atau dispatcher URL | Menghubungkan metode HTTP dan URI ke fungsi atau controller yang menangani permintaan. | URLconf Django, Symfony Routing, Express Router. | [Router](https://github.com/laravel/framework/blob/12.x/src/Illuminate/Routing/Router.php) · [direktori routes skeleton](https://github.com/laravel/laravel/tree/12.x/routes) |
| **Controller** | Penangan permintaan (*request handler*) | Mengambil masukan HTTP, mengoordinasikan pekerjaan aplikasi, lalu mengembalikan respons. | Controller MVC atau handler pada framework web lain. | [Controller](https://github.com/laravel/framework/blob/12.x/src/Illuminate/Routing/Controller.php) · [dispatcher](https://github.com/laravel/framework/blob/12.x/src/Illuminate/Routing/ControllerDispatcher.php) |
| **Middleware** | Rantai pemrosesan permintaan dan respons | Melakukan pemeriksaan lintas-potong sebelum atau sesudah penangan, misalnya autentikasi, sesi, atau pembatasan laju. | Middleware WSGI/ASGI, Symfony HttpKernel middleware, Express middleware. | [HTTP middleware](https://github.com/laravel/framework/tree/12.x/src/Illuminate/Foundation/Http/Middleware) · [pipeline](https://github.com/laravel/framework/blob/12.x/src/Illuminate/Pipeline/Pipeline.php) |
| **Service container** | Kontainer IoC/DI (*dependency injection*) | Membuat dan menyediakan objek beserta dependensinya agar kelas tidak perlu mengelola seluruh proses konstruksi sendiri. | Symfony DependencyInjection Container, .NET DI container, Spring IoC container. | [Container](https://github.com/laravel/framework/blob/12.x/src/Illuminate/Container/Container.php) |
| **Service provider** | Modul registrasi dan bootstrap layanan | Mendaftarkan binding atau konfigurasi layanan saat aplikasi dimulai. | Modul konfigurasi dependency injection atau *application module*; tidak selalu ada padanan satu kelas langsung. | [ServiceProvider](https://github.com/laravel/framework/blob/12.x/src/Illuminate/Support/ServiceProvider.php) |
| **Facade** | Proksi antarmuka ringkas ke layanan | Menyediakan pemanggilan API yang ringkas sementara layanan dasarnya diambil dari container. Ini bukan berarti layanan tersebut benar-benar hanya berupa metode statis. | *Static proxy* atau *service locator façade*; pendekatan ini berbeda dari injeksi dependensi langsung. | [Facade dasar](https://github.com/laravel/framework/blob/12.x/src/Illuminate/Support/Facades/Facade.php) · [facade Laravel](https://github.com/laravel/framework/tree/12.x/src/Illuminate/Support/Facades) |
| **Migration** | Versioning dan evolusi skema basis data | Mencatat perubahan tabel dan indeks sebagai kode agar dapat diterapkan secara berurutan di berbagai lingkungan. | Django migrations, Alembic, Rails migrations. | [Migrations](https://github.com/laravel/framework/tree/12.x/src/Illuminate/Database/Migrations) |
| **Seeder** | Pengisi data awal (*data seeding*) | Memasukkan data dasar, referensi, atau data contoh ke basis data. | Seed script atau fixture loader pada framework lain. | [Seeder](https://github.com/laravel/framework/blob/12.x/src/Illuminate/Database/Seeder.php) |
| **Model factory** | Pabrik objek dan pembuat data uji | Menghasilkan model dengan atribut contoh untuk pengujian atau proses seeding. | Factory Boy pada Python; factory library dalam pengujian. | [Eloquent factories](https://github.com/laravel/framework/tree/12.x/src/Illuminate/Database/Eloquent/Factories) |
| **Form Request** | Objek permintaan khusus yang menggabungkan validasi dan otorisasi | Menentukan aturan masukan serta izin untuk suatu bentuk permintaan sebelum controller menjalankan pekerjaan utamanya. | DTO/command object dengan validator dan pemeriksaan otorisasi; penggabungannya bergantung pada framework. | [FormRequest](https://github.com/laravel/framework/blob/12.x/src/Illuminate/Foundation/Http/FormRequest.php) |
| **Validation** | Validasi masukan dan batas data | Memastikan data memiliki bentuk dan nilai yang diperbolehkan sebelum dipakai atau disimpan. | Validator berbasis skema, form validation, atau request validation. | [Validation](https://github.com/laravel/framework/tree/12.x/src/Illuminate/Validation) |
| **Gate dan Policy** | Otorisasi berbasis kemampuan atau kebijakan sumber daya | Menjawab apakah aktor boleh melakukan tindakan; Policy mengelompokkan aturan berdasarkan model atau sumber daya. | Access-control policy, permission checker, authorization voter. | [Access control](https://github.com/laravel/framework/tree/12.x/src/Illuminate/Auth/Access) |
| **Collection** | Abstraksi koleksi dan pipeline transformasi data | Mengolah larik atau kumpulan hasil dengan operasi seperti pemetaan, penyaringan, dan pengelompokan. | JavaScript array methods, Java Streams, LINQ, koleksi framework lain. | [Collection](https://github.com/laravel/framework/blob/12.x/src/Illuminate/Collections/Collection.php) |
| **Query Builder** | Pembuat kueri SQL berantai (*fluent SQL builder*) | Menyusun kueri melalui API bertipe metode tanpa menulis seluruh SQL sebagai string. | Knex.js, SQLAlchemy Core, Doctrine DBAL QueryBuilder. | [Query Builder](https://github.com/laravel/framework/blob/12.x/src/Illuminate/Database/Query/Builder.php) |
| **Job** | Unit pekerjaan atau perintah aplikasi | Mengemas satu pekerjaan yang dapat dijalankan segera atau dikirim untuk pemrosesan latar. | Task, command, atau background work item. | [Bus dispatcher](https://github.com/laravel/framework/blob/12.x/src/Illuminate/Bus/Dispatcher.php) · [ShouldQueue contract](https://github.com/laravel/framework/blob/12.x/src/Illuminate/Contracts/Queue/ShouldQueue.php) |
| **Queue** | Antrean pekerjaan latar | Menyimpan pekerjaan untuk diproses worker di luar alur respons utama, sesuai driver dan konfigurasi. | Celery/RQ, Sidekiq, message queue dengan consumer. | [Queue](https://github.com/laravel/framework/tree/12.x/src/Illuminate/Queue) |
| **Event dan Listener** | Pola *publish-subscribe* atau pengiriman peristiwa | Event menyatakan sesuatu terjadi; listener bereaksi, sehingga pemicu dan tindak lanjut dapat dipisahkan. | Event bus, domain event handler, pub/sub subscriber. | [Events](https://github.com/laravel/framework/tree/12.x/src/Illuminate/Events) |
| **Observer Eloquent** | Pengamat siklus hidup model | Mengelompokkan reaksi terhadap kejadian model seperti dibuat, diperbarui, atau dihapus. | ORM lifecycle callback atau entity listener. | [Eloquent model events](https://github.com/laravel/framework/blob/12.x/src/Illuminate/Database/Eloquent/Concerns/HasEvents.php) |
| **Notification** | Abstraksi pengiriman pemberitahuan multi-kanal | Menyiapkan pemberitahuan yang dapat dikirim melalui kanal yang dikonfigurasi, seperti email atau basis data. | Notification service, notifier, atau adapter kanal pesan. | [Notifications](https://github.com/laravel/framework/tree/12.x/src/Illuminate/Notifications) |
| **Storage / filesystem disk** | Abstraksi penyimpanan berkas | Mengakses penyimpanan lokal atau layanan berkas melalui antarmuka dan disk yang dikonfigurasi. | Filesystem abstraction, storage adapter, object storage client. | [Filesystem](https://github.com/laravel/framework/tree/12.x/src/Illuminate/Filesystem) |
| **Cache** | Penyimpanan sementara dengan kunci dan masa berlaku | Menghindari pekerjaan atau pembacaan sumber data yang berulang dengan menyimpan hasil sementara. | Redis/Memcached client, cache API framework. | [Cache](https://github.com/laravel/framework/tree/12.x/src/Illuminate/Cache) |
| **Session** | Penyimpanan keadaan antarpermintaan | Mempertahankan data pengguna antarpermintaan HTTP yang secara dasar bersifat terpisah. | Cookie session atau server-side session middleware. | [Session](https://github.com/laravel/framework/tree/12.x/src/Illuminate/Session) |
| **Broadcasting** | Distribusi event waktu nyata ke klien | Meneruskan event aplikasi ke kanal realtime melalui driver yang didukung dan dapat diotorisasi. | WebSocket pub/sub atau server-sent event integration. | [Broadcasting](https://github.com/laravel/framework/tree/12.x/src/Illuminate/Broadcasting) |
| **API Resource** | Serializer atau lapisan representasi respons | Mengubah model atau data menjadi struktur respons API yang terkontrol. | Serializer, schema-based response, DTO/transformer. | [HTTP Resources](https://github.com/laravel/framework/tree/12.x/src/Illuminate/Http/Resources) |
| **Task Scheduler** | Penjadwal pekerjaan berulang | Menyatakan jadwal tugas aplikasi dan menjalankannya melalui mekanisme scheduler. | Cron job, scheduler framework, job terjadwal. | [Scheduling](https://github.com/laravel/framework/tree/12.x/src/Illuminate/Console/Scheduling) |
| **Artisan command** | Perintah aplikasi yang dapat dijalankan lewat terminal | Mengemas operasi CLI khusus aplikasi, misalnya sinkronisasi data atau pemeliharaan. | Management command Django, Symfony command, Rake task. | [Command](https://github.com/laravel/framework/blob/12.x/src/Illuminate/Console/Command.php) |
| **`.env` dan konfigurasi** | Konfigurasi berbasis lingkungan (*environment-based configuration*) | Memisahkan nilai lingkungan seperti kredensial dan URL layanan dari kode aplikasi. | Environment variables dan config files pada deployment platform atau framework lain. | [Environment loader](https://github.com/laravel/framework/blob/12.x/src/Illuminate/Foundation/Bootstrap/LoadEnvironmentVariables.php) · [`.env.example` skeleton](https://github.com/laravel/laravel/blob/12.x/.env.example) |

## Source Code per Fiture

- **Eloquent** (https://github.com/laravel/framework/tree/12.x/src/Illuminate/Database/Eloquent)
- **Blade** (https://github.com/laravel/framework/blob/12.x/src/Illuminate/View/Compilers/BladeCompiler.php)
- **`php artisan` / Artisan** (https://github.com/laravel/framework/tree/12.x/src/Illuminate/Console) · [titik masuk CLI aplikasi](https://github.com/laravel/laravel/blob/12.x/artisan)
- **Routing / routes** (https://github.com/laravel/framework/blob/12.x/src/Illuminate/Routing/Router.php) · [direktori routes skeleton](https://github.com/laravel/laravel/tree/12.x/routes)
- **Controller** (https://github.com/laravel/framework/blob/12.x/src/Illuminate/Routing/Controller.php) · [dispatcher](https://github.com/laravel/framework/blob/12.x/src/Illuminate/Routing/ControllerDispatcher.php)
- **Middleware** (https://github.com/laravel/framework/tree/12.x/src/Illuminate/Foundation/Http/Middleware) · [pipeline](https://github.com/laravel/framework/blob/12.x/src/Illuminate/Pipeline/Pipeline.php)
- **Service container** (https://github.com/laravel/framework/blob/12.x/src/Illuminate/Container/Container.php)
- **Service provider** (https://github.com/laravel/framework/blob/12.x/src/Illuminate/Support/ServiceProvider.php)
- **Facade** (https://github.com/laravel/framework/blob/12.x/src/Illuminate/Support/Facades/Facade.php) · [facade Laravel](https://github.com/laravel/framework/tree/12.x/src/Illuminate/Support/Facades)
- **Migration** (https://github.com/laravel/framework/tree/12.x/src/Illuminate/Database/Migrations)
- **Seeder** (https://github.com/laravel/framework/blob/12.x/src/Illuminate/Database/Seeder.php)
- **Model factory** (https://github.com/laravel/framework/tree/12.x/src/Illuminate/Database/Eloquent/Factories)
- **Form Request** (https://github.com/laravel/framework/blob/12.x/src/Illuminate/Foundation/Http/FormRequest.php)
- **Validation** (https://github.com/laravel/framework/tree/12.x/src/Illuminate/Validation)
- **Gate dan Policy** (https://github.com/laravel/framework/tree/12.x/src/Illuminate/Auth/Access)
- **Collection** (https://github.com/laravel/framework/blob/12.x/src/Illuminate/Collections/Collection.php)
- **Query Builder** (https://github.com/laravel/framework/blob/12.x/src/Illuminate/Database/Query/Builder.php)
- **Job** (https://github.com/laravel/framework/blob/12.x/src/Illuminate/Bus/Dispatcher.php) · [ShouldQueue contract](https://github.com/laravel/framework/blob/12.x/src/Illuminate/Contracts/Queue/ShouldQueue.php)
- **Queue** (https://github.com/laravel/framework/tree/12.x/src/Illuminate/Queue)
- **Event dan Listener** (https://github.com/laravel/framework/tree/12.x/src/Illuminate/Events)
- **Observer Eloquent** (https://github.com/laravel/framework/blob/12.x/src/Illuminate/Database/Eloquent/Concerns/HasEvents.php)
- **Notification** (https://github.com/laravel/framework/tree/12.x/src/Illuminate/Notifications)
- **Storage / filesystem disk** (https://github.com/laravel/framework/tree/12.x/src/Illuminate/Filesystem)
- **Cache** (https://github.com/laravel/framework/tree/12.x/src/Illuminate/Cache)
- **Session** (https://github.com/laravel/framework/tree/12.x/src/Illuminate/Session)
- **Broadcasting** (https://github.com/laravel/framework/tree/12.x/src/Illuminate/Broadcasting)
- **API Resource** (https://github.com/laravel/framework/tree/12.x/src/Illuminate/Http/Resources)
- **Task Scheduler** (https://github.com/laravel/framework/tree/12.x/src/Illuminate/Console/Scheduling)
- **Artisan command** (https://github.com/laravel/framework/blob/12.x/src/Illuminate/Console/Command.php)
- **`.env` dan konfigurasi** 
    - (https://github.com/laravel/framework/blob/12.x/src/Illuminate/Foundation/Bootstrap/LoadEnvironmentVariables.php)
    - (https://github.com/laravel/laravel/blob/12.x/.env.example)

## Contoh Cara Membaca Padanan

### Eloquent bukan sekadar “database”

Basis data adalah sistem penyimpanannya. Eloquent adalah lapisan ORM yang membantu kode aplikasi berinteraksi dengan data tersebut melalui model. Kueri tetap perlu dipahami, terutama untuk relasi, transaksi, performa, dan pemuatan data.

### Blade bukan seluruh frontend

Blade adalah mesin templat untuk merender tampilan di server. Ia dapat menjadi bagian dari antarmuka aplikasi, tetapi tidak otomatis menggantikan seluruh kebutuhan JavaScript atau pola frontend interaktif.

### Artisan bukan hanya generator

Artisan menyediakan lingkungan perintah untuk menjalankan tugas framework dan perintah buatan aplikasi. Pembuatan kode hanyalah salah satu kegunaannya.

### Facade bukan bukti bahwa dependensi tidak ada

Facade membuat akses layanan tampak seperti pemanggilan statis. Di Laravel, facade umumnya menjadi proksi menuju objek layanan dalam container. Untuk memahami ketergantungan dan memudahkan pengujian, tetap telusuri layanan yang mendasarinya.

## Diagram Hubungan Istilah

```mermaid
flowchart LR
    CLI["CLI umum"] --> Artisan["Artisan Laravel"]
    Templating["Mesin templat"] --> Blade["Blade"]
    ORM["ORM / Active Record"] --> Eloquent["Eloquent"]
    DI["IoC / DI container"] --> Container["Service container"]
    Routing["Pemetaan URL ke handler"] --> Routes["Laravel routes"]
    Pipeline["Pipeline request / response"] --> Middleware["Middleware"]
    Schema["Versioning skema"] --> Migration["Migration"]
    Async["Pekerjaan latar"] --> Queue["Queue + Job"]
    Events["Publish-subscribe"] --> EventListener["Event + Listener"]
```

## Cara Memakai Peta Ini

1. Kenali nama Laravel yang muncul di kode atau dokumentasi.
2. Cocokkan nama itu dengan kategori umum pada tabel.
3. Pahami tanggung jawabnya dalam alur aplikasi sebelum mempelajari API spesifik Laravel.
4. Jika berpindah framework, cari komponen yang menjalankan tanggung jawab serupa; jangan mengharapkan struktur kelas atau sintaks yang identik.
5. Periksa dokumentasi versi proyek untuk detail perilaku dan konfigurasi.

## Bacaan Lanjutan

- [Dokumentasi Laravel 12.x](https://laravel.com/docs/12.x)
- [Eloquent ORM](https://laravel.com/docs/12.x/eloquent)
- [Blade Templates](https://laravel.com/docs/12.x/blade)
- [Artisan Console](https://laravel.com/docs/12.x/artisan)
- [Service Container](https://laravel.com/docs/12.x/container)
- [Service Providers](https://laravel.com/docs/12.x/providers)
- [Migrations](https://laravel.com/docs/12.x/migrations)
- [Queues](https://laravel.com/docs/12.x/queues)
- [Events](https://laravel.com/docs/12.x/events)
- [[laravel/glossary/index|Glosarium Laravel]]
- [[laravel/laravel|Laravel]]

