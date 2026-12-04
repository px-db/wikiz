# Prompt Rekonsiliasi — Pembaruan Halaman Wiki Eksisting

Saat konsep yang diekstrak dari sumber baru sudah memiliki halaman di `knowledge/wiki/`, gabungkan pengetahuan baru secara hati-hati:

1. **Pertahankan Bahasa Indonesia** yang konsisten pada seluruh bagian halaman.
2. **Jangan hapus daftar `sources` lama**; tambahkan sumber baru ke daftar `sources`.
3. **Deteksi kontradiksi**: Jika sumber baru bertentangan dengan klaim sebelumnya, ubah `status` menjadi `disputed`, turunkan `confidence` (< 0.6), dan tambahkan bagian `## Klaim Bertentangan` yang memaparkan kedua sisi beserta sumber masing-masing.
4. **Perbarui `updated_at`** ke timestamp ISO-8601 UTC terkini dan tambahkan `[[wikilinks]]` baru jika relevan.
