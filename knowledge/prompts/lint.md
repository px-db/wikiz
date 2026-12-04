# Prompt Lint — Audit Kualitas & Saran Perbaikan

Saat melakukan audit kesehatan wiki (`wikiz lint`), prioritaskan temuan dalam urutan berikut:

1. Pelanggaran kontrak *frontmatter* OKF (`id`, `title`, `type`, `status`, `confidence`, `tags`, `created_at`, `updated_at`, `sources`, `relations`).
2. Tautan `[[wikilinks]]` rusak yang tidak memiliki halaman target valid.
3. Klaim atau halaman berstatus `disputed` yang memerlukan verifikasi manusia atau rekonsiliasi lintas sumber.
4. Halaman yatim (*orphan pages*) tanpa tautan masuk dan tanpa sisi relasi di `knowledge/okf/relations/`.
5. Kandidat penggabungan (*merge*) apabila dua halaman memiliki kemiripan judul atau *tag* yang tinggi.
