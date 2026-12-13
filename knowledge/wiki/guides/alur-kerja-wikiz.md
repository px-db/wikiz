---
id: okf:guide:alur-kerja-wikiz
title: Alur Kerja Wikiz
type: guide
status: active
confidence: 0.90
tags:
  - panduan
  - cli
  - ingest
  - lint
created_at: "2026-12-04T13:00:00Z"
updated_at: "2026-12-04T13:00:00Z"
sources:
  - path: raw/okf-overview.md
    title: Open Knowledge Format (OKF) — Ringkasan Spesifikasi
    credibility: high
  - path: raw/karpathy-llm-wiki.md
    title: LLM Wiki Pattern (Andrej Karpathy)
    credibility: high
relations:
  - target: okf:concept:open-knowledge-format
    type: depends_on
    note: Bergantung pada skema frontmatter dan entitas OKF
  - target: okf:concept:llm-wiki
    type: implements
    note: Mengimplementasikan siklus ingest, query, dan lint dari pola LLM Wiki
---

## Ringkasan

Panduan ini menjelaskan siklus kerja harian untuk memelihara basis pengetahuan **Wikiz** menggunakan perintah CLI maupun agen AI.

## Langkah Operasional

1. **Tambahkan Sumber Mentah**: Letakkan berkas baru (`.md`, `.txt`) ke `knowledge/raw/`. Jangan ubah berkas yang sudah ada di folder ini.
2. **Jalankan Ingest**:
   - Mode LLM: `wikiz ingest`
   - Mode offline deterministik (tanpa API key): `wikiz ingest --offline`
3. **Sinkronkan Lapisan OKF & Indeks**:
   - `wikiz sync-okf` untuk mengekstrak entitas & graf relasi ke `knowledge/okf/`.
   - `wikiz build-index` untuk memperbarui peta topik di `knowledge/wiki/index.md`.
4. **Lakukan Query & Simpan Sintesis**:
   - `wikiz query "pertanyaan anda" --save-synthesis`
5. **Audit Kesehatan Wiki**:
   - `wikiz lint` untuk memeriksa skema OKF, mendeteksi `[[wikilinks]]` rusak, halaman yatim, dan klaim `disputed`.

## Rujukan

- [[open-knowledge-format|Open Knowledge Format (OKF)]]
- [[llm-wiki|Pola LLM Wiki (Andrej Karpathy)]]
