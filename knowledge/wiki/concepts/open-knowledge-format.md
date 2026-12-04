---
id: okf:concept:open-knowledge-format
title: Open Knowledge Format (OKF)
type: concept
status: verified
confidence: 0.95
tags:
  - okf
  - metadata
  - markdown
  - knowledge-base
created_at: "2026-12-04T13:00:00Z"
updated_at: "2026-12-04T13:00:00Z"
sources:
  - path: raw/okf-overview.md
    title: Open Knowledge Format (OKF) — Ringkasan Spesifikasi
    credibility: high
relations:
  - target: okf:concept:llm-wiki
    type: relates_to
    note: OKF menyediakan struktur frontmatter dan bundel yang melengkapi alur kerja LLM Wiki
  - target: okf:guide:alur-kerja-wikiz
    type: implements
    note: Kontrak skema OKF diterapkan secara otomatis dalam alur kerja Wikiz
---

## Ringkasan

**Open Knowledge Format (OKF)** adalah spesifikasi terbuka dan ringan berbasis berkas Markdown dengan *YAML frontmatter* untuk membangun basis pengetahuan yang mudah dibaca oleh manusia maupun agen AI.

## Pilar Utama

- **Ramah Git dan Teks Datar**: Seluruh pengetahuan disimpan dalam berkas teks biasa tanpa ketergantungan pada basis data biner tertutup.
- **Metadata Provenance & Kepercayaan**: Setiap halaman mencatat sumber rujukan (`sources`), status siklus hidup (`status`), dan tingkat keyakinan (`confidence`).
- **Konvensi Bundel Standar**: Menggunakan `index.md` sebagai peta navigasi topik dan `log.md` sebagai catatan riwayat perubahan.

## Keterkaitan dengan Wikiz

Di dalam proyek ini, OKF dipadukan dengan pola [[llm-wiki|LLM Wiki]] sehingga setiap halaman konsep maupun panduan selalu memiliki struktur tervalidasi. Lihat panduan operasional di [[alur-kerja-wikiz|Alur Kerja Wikiz]].
