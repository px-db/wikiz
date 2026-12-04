---
id: okf:concept:llm-wiki
title: Pola LLM Wiki (Andrej Karpathy)
type: concept
status: verified
confidence: 0.94
tags:
  - llm-wiki
  - karpathy
  - knowledge-engineering
  - markdown
created_at: "2026-12-04T13:00:00Z"
updated_at: "2026-12-04T13:00:00Z"
sources:
  - path: raw/karpathy-llm-wiki.md
    title: LLM Wiki Pattern (Andrej Karpathy)
    credibility: high
relations:
  - target: okf:concept:open-knowledge-format
    type: relates_to
    note: LLM Wiki menggunakan struktur OKF untuk menstandarkan metadata halaman
  - target: okf:synthesis:perbandingan-llm-wiki-dan-rag
    type: derived_from
    note: Menjadi dasar perbandingan antara pendekatan LLM Wiki dan RAG tradisional
---

## Ringkasan

**Pola LLM Wiki** yang diperkenalkan oleh Andrej Karpathy adalah pendekatan pengelolaan basis pengetahuan di mana agen LLM secara aktif dan inkremental mengompilasi sumber mentah menjadi halaman wiki Markdown yang saling terhubung.

## Mekanisme Inti

1. **Lapisan Sumber Mentah (`raw/`) yang Imutabel**: Artikel, transkrip, dan catatan awal disimpan apa adanya dan tidak pernah dimodifikasi oleh alur pemeliharaan wiki.
2. **Kompilasi Pengetahuan Inkremental**: Alih-alih melakukan pemotongan (*chunking*) ulang dokumen setiap kali ada pertanyaan, LLM memproses sumber baru sekali lalu memperbarui halaman wiki, indeks, serta tautan `[[wikilinks]]`.
3. **Tiga Operasi Utama**: `ingest` untuk menyerap sumber baru, `query` untuk menjawab pertanyaan dan menyimpan sintesis, serta `lint` untuk menjaga konsistensi wiki.

## Halaman Terkait

- [[open-knowledge-format|Open Knowledge Format (OKF)]]
- [[perbandingan-llm-wiki-dan-rag|Perbandingan LLM Wiki dan RAG Tradisional]]
- [[alur-kerja-wikiz|Alur Kerja Wikiz]]
