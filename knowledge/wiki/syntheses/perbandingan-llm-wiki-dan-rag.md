---
id: okf:synthesis:perbandingan-llm-wiki-dan-rag
title: Perbandingan LLM Wiki dan RAG Tradisional
type: synthesis
status: active
confidence: 0.88
tags:
  - sintesis
  - llm-wiki
  - rag
  - arsitektur
created_at: "2026-12-04T13:00:00Z"
updated_at: "2026-12-04T13:00:00Z"
sources:
  - path: raw/karpathy-llm-wiki.md
    title: LLM Wiki Pattern (Andrej Karpathy)
    credibility: high
  - path: raw/okf-overview.md
    title: Open Knowledge Format (OKF) — Ringkasan Spesifikasi
    credibility: high
relations:
  - target: okf:concept:llm-wiki
    type: extends
    note: Memperluas pembahasan keunggulan LLM Wiki dibandingkan RAG biasa
  - target: okf:concept:open-knowledge-format
    type: depends_on
    note: Memanfaatkan metadata OKF untuk penelusuran terstruktur
---

## Ringkasan

Sintesis ini membandingkan pola [[llm-wiki|LLM Wiki]] yang diperkaya metadata [[open-knowledge-format|OKF]] dengan pendekatan *Retrieval-Augmented Generation* (RAG) konvensional.

## Perbandingan Utama

| Aspek | RAG Tradisional | Wikiz (OKF + LLM Wiki) |
| :--- | :--- | :--- |
| **Waktu Kompilasi Pengetahuan** | Saat kueri dijalankan (*query-time chunking*) | Saat `ingest` berlangsung (inkremental & persisten) |
| **Media Penyimpanan** | Basis data vektor (*embeddings*) | Berkas Markdown + YAML OKF ramah Git |
| **Audit & Provenance** | Sulit melacak evolusi klaim | Tercatat eksplisit di `sources`, `status`, `confidence`, dan `log.md` |
| **Pengetahuan Lintas Dokumen** | Terbatas pada *top-k chunk* | Terhubung eksplisit lewat `[[wikilinks]]` dan graf relasi OKF |

## Kesimpulan

Pendekatan Wikiz unggul untuk basis pengetahuan jangka panjang yang menuntut keterlacakan (*auditability*), kolaborasi berbasis Git, serta pembaruan konsep yang terakumulasi dari waktu ke waktu. Lihat [[alur-kerja-wikiz|Alur Kerja Wikiz]] untuk langkah implementasinya.
