# Arsitektur Wikiz

**Wikiz** dirancang sebagai basis pengetahuan (*knowledge base*) berbasis berkas teks datar (*plain-text*) yang mudah diaudit melalui Git, namun cukup terstruktur untuk diolah secara otomatis oleh agen LLM maupun skrip deterministik.

## Landasan Konsep

Wikiz menggabungkan dua gagasan utama:

1. **Open Knowledge Format (OKF)**: Spesifikasi berbasis Markdown + *YAML frontmatter* yang menekankan struktur minimal, metadata provenance (`sources`), status siklus hidup (`status`), tingkat keyakinan (`confidence`), serta konvensi berkas indeks (`index.md`) dan log (`log.md`).
2. **Pola LLM Wiki (Andrej Karpathy)**: Pendekatan manajemen pengetahuan di mana sumber mentah bersifat *read-only*, sementara agen LLM secara inkremental mengompilasi dan memelihara jaringan halaman wiki yang saling tertaut, alih-alih melakukan *chunking* RAG ulang di setiap pertanyaan.

## Aliran Data

```text
[knowledge/raw/] (Tak diubah)
       │
       ▼  (1. wikiz ingest)
[Ekstraksi Entitas & Konsep (LLM / Offline Parser)]
       │
       ├──► [knowledge/wiki/concepts|guides|syntheses/*.md] (Bahasa Indonesia + Frontmatter OKF)
       │         │
       │         ▼  (2. wikiz sync-okf)
       └──► [knowledge/okf/entities/*.yaml & relations/graph.yaml]
                 │
                 ▼  (3. wikiz build-index)
            [knowledge/wiki/index.md + log.md]
                 │
                 ▼  (4. wikiz query / wikiz lint)
            [Sintesis Baru / Laporan Audit Kesehatan]
```

## Komponen Paket (`src/wikiz/`)

| Modul | Tanggung Jawab |
| :--- | :--- |
| `config.py` | Memuat pengaturan proyek dari `.env` dan argumen CLI. |
| `models.py` | Model data Pydantic untuk *frontmatter* OKF, entitas, relasi, dan hasil audit. |
| `llm.py` | Antarmuka `litellm` dengan dukungan *fallback* deterministik saat `--offline`. |
| `ingest/` | Pembaca berkas `raw/`, pelacak *hash* sumber terproses, dan ekstraktor konsep/relasi. |
| `okf/` | Validator JSON Schema, serializer YAML, serta sinkronisasi dua arah Wiki ↔ OKF. |
| `wiki/` | Penulis/pembaru Markdown Bahasa Indonesia, ekstraktor `[[wikilinks]]`, pembangun `index.md`, pencatat `log.md`, dan mesin `lint`. |
| `retrieval/` | Pencari hibrida (skor leksikal + ekspansi tetangga graf OKF) dan generator jawaban/sintesis. |
| `cli.py` | Antarmuka baris perintah berbasis `typer`. |
