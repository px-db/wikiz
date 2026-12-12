# Log Kronologis Wikiz

> Catatan kronologis *append-only* untuk seluruh operasi `ingest`, `query`, `sync-okf`, dan `lint`.

## [2026-12-04T13:00:00Z] INIT — Inisialisasi Basis Pengetahuan Wikiz
- Menambahkan 2 sumber mentah awal ke `knowledge/raw/` (`okf-overview.md`, `karpathy-llm-wiki.md`).
- Mengompilasi 4 halaman wiki awal dalam Bahasa Indonesia:
  - `concepts/open-knowledge-format.md`
  - `concepts/llm-wiki.md`
  - `guides/alur-kerja-wikiz.md`
  - `syntheses/perbandingan-llm-wiki-dan-rag.md`
- Membangun `knowledge/wiki/index.md` dan menyinkronkan lapisan `knowledge/okf/`.


## [2026-12-04T14:48:00Z] INGEST — Penyerapan 4 Makalah arXiv (Transformer, Transformer Explainer, LittleBit, LittleBit-2)
- Sumber diproses dari `knowledge/raw/` (tanpa modifikasi berkas mentah):
  - `raw/arXiv-1706.03762v7/` (*Attention Is All You Need*)
  - `raw/arXiv-2408.04619v2/` (*Transformer Explainer*)
  - `raw/arXiv-2506.13771v5/` (*LittleBit*)
  - `raw/arXiv-2603.00042v2/` (*LittleBit-2*)
- Halaman wiki baru dalam Bahasa Indonesia:
  - `concepts/arsitektur-transformer.md`
  - `concepts/mekanisme-self-attention.md`
  - `concepts/transformer-explainer.md`
  - `concepts/kuantisasi-sub-1-bit.md`
  - `concepts/littlebit.md`
  - `concepts/littlebit-2.md`
  - `syntheses/evolusi-transformer-ke-kuantisasi-sub-1-bit.md`
- Menyinkronkan 11 entitas dan graf relasi OKF ke `knowledge/okf/`, membangun ulang `knowledge/wiki/index.md`, dan memverifikasi dengan `wikiz lint --strict`.

## [2026-12-12T11:14:00Z] LINT — Memperbaiki jalur sumber setelah pemindahan folder
- Memperbarui `sources.path` pada halaman Transformer, Self-Attention, Transformer Explainer, LittleBit, LittleBit-2, Kuantisasi Sub-1-Bit, dan sintesis terkait agar menunjuk ke `raw/papers/`.
- Memverifikasi perubahan dengan `wikiz lint`; seluruh peringatan `MISSING_RAW_SOURCE` telah hilang.
