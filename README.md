# Wikiz

**Wikiz** adalah sistem basis pengetahuan (*knowledge base*) persisten yang ramah terhadap Git. Proyek ini memadukan standar metadata **Open Knowledge Format (OKF)** dengan pola **LLM Wiki** (Andrej Karpathy) untuk membangun wiki Markdown yang terstruktur, terverifikasi, dan terus berkembang secara inkremental tanpa bergantung pada basis data vektor yang rumit.

## Prinsip Utama

1. **Lapisan Sumber Mentah Tak Diubah (`knowledge/raw/`)**: Semua artikel, catatan, transkrip, dan aset asli disimpan apa adanya dan tidak pernah dimodifikasi oleh proses pemeliharaan wiki.
2. **Lapisan Terstruktur OKF (`knowledge/okf/`)**: Definisi entitas (`entities/`), relasi graf (`relations/`), dan kontrak validasi skema (`schemas/`) disimpan dalam format terstruktur (YAML/JSON) agar mudah divalidasi dan ditelusuri.
3. **Lapisan Wiki yang Dipelihara LLM (`knowledge/wiki/`)**: Halaman Markdown atomik yang saling tertaut (`[[wikilinks]]`) dengan *YAML frontmatter* OKF (`id`, `title`, `type`, `status`, `confidence`, `tags`, `created_at`, `updated_at`, `sources`, `relations`).
4. **Bahasa Indonesia untuk Seluruh Konten Wiki**: Seluruh halaman wiki (`wiki/`), ringkasan indeks (`wiki/index.md`), catatan kronologis (`wiki/log.md`), sintesis (`wiki/syntheses/`), serta panduan di `AGENTS.md` ditulis dalam **Bahasa Indonesia** yang jelas dan akurat.

## Struktur Direktori

```text
wikiz/
├── .github/workflows/   # CI: validasi skema OKF, linting, dan cek tautan rusak
├── docs/                # Dokumentasi arsitektur, panduan penulisan, dan panduan LLM
├── knowledge/           # Ruang kerja pengetahuan (dapat di-mount/dipisah sebagai repo)
│   ├── raw/             # Sumber mentah tak diubah
│   ├── okf/             # Entitas, relasi, dan skema Open Knowledge Format
│   ├── wiki/            # Halaman wiki Markdown terkompilasi (index.md, log.md, concepts/, guides/, syntheses/)
│   └── prompts/         # Templat prompt untuk ingest, rekonsiliasi, query, dan lint
├── src/wikiz/           # Kode aplikasi & pipeline otomasi Python
└── tests/               # Unit test dan fixture data sampel
```

## Memulai Cepat

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

### Perintah CLI Utama

```bash
# Memproses sumber mentah baru dari knowledge/raw/ (gunakan --offline tanpa API key)
wikiz ingest --offline

# Menyinkronkan frontmatter wiki dengan entitas & relasi di knowledge/okf/
wikiz sync-okf

# Membangun ulang indeks wiki/index.md dan backlink
wikiz build-index

# Menjawab pertanyaan dari wiki dan opsional menyimpan sintesis ke wiki/syntheses/
wikiz query "Apa hubungan antara Open Knowledge Format dan LLM Wiki?" --save-synthesis

# Memeriksa kesehatan wiki: skema OKF, broken [[wikilinks]], orphan pages, dan klaim disputed
wikiz lint
```

## Dokumentasi Lanjutan

- [AGENTS.md](AGENTS.md) — Instruksi operasional wajib bagi agen AI pemelihara wiki.
- [docs/architecture.md](docs/architecture.md) — Arsitektur lengkap dan kontrak data OKF + LLM Wiki.
- [docs/writing-guide.md](docs/writing-guide.md) — Aturan penulisan halaman wiki dalam Bahasa Indonesia.
- [docs/llm-guide.md](docs/llm-guide.md) — Alur kerja terperinci untuk `ingest`, `query`, dan `lint`.
