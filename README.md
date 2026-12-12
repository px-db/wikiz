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
├── st/                  # Aplikasi simulasi interaktif berbasis Streamlit
│   ├── .streamlit/      # Konfigurasi tema dual light/dark Streamlit
│   ├── app_pages/       # Halaman simulasi (Wiki/OKF, Self-Attention, Kuantisasi Sub-1-Bit)
│   ├── sim_utils.py     # Modul komputasi simulasi & pemuat snapshot Wikiz
│   └── streamlit_app.py # Entrypoint multi-halaman Streamlit (`st.navigation`)
└── tests/               # Unit test dan fixture data sampel
```

## Memulai Cepat

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
# Memasang termasuk dukungan simulasi interaktif Streamlit
pip install -e ".[dev,st]"
```

### Simulasi Interaktif (`st/`)

Folder `st/` menyediakan antarmuka web **Streamlit** berbahasa Indonesia untuk mengeksplorasi basis pengetahuan Wikiz dan mensimulasikan konsep inti dari makalah yang telah diserap:

1. **Eksplorasi Wiki & OKF (`st/app_pages/wiki_explorer.py`)**: Pencarian hibrida (skor leksikal + ekspansi graf OKF 1-hop), visualisasi graf relasi entitas OKF interaktif, pembaca halaman Markdown, serta laporan `wikiz lint` dan `log.md`.
2. **Simulasi Self-Attention (`st/app_pages/attention_sim.py`)**: Perbandingan *heatmap* bobot *Scaled* vs *Unscaled Dot-Product Attention*, *causal masking*, serta eksperimen hiperparameter *temperature*, *top-k*, dan *top-p*.
3. **Simulasi Kuantisasi Sub-1-Bit (`st/app_pages/quantization_sim.py`)**: Simulasi langsung penyelarasan geometri laten **LittleBit-2** (**Joint-ITQ** vs Rotasi Acak vs SVD standar), kurva *Spectral Break-Even Condition*, serta kalkulator kebutuhan VRAM dan reduksi KV-cache.

Menjalankan aplikasi simulasi:

```bash
streamlit run st/streamlit_app.py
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
