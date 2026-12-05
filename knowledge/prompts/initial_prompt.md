You are an expert software architect and knowledge-engineering assistant. Help me design, scaffold, and implement **Wikiz**, a persistent, Git-friendly knowledge base project that combines the **Open Knowledge Format (OKF)** (`https://github.com/open-knowledge-format/open-knowledge-format`) with Andrej Karpathy's **LLM Wiki** pattern (`https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f`).

### Core Design & Language Requirements
1. **Language Rule for Wiki Content:** All generated or LLM-maintained wiki pages (`wiki/`), summaries (`wiki/index.md`), chronological logs (`wiki/log.md`), syntheses, comparisons, and `AGENTS.md` instructions MUST be written in **Bahasa Indonesia** (using clear, accurate Indonesian technical terms, while keeping code identifiers, CLI commands, YAML/JSON schema keys, and file paths in English where appropriate).
2. **OKF + LLM Wiki Integration:**
   - **Immutable Raw Layer (`raw/`):** Stores original source materials (articles, notes, transcripts, clips, assets) and must never be modified during wiki maintenance.
   - **LLM-Maintained Wiki Layer (`wiki/`):** Stores atomic, interlinked Markdown pages with structured YAML frontmatter adhering to OKF metadata conventions (`id`, `title`, `type`, `status`, `confidence`, `tags`, `created_at`, `updated_at`, `sources`, `relations`).
   - **Incremental Workflows:** Support three core operations:
     - `ingest`: Read new files from `raw/`, extract entities/concepts, create or update pages in `wiki/` in Bahasa Indonesia, update `wiki/index.md`, and append to `wiki/log.md`.
     - `query`: Answer questions using `wiki/index.md` and wiki pages, and optionally save valuable syntheses into `wiki/syntheses/` in Bahasa Indonesia.
     - `lint`: Validate OKF frontmatter schemas, detect broken `[[wikilinks]]`, orphan pages, and `disputed` claims, and suggest merges or fixes.

### Project Folder Structure
Use the following directory layout for `wikiz`:

```text
wikiz/
├── .github/
│   └── workflows/
│       └── okf-lint.yml          # CI/CD to validate OKF schemas on commits/PRs
├── raw/                          # [IMMUTABLE] Raw source documents
│   ├── 2026-12-04-sample-source.md
│   └── assets/                   # Original images/diagrams from raw sources
├── wiki/                         # [LLM-MANAGED] OKF-compliant knowledge base (in Bahasa Indonesia)
│   ├── index.md                  # Master catalog with 1-line summaries & categories (Bahasa Indonesia)
│   ├── log.md                    # Append-only chronological log of ingest/query/lint runs (Bahasa Indonesia)
│   ├── concepts/                 # Abstract concepts and theoretical pages
│   ├── entities/                 # Specific entities (people, organizations, tools, projects)
│   ├── syntheses/                # Multi-source deep analyses and query outputs
│   └── comparisons/              # Comparison matrices and tables across concepts/entities
├── schemas/                      # OKF validation schemas
│   ├── okf-frontmatter.schema.json
│   └── relationship-types.yaml   # Standardized relation types (e.g., contradicts, extends, implements)
├── src/
│   └── wikiz/                    # Python CLI & automation engine
│       ├── __init__.py
│       ├── cli.py                # CLI commands: `wikiz ingest`, `wikiz query`, `wikiz lint`
│       ├── config.py             # Model settings, directory paths, and thresholds
│       ├── llm/
│       │   ├── client.py         # LLM client wrapper
│       │   └── prompts/          # System prompts enforcing Bahasa Indonesia wiki output
│       │       ├── ingest.md
│       │       ├── query.md
│       │       └── lint.md
│       ├── okf/
│       │   ├── parser.py         # YAML frontmatter + Markdown body + `[[wikilinks]]` parser
│       │   ├── validator.py      # Metadata, confidence, provenance, and relation validator
│       │   └── graph.py          # Knowledge graph builder, backlinks, and orphan/link checks
│       └── exporters/
│           ├── html_site.py      # Optional static site exporter for human reading
│           └── okf_bundle.py     # Export wiki into structured JSONL/OKF bundles
├── tests/
│   ├── test_okf_validator.py
│   └── test_ingest_pipeline.py
├── AGENTS.md                     # Agent maintenance rules (written in Bahasa Indonesia)
├── pyproject.toml                # Python dependencies (pydantic, pyyaml, typer, litellm, jsonschema)
└── README.md
```