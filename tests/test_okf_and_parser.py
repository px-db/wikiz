"""Pengujian parser frontmatter, validator skema OKF, dan sinkronisasi graf OKF."""

from __future__ import annotations

from wikiz.config import WikizConfig
from wikiz.okf.sync import sync_okf
from wikiz.okf.validator import validate_frontmatter_dict
from wikiz.wiki.parser import dump_frontmatter, extract_wikilinks, parse_frontmatter


def test_parse_and_dump_frontmatter_roundtrip() -> None:
    fm = {
        "id": "okf:concept:uji-coba",
        "title": "Uji Coba",
        "type": "concept",
        "status": "active",
        "confidence": 0.9,
        "tags": ["uji", "okf"],
        "created_at": "2026-12-04T10:00:00Z",
        "updated_at": "2026-12-04T10:00:00Z",
        "sources": [{"path": "raw/contoh.md", "credibility": "high"}],
        "relations": [],
    }
    body = "## Ringkasan\n\nIni adalah isi uji coba dengan [[tautan-valid|Tautan Valid]].\n"
    rendered = dump_frontmatter(fm, body)
    parsed_fm, parsed_body = parse_frontmatter(rendered)

    assert parsed_fm["id"] == "okf:concept:uji-coba"
    assert parsed_fm["confidence"] == 0.9
    assert "Ini adalah isi uji coba" in parsed_body


def test_extract_wikilinks_ignores_code_blocks() -> None:
    body = (
        "Lihat [[konsep-a|Konsep A]] dan [[guides/panduan-b#bagian]].\n"
        "Contoh inline `[[bukan-tautan]]` harus diabaikan.\n"
        "```\n[[juga-bukan-tautan]]\n```\n"
    )
    links = extract_wikilinks(body)
    assert links == ["konsep-a", "panduan-b"]


def test_validate_frontmatter_schema(temp_workspace: WikizConfig) -> None:
    valid_fm = {
        "id": "okf:concept:valid",
        "title": "Konsep Valid",
        "type": "concept",
        "status": "active",
        "confidence": 0.85,
        "tags": ["okf"],
        "created_at": "2026-12-04T10:00:00Z",
        "updated_at": "2026-12-04T10:00:00Z",
        "sources": [{"path": "raw/sumber.md"}],
        "relations": [],
    }
    assert validate_frontmatter_dict(temp_workspace, valid_fm) == []

    invalid_fm = {
        "id": "bukan-id-okf",
        "title": "Konsep Tidak Valid",
        "type": "concept",
        "status": "active",
        "confidence": 1.5,
        "tags": [],
        "created_at": "2026-12-04T10:00:00Z",
        "updated_at": "2026-12-04T10:00:00Z",
        "sources": [],
        "relations": [],
    }
    errors = validate_frontmatter_dict(temp_workspace, invalid_fm)
    assert len(errors) >= 2


def test_sync_okf_creates_entities_and_detects_drift(temp_workspace: WikizConfig) -> None:
    page_a = temp_workspace.wiki_dir / "concepts" / "konsep-satu.md"
    page_b = temp_workspace.wiki_dir / "concepts" / "konsep-dua.md"

    page_a.write_text(
        dump_frontmatter(
            {
                "id": "okf:concept:konsep-satu",
                "title": "Konsep Satu",
                "type": "concept",
                "status": "active",
                "confidence": 0.9,
                "tags": ["satu"],
                "created_at": "2026-12-04T10:00:00Z",
                "updated_at": "2026-12-04T10:00:00Z",
                "sources": [],
                "relations": [{"target": "okf:concept:konsep-dua", "type": "relates_to"}],
            },
            "## Ringkasan\n\nKonsep satu menaut ke [[konsep-dua]].\n",
        ),
        encoding="utf-8",
    )
    page_b.write_text(
        dump_frontmatter(
            {
                "id": "okf:concept:konsep-dua",
                "title": "Konsep Dua",
                "type": "concept",
                "status": "active",
                "confidence": 0.8,
                "tags": ["dua"],
                "created_at": "2026-12-04T10:00:00Z",
                "updated_at": "2026-12-04T10:00:00Z",
                "sources": [],
                "relations": [],
            },
            "## Ringkasan\n\nKonsep dua adalah pasangan konsep satu.\n",
        ),
        encoding="utf-8",
    )

    check_before = sync_okf(temp_workspace, check_only=True)
    assert len(check_before.out_of_sync_files) > 0

    sync_result = sync_okf(temp_workspace)
    assert sync_result.entities_written == 2
    assert sync_result.edges_count == 1
    assert (temp_workspace.entities_dir / "konsep-satu.yaml").exists()
    assert temp_workspace.relations_file.exists()

    check_after = sync_okf(temp_workspace, check_only=True)
    assert check_after.out_of_sync_files == []
