"""Pengujian end-to-end untuk ingest, query, lint, dan perintah CLI Wikiz."""

from __future__ import annotations

from typer.testing import CliRunner

from wikiz.cli import app
from wikiz.config import WikizConfig
from wikiz.ingest.pipeline import ingest_sources
from wikiz.okf.sync import sync_okf
from wikiz.retrieval.query import answer_query
from wikiz.wiki.indexer import build_index
from wikiz.wiki.linter import lint_wiki
from wikiz.wiki.parser import dump_frontmatter

runner = CliRunner()


def test_ingest_keeps_raw_immutable_and_updates_wiki_index_log(temp_workspace: WikizConfig) -> None:
    raw_file = temp_workspace.raw_dir / "arsitektur-memori.md"
    raw_content = (
        "# Arsitektur Memori Agen\n\n"
        "Basis pengetahuan persisten membantu agen mengingat konteks lintas sesi.\n\n"
        "## Keuntungan Utama\n"
        "Mengurangi biaya kompilasi ulang dan menjaga jejak sumber.\n"
    )
    raw_file.write_text(raw_content, encoding="utf-8")

    result = ingest_sources(temp_workspace)
    assert result.processed_files == ["raw/arsitektur-memori.md"]
    assert result.created_pages == ["concepts/arsitektur-memori-agen.md"]

    # Pastikan raw/ sama sekali tidak berubah
    assert raw_file.read_text(encoding="utf-8") == raw_content
    assert (temp_workspace.wiki_dir / "concepts" / "arsitektur-memori-agen.md").exists()
    assert temp_workspace.index_file.exists()
    assert temp_workspace.log_file.exists()
    assert "Arsitektur Memori Agen" in temp_workspace.index_file.read_text(encoding="utf-8")
    assert "INGEST" in temp_workspace.log_file.read_text(encoding="utf-8")

    # Ingest kedua tanpa perubahan harus melewati berkas yang sama
    second = ingest_sources(temp_workspace)
    assert second.processed_files == []
    assert second.skipped_files == ["raw/arsitektur-memori.md"]


def test_query_and_save_synthesis(temp_workspace: WikizConfig) -> None:
    raw_file = temp_workspace.raw_dir / "graf-pengetahuan.md"
    raw_file.write_text(
        "# Graf Pengetahuan OKF\n\nGraf relasi menghubungkan entitas secara eksplisit.\n",
        encoding="utf-8",
    )
    ingest_sources(temp_workspace)

    res = answer_query(
        temp_workspace,
        question="Bagaimana graf relasi OKF bekerja?",
        save_synthesis=True,
    )
    assert "Graf Pengetahuan OKF" in res.answer_markdown
    assert res.synthesis_path is not None
    assert (temp_workspace.wiki_dir / res.synthesis_path).exists()
    assert "QUERY" in temp_workspace.log_file.read_text(encoding="utf-8")


def test_lint_detects_broken_links_orphans_disputed_and_unprocessed_raw(
    temp_workspace: WikizConfig,
) -> None:
    # Sumber mentah belum di-ingest
    (temp_workspace.raw_dir / "belum-diserap.md").write_text("# Belum Diserap\n", encoding="utf-8")

    # Halaman 1: broken wikilink + disputed
    (temp_workspace.wiki_dir / "concepts" / "klaim-uji.md").write_text(
        dump_frontmatter(
            {
                "id": "okf:concept:klaim-uji",
                "title": "Klaim Uji",
                "type": "concept",
                "status": "disputed",
                "confidence": 0.45,
                "tags": ["uji", "graf"],
                "created_at": "2026-12-04T10:00:00Z",
                "updated_at": "2026-12-04T10:00:00Z",
                "sources": [],
                "relations": [],
            },
            "## Ringkasan\n\nMenaut ke [[halaman-hilang]].\n",
        ),
        encoding="utf-8",
    )

    # Halaman 2: orphan dengan tag mirip untuk uji merge candidate
    (temp_workspace.wiki_dir / "concepts" / "klaim-uji-kedua.md").write_text(
        dump_frontmatter(
            {
                "id": "okf:concept:klaim-uji-kedua",
                "title": "Klaim Uji",
                "type": "concept",
                "status": "active",
                "confidence": 0.8,
                "tags": ["uji", "graf"],
                "created_at": "2026-12-04T10:00:00Z",
                "updated_at": "2026-12-04T10:00:00Z",
                "sources": [],
                "relations": [],
            },
            "## Ringkasan\n\nHalaman berdiri sendiri tanpa tautan.\n",
        ),
        encoding="utf-8",
    )

    sync_okf(temp_workspace)
    build_index(temp_workspace)
    report = lint_wiki(temp_workspace)

    assert report.has_errors
    assert any("halaman-hilang" in item for item in report.broken_links)
    assert "concepts/klaim-uji.md" in report.disputed_pages
    assert "concepts/klaim-uji-kedua.md" in report.orphan_pages
    assert "raw/belum-diserap.md" in report.unprocessed_raw
    assert len(report.merge_candidates) == 1


def test_cli_commands_end_to_end(temp_workspace: WikizConfig) -> None:
    (temp_workspace.raw_dir / "catatan-cli.md").write_text(
        "# Catatan Uji CLI\n\nPengujian perintah CLI Wikiz dalam Bahasa Indonesia.\n",
        encoding="utf-8",
    )
    kdir = str(temp_workspace.resolved_knowledge_dir)

    r_ingest = runner.invoke(app, ["ingest", "--offline", "--knowledge-dir", kdir])
    assert r_ingest.exit_code == 0, r_ingest.output
    assert "Sumber diproses : 1" in r_ingest.output

    r_sync = runner.invoke(app, ["sync-okf", "--check", "--knowledge-dir", kdir])
    assert r_sync.exit_code == 0, r_sync.output

    r_idx = runner.invoke(app, ["build-index", "--check", "--knowledge-dir", kdir])
    assert r_idx.exit_code == 0, r_idx.output

    r_query = runner.invoke(
        app,
        ["query", "Apa itu Catatan Uji CLI?", "--offline", "--knowledge-dir", kdir],
    )
    assert r_query.exit_code == 0, r_query.output
    assert "Catatan Uji CLI" in r_query.output

    r_lint = runner.invoke(app, ["lint", "--strict", "--knowledge-dir", kdir])
    assert r_lint.exit_code == 0, r_lint.output
