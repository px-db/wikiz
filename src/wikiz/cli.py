"""Antarmuka baris perintah (CLI) untuk Wikiz."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from wikiz.config import WikizConfig
from wikiz.ingest.pipeline import ingest_sources
from wikiz.okf.sync import sync_okf
from wikiz.retrieval.query import answer_query
from wikiz.wiki.indexer import build_index
from wikiz.wiki.linter import lint_wiki

app = typer.Typer(
    name="wikiz",
    help="Wikiz CLI: basis pengetahuan persisten berbasis Open Knowledge Format (OKF) dan LLM Wiki.",
    no_args_is_help=True,
)


def _get_config(knowledge_dir: Optional[Path], offline: Optional[bool] = None) -> WikizConfig:
    return WikizConfig.from_env(knowledge_dir=knowledge_dir, offline=offline)


@app.command("ingest")
def cmd_ingest(
    file: Optional[Path] = typer.Option(
        None, "--file", "-f", help="Jalur berkas sumber mentah spesifik untuk diproses."
    ),
    offline: bool = typer.Option(
        False, "--offline", help="Gunakan ekstraktor deterministik luring tanpa API LLM."
    ),
    force: bool = typer.Option(
        False, "--force", help="Proses ulang sumber mentah meskipun hash belum berubah."
    ),
    knowledge_dir: Optional[Path] = typer.Option(
        None, "--knowledge-dir", "-k", help="Direktori ruang kerja pengetahuan (default: knowledge)."
    ),
) -> None:
    """Serap berkas baru dari knowledge/raw/ ke halaman wiki Bahasa Indonesia dan lapisan OKF."""
    config = _get_config(knowledge_dir, offline=True if offline else None)
    result = ingest_sources(config, file_path=file, force=force)
    typer.echo(f"Sumber diproses : {len(result.processed_files)}")
    typer.echo(f"Sumber dilewati : {len(result.skipped_files)}")
    typer.echo(f"Halaman dibuat  : {', '.join(result.created_pages) or '-'}")
    typer.echo(f"Halaman diubah  : {', '.join(result.updated_pages) or '-'}")


@app.command("sync-okf")
def cmd_sync_okf(
    check: bool = typer.Option(
        False, "--check", help="Periksa apakah lapisan OKF sudah sinkron tanpa mengubah berkas."
    ),
    knowledge_dir: Optional[Path] = typer.Option(
        None, "--knowledge-dir", "-k", help="Direktori ruang kerja pengetahuan."
    ),
) -> None:
    """Sinkronkan frontmatter halaman wiki dengan knowledge/okf/entities dan relations/graph.yaml."""
    config = _get_config(knowledge_dir)
    result = sync_okf(config, check_only=check)
    if check:
        if result.out_of_sync_files:
            typer.echo("Berkas OKF belum sinkron:", err=True)
            for path in result.out_of_sync_files:
                typer.echo(f"  - {path}", err=True)
            raise typer.Exit(code=1)
        typer.echo(
            f"OKF sinkron: {result.entities_written} entitas, {result.edges_count} sisi relasi."
        )
        return

    typer.echo(
        f"Sinkronisasi OKF selesai: {result.entities_written} entitas, {result.edges_count} sisi relasi."
    )


@app.command("build-index")
def cmd_build_index(
    check: bool = typer.Option(
        False, "--check", help="Periksa apakah wiki/index.md sudah mutakhir tanpa menulis berkas."
    ),
    knowledge_dir: Optional[Path] = typer.Option(
        None, "--knowledge-dir", "-k", help="Direktori ruang kerja pengetahuan."
    ),
) -> None:
    """Bangun ulang peta topik knowledge/wiki/index.md dalam Bahasa Indonesia."""
    config = _get_config(knowledge_dir)
    result = build_index(config, check_only=check)
    if check:
        if result.changed:
            typer.echo(
                f"Indeks belum mutakhir ({result.index_path}). Jalankan `wikiz build-index`.",
                err=True,
            )
            raise typer.Exit(code=1)
        typer.echo(f"Indeks mutakhir ({result.total_pages} halaman).")
        return

    typer.echo(
        f"Indeks diperbarui di {result.index_path} "
        f"({result.total_pages} halaman, {result.total_entities} entitas OKF)."
    )


@app.command("query")
def cmd_query(
    question: str = typer.Argument(..., help="Pertanyaan yang ingin dijawab dari basis pengetahuan."),
    save_synthesis: bool = typer.Option(
        False,
        "--save-synthesis",
        help="Simpan hasil jawaban sebagai halaman permanen di wiki/syntheses/.",
    ),
    top_k: int = typer.Option(5, "--top-k", min=1, max=20, help="Jumlah maksimal halaman rujukan."),
    offline: bool = typer.Option(
        False, "--offline", help="Gunakan penyusun jawaban luring tanpa memanggil API LLM."
    ),
    knowledge_dir: Optional[Path] = typer.Option(
        None, "--knowledge-dir", "-k", help="Direktori ruang kerja pengetahuan."
    ),
) -> None:
    """Jawab pertanyaan menggunakan pencarian hibrida dan opsional simpan sintesis."""
    config = _get_config(knowledge_dir, offline=True if offline else None)
    result = answer_query(config, question=question, top_k=top_k, save_synthesis=save_synthesis)
    typer.echo(result.answer_markdown)
    if result.synthesis_path:
        typer.echo(f"\nSintesis disimpan ke: wiki/{result.synthesis_path}")


@app.command("lint")
def cmd_lint(
    strict: bool = typer.Option(
        False, "--strict", help="Keluar dengan kode non-nol jika ada temuan error (atau warning)."
    ),
    json_output: bool = typer.Option(False, "--json", help="Cetak laporan dalam format JSON."),
    knowledge_dir: Optional[Path] = typer.Option(
        None, "--knowledge-dir", "-k", help="Direktori ruang kerja pengetahuan."
    ),
) -> None:
    """Validasi skema OKF, cek [[wikilinks]] rusak, halaman yatim, dan klaim disputed."""
    config = _get_config(knowledge_dir)
    report = lint_wiki(config)

    if json_output:
        typer.echo(json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False))
    else:
        typer.echo(
            f"Audit Wikiz: {report.total_pages} halaman wiki, {report.total_entities} entitas OKF, "
            f"{len(report.issues)} temuan."
        )
        for issue in report.issues:
            tag = issue.severity.upper()
            typer.echo(f"[{tag}] ({issue.code}) {issue.path}: {issue.message}")
            if issue.suggestion:
                typer.echo(f"   Saran: {issue.suggestion}")

    if strict and report.has_errors:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
