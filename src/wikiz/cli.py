"""Antarmuka baris perintah (CLI) untuk Wikiz."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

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

KnowledgeDirOpt = Annotated[
    Path | None,
    typer.Option("--knowledge-dir", "-k", help="Direktori ruang kerja pengetahuan (default: knowledge)."),
]


def _get_config(knowledge_dir: Path | None, offline: bool | None = None) -> WikizConfig:
    return WikizConfig.from_env(knowledge_dir=knowledge_dir, offline=offline)


@app.command("ingest")
def cmd_ingest(
    file: Annotated[
        Path | None,
        typer.Option("--file", "-f", help="Jalur berkas sumber mentah spesifik untuk diproses."),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Gunakan ekstraktor deterministik luring tanpa API LLM."),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Proses ulang sumber mentah meskipun hash belum berubah."),
    ] = False,
    knowledge_dir: KnowledgeDirOpt = None,
) -> None:
    """Serap berkas baru dari knowledge/raw/ ke halaman wiki Bahasa Indonesia dan lapisan OKF."""
    config = _get_config(knowledge_dir, offline=True if offline else None)
    result = ingest_sources(config, file_path=file, force=force)
    typer.echo(f"Sumber diproses : {len(result.processed_files)}")
    typer.echo(f"Sumber dilewati : {len(result.skipped_files)}")
    typer.echo(f"Halaman dibuat  : {', '.join(result.created_pages) or '-'}")
    typer.echo(f"Halaman diubah  : {', '.join(result.updated_pages) or '-'}")
    if result.failed_files:
        typer.echo(f"Sumber gagal    : {len(result.failed_files)}")
        for failure in result.failed_files:
            typer.echo(f"- {failure}", err=True)


@app.command("sync-okf")
def cmd_sync_okf(
    check: Annotated[
        bool,
        typer.Option(
            "--check", help="Periksa apakah lapisan OKF sudah sinkron tanpa mengubah berkas."
        ),
    ] = False,
    knowledge_dir: KnowledgeDirOpt = None,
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
    check: Annotated[
        bool,
        typer.Option(
            "--check", help="Periksa apakah wiki/index.md sudah mutakhir tanpa menulis berkas."
        ),
    ] = False,
    knowledge_dir: KnowledgeDirOpt = None,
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
    question: Annotated[
        str,
        typer.Argument(help="Pertanyaan yang ingin dijawab dari basis pengetahuan."),
    ],
    save_synthesis: Annotated[
        bool,
        typer.Option(
            "--save-synthesis",
            help="Simpan hasil jawaban sebagai halaman permanen di wiki/syntheses/.",
        ),
    ] = False,
    top_k: Annotated[
        int,
        typer.Option("--top-k", min=1, max=20, help="Jumlah maksimal halaman rujukan."),
    ] = 5,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Gunakan penyusun jawaban luring tanpa memanggil API LLM."),
    ] = False,
    knowledge_dir: KnowledgeDirOpt = None,
) -> None:
    """Jawab pertanyaan menggunakan pencarian hibrida dan opsional simpan sintesis."""
    config = _get_config(knowledge_dir, offline=True if offline else None)
    result = answer_query(config, question=question, top_k=top_k, save_synthesis=save_synthesis)
    typer.echo(result.answer_markdown)
    if result.synthesis_path:
        typer.echo(f"\nSintesis disimpan ke: wiki/{result.synthesis_path}")


@app.command("lint")
def cmd_lint(
    strict: Annotated[
        bool,
        typer.Option(
            "--strict", help="Keluar dengan kode non-nol jika ada temuan error."
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Cetak laporan dalam format JSON."),
    ] = False,
    knowledge_dir: KnowledgeDirOpt = None,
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
