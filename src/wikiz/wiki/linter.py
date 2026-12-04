"""Mesin audit kesehatan basis pengetahuan Wikiz (wikiz lint)."""

from __future__ import annotations

import difflib
from collections import defaultdict
from pathlib import Path

import yaml

from wikiz.config import WikizConfig
from wikiz.models import LintIssue, LintReport, MergeCandidate, WikiPage
from wikiz.okf.validator import (
    validate_entity_dict,
    validate_frontmatter_dict,
    validate_relations_dict,
)
from wikiz.wiki.parser import (
    RESERVED_WIKI_FILES,
    load_wiki_pages,
    parse_frontmatter,
    resolve_wiki_target_index,
)

SUPPORTED_RAW_EXTENSIONS = {".md", ".txt", ".json", ".yaml", ".yml", ".csv"}


def _tokenize_title(title: str) -> set[str]:
    return {tok for tok in title.lower().replace("-", " ").split() if len(tok) > 2}


def _find_merge_candidates(pages: list[WikiPage]) -> list[MergeCandidate]:
    candidates: list[MergeCandidate] = []
    for idx, page_a in enumerate(pages):
        tokens_a = _tokenize_title(page_a.frontmatter.title) | {
            t.lower() for t in page_a.frontmatter.tags
        }
        if not tokens_a:
            continue
        for page_b in pages[idx + 1 :]:
            tokens_b = _tokenize_title(page_b.frontmatter.title) | {
                t.lower() for t in page_b.frontmatter.tags
            }
            if not tokens_b:
                continue
            union = tokens_a | tokens_b
            jaccard = len(tokens_a & tokens_b) / len(union) if union else 0.0
            if jaccard >= 0.65:
                candidates.append(
                    MergeCandidate(
                        page_a=page_a.relative_path,
                        page_b=page_b.relative_path,
                        similarity=round(jaccard, 2),
                        reason="Kemiripan tinggi pada kata kunci judul dan tag",
                    )
                )
    return candidates


def lint_wiki(config: WikizConfig) -> LintReport:
    """Jalankan seluruh pemeriksaan konsistensi OKF, wikilinks, orphan, dan klaim disputed."""
    report = LintReport()
    pages, parse_errors = load_wiki_pages(config)
    report.total_pages = len(pages)

    # 1. Laporkan galat parsing frontmatter mentah
    for err_path, err_msg in parse_errors:
        report.issues.append(
            LintIssue(
                severity="error",
                code="FRONTMATTER_PARSE_ERROR",
                path=str(err_path),
                message=f"Gagal mem-parsing frontmatter OKF: {err_msg}",
                suggestion="Perbaiki blok YAML frontmatter agar memenuhi skema OKF.",
            )
        )

    # 2. Validasi JSON Schema untuk frontmatter setiap halaman wiki
    for md_path in sorted(config.wiki_dir.rglob("*.md")) if config.wiki_dir.exists() else []:
        if md_path.name in RESERVED_WIKI_FILES or md_path.name.startswith("."):
            continue
        fm_dict, _ = parse_frontmatter(md_path.read_text(encoding="utf-8"))
        if not fm_dict:
            continue
        for schema_err in validate_frontmatter_dict(config, fm_dict):
            report.issues.append(
                LintIssue(
                    severity="error",
                    code="OKF_FRONTMATTER_INVALID",
                    path=str(md_path),
                    message=f"Pelanggaran skema frontmatter OKF: {schema_err}",
                    suggestion="Sesuaikan kolom frontmatter dengan knowledge/okf/schemas/wiki-frontmatter.schema.json.",
                )
            )

    # 3. Validasi entitas dan graf relasi OKF
    entity_files = sorted(config.entities_dir.glob("*.yaml")) if config.entities_dir.exists() else []
    report.total_entities = len(entity_files)
    for entity_file in entity_files:
        data = yaml.safe_load(entity_file.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            report.issues.append(
                LintIssue(
                    severity="error",
                    code="OKF_ENTITY_INVALID",
                    path=str(entity_file),
                    message="Berkas entitas OKF harus berupa objek YAML.",
                )
            )
            continue
        for schema_err in validate_entity_dict(config, data):
            report.issues.append(
                LintIssue(
                    severity="error",
                    code="OKF_ENTITY_INVALID",
                    path=str(entity_file),
                    message=f"Pelanggaran skema entitas OKF: {schema_err}",
                    suggestion="Jalankan `wikiz sync-okf` untuk menyelaraskan entitas.",
                )
            )

    if config.relations_file.exists():
        graph_data = yaml.safe_load(config.relations_file.read_text(encoding="utf-8")) or {}
        if isinstance(graph_data, dict):
            for schema_err in validate_relations_dict(config, graph_data):
                report.issues.append(
                    LintIssue(
                        severity="error",
                        code="OKF_RELATIONS_INVALID",
                        path=str(config.relations_file),
                        message=f"Pelanggaran skema graf relasi OKF: {schema_err}",
                        suggestion="Jalankan `wikiz sync-okf` untuk membangun ulang graph.yaml.",
                    )
                )

    # 4. Cek [[wikilinks]] rusak dan relasi target hilang, serta hitung konektivitas
    target_index = resolve_wiki_target_index(pages)
    valid_slugs = sorted({p.slug.lower() for p in pages})
    incoming_counts: dict[str, int] = defaultdict(int)
    outgoing_counts: dict[str, int] = defaultdict(int)
    referenced_raw_paths: set[str] = set()

    for page in pages:
        for src in page.frontmatter.sources:
            referenced_raw_paths.add(src.path.replace("\\", "/"))
            raw_candidate = config.resolved_knowledge_dir / src.path
            if src.path.startswith("raw/") and not raw_candidate.exists():
                report.issues.append(
                    LintIssue(
                        severity="warning",
                        code="MISSING_RAW_SOURCE",
                        path=str(page.path),
                        message=f"Sumber mentah tidak ditemukan di disk: {src.path}",
                        suggestion="Pastikan jalur sources.path mengarah ke berkas di knowledge/raw/.",
                    )
                )

        # Cek wikilinks
        for link in page.wikilinks:
            target_page = target_index.get(link)
            if target_page is None:
                nearest = difflib.get_close_matches(link, valid_slugs, n=1, cutoff=0.6)
                suggestion = (
                    f"Mungkin maksud Anda `[[{nearest[0]}]]`?"
                    if nearest
                    else "Buat halaman target atau perbaiki tautan."
                )
                report.broken_links.append(f"{page.relative_path} -> [[{link}]]")
                report.issues.append(
                    LintIssue(
                        severity="error",
                        code="BROKEN_WIKILINK",
                        path=str(page.path),
                        message=f"Tautan [[{link}]] tidak mengarah ke halaman wiki mana pun.",
                        suggestion=suggestion,
                    )
                )
            elif target_page.slug != page.slug:
                incoming_counts[target_page.slug] += 1
                outgoing_counts[page.slug] += 1

        # Cek relasi OKF di frontmatter
        for rel in page.frontmatter.relations:
            target_page = target_index.get(rel.target.lower())
            if target_page is None:
                report.issues.append(
                    LintIssue(
                        severity="warning",
                        code="UNRESOLVED_RELATION_TARGET",
                        path=str(page.path),
                        message=f"Target relasi `{rel.target}` belum memiliki halaman wiki.",
                        suggestion="Tambahkan halaman target atau perbaiki ID relasi.",
                    )
                )
            elif target_page.slug != page.slug:
                incoming_counts[target_page.slug] += 1
                outgoing_counts[page.slug] += 1

        # Cek klaim disputed atau confidence rendah
        if page.frontmatter.status == "disputed":
            report.disputed_pages.append(page.relative_path)
            report.issues.append(
                LintIssue(
                    severity="warning",
                    code="DISPUTED_CLAIM",
                    path=str(page.path),
                    message=f"Halaman `{page.frontmatter.title}` berstatus `disputed`.",
                    suggestion="Tinjau sumber bertentangan dan lakukan rekonsiliasi.",
                )
            )

    # 5. Deteksi halaman yatim (tanpa tautan/relasi masuk DAN keluar, atau tanpa tautan masuk)
    if len(pages) > 1:
        for page in pages:
            if incoming_counts[page.slug] == 0 and outgoing_counts[page.slug] == 0:
                report.orphan_pages.append(page.relative_path)
                report.issues.append(
                    LintIssue(
                        severity="warning",
                        code="ORPHAN_PAGE",
                        path=str(page.path),
                        message=f"Halaman yatim: `{page.slug}` belum terhubung ke halaman lain.",
                        suggestion="Tambahkan [[wikilinks]] atau relasi OKF ke konsep terkait.",
                    )
                )

    # 6. Deteksi berkas raw/ yang belum di-ingest
    if config.raw_dir.exists():
        for raw_file in sorted(config.raw_dir.rglob("*")):
            if not raw_file.is_file() or raw_file.name.startswith("."):
                continue
            if raw_file.suffix.lower() not in SUPPORTED_RAW_EXTENSIONS:
                continue
            rel_raw = f"raw/{raw_file.relative_to(config.raw_dir).as_posix()}"
            if rel_raw not in referenced_raw_paths:
                report.unprocessed_raw.append(rel_raw)
                report.issues.append(
                    LintIssue(
                        severity="info",
                        code="UNPROCESSED_RAW_SOURCE",
                        path=str(raw_file),
                        message=f"Berkas sumber mentah `{rel_raw}` belum dirujuk oleh halaman wiki mana pun.",
                        suggestion="Jalankan `wikiz ingest` untuk mengompilasinya ke wiki/.",
                    )
                )

    # 7. Saran penggabungan (merge candidates)
    report.merge_candidates = _find_merge_candidates(pages)
    for candidate in report.merge_candidates:
        report.issues.append(
            LintIssue(
                severity="info",
                code="MERGE_CANDIDATE",
                path=candidate.page_a,
                message=(
                    f"Kandidat penggabungan dengan `{candidate.page_b}` "
                    f"(kemiripan {candidate.similarity:.2f})."
                ),
                suggestion="Pertimbangkan menggabungkan kedua halaman jika membahas konsep identik.",
            )
        )

    return report
