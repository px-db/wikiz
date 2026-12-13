"""Pipeline ingest: membaca knowledge/raw/ (imutabel) dan menyusun halaman wiki & OKF."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wikiz.config import WikizConfig
from wikiz.llm import LLMClient
from wikiz.models import RelationRef, SourceRef, WikiFrontmatter, WikiPage, utc_now_iso
from wikiz.okf.sync import sync_okf
from wikiz.wiki.indexer import append_log, build_index
from wikiz.wiki.parser import dump_frontmatter, load_wiki_pages, slugify

SUPPORTED_EXTENSIONS = {".md", ".txt", ".json", ".yaml", ".yml", ".csv", ".tex", ".pdf"}

_CATEGORY_DIR_MAP = {
    "guide": "guides",
    "synthesis": "syntheses",
}


@dataclass
class IngestResult:
    """Ringkasan hasil eksekusi `wikiz ingest`."""

    processed_files: list[str] = field(default_factory=list)
    skipped_files: list[str] = field(default_factory=list)
    created_pages: list[str] = field(default_factory=list)
    updated_pages: list[str] = field(default_factory=list)
    failed_files: list[str] = field(default_factory=list)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_ingest_state(state_path: Path) -> dict[str, dict[str, str]]:
    if not state_path.exists():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def _save_ingest_state(state_path: Path, state: dict[str, dict[str, str]]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _extract_offline_concepts(
    raw_rel_path: str,
    raw_text: str,
    existing_pages: list[WikiPage],
) -> list[dict[str, Any]]:
    """Ekstraktor deterministik untuk mode --offline tanpa panggilan API LLM."""
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    title = Path(raw_rel_path).stem.replace("-", " ").replace("_", " ").title()
    for line in lines:
        if line.startswith("#"):
            title = line.lstrip("#").strip()
            break

    slug = slugify(title)
    headings = [line.lstrip("#").strip() for line in lines if line.startswith("##")]
    body_paragraphs = [
        line for line in lines if not line.startswith("#") and not line.lower().startswith("source:")
    ]
    excerpt_points = body_paragraphs[:5]

    # Deteksi keterkaitan dengan halaman wiki yang sudah ada
    lowered_raw = raw_text.lower()
    relations: list[dict[str, str]] = []
    related_links: list[str] = []
    for page in existing_pages:
        if page.slug == slug:
            continue
        if page.slug.replace("-", " ") in lowered_raw or page.frontmatter.title.lower() in lowered_raw:
            relations.append(
                {
                    "target": page.frontmatter.id,
                    "type": "relates_to",
                    "note": f"Disebutkan dalam sumber mentah {raw_rel_path}",
                }
            )
            related_links.append(f"- [[{page.slug}|{page.frontmatter.title}]]")

    tags = ["ingest-otomatis"] + [slugify(h) for h in headings[:3] if slugify(h)]
    # Pastikan tag unik dengan urutan terjaga
    unique_tags = list(dict.fromkeys(tags))

    summary = (
        f"Catatan terstruktur dari sumber `{raw_rel_path}` mengenai {title}."
        if not excerpt_points
        else f"Ringkasan sumber `{raw_rel_path}` mengenai **{title}**: {excerpt_points[0][:160]}"
    )

    body_lines = [
        "## Ringkasan",
        "",
        summary,
        "",
        "## Poin Utama dari Sumber",
        "",
    ]
    if excerpt_points:
        for point in excerpt_points:
            clean_point = re.sub(r"^[-*]\s*", "", point)
            body_lines.append(f"- {clean_point}")
    else:
        body_lines.append("- Belum ada poin terstruktur yang diekstrak dari berkas sumber.")

    if headings:
        body_lines.extend(["", "## Bagian Sumber", ""])
        for heading in headings[:6]:
            body_lines.append(f"- {heading}")

    if related_links:
        body_lines.extend(["", "## Konsep Terkait", "", *related_links])

    return [
        {
            "slug": slug,
            "title": title,
            "type": "concept",
            "status": "draft",
            "confidence": 0.75,
            "tags": unique_tags,
            "body_markdown": "\n".join(body_lines),
            "relations": relations,
        }
    ]


def _extract_llm_concepts(
    llm: LLMClient,
    raw_rel_path: str,
    raw_text: str,
    existing_pages: list[WikiPage],
) -> list[dict[str, Any]]:
    system_prompt = llm.load_prompt(
        "ingest",
        default=(
            "Ekstrak konsep dari sumber mentah menjadi JSON {concepts: [...]} "
            "dengan seluruh konten wiki wajib berbahasa Indonesia."
        ),
    )
    existing_catalog = "\n".join(
        f"- {p.frontmatter.id} | {p.slug} | {p.frontmatter.title}" for p in existing_pages
    )
    user_prompt = (
        f"Sumber mentah: `{raw_rel_path}`\n\n"
        f"Daftar halaman wiki yang sudah ada:\n{existing_catalog or '(kosong)'}\n\n"
        f"Isi sumber mentah:\n```\n{raw_text[:12000]}\n```"
    )
    payload = llm.complete_json(system_prompt, user_prompt)
    concepts = payload.get("concepts", [])
    if not isinstance(concepts, list) or not concepts:
        raise ValueError("Respons LLM tidak mengembalikan daftar `concepts`.")
    return concepts


def _merge_sources(existing: list[SourceRef], incoming: SourceRef) -> list[SourceRef]:
    by_path = {src.path: src for src in existing}
    by_path[incoming.path] = incoming
    return list(by_path.values())


def _merge_relations(existing: list[RelationRef], incoming: list[RelationRef]) -> list[RelationRef]:
    seen = {(rel.target, rel.type) for rel in existing}
    merged = list(existing)
    for rel in incoming:
        key = (rel.target, rel.type)
        if key not in seen:
            seen.add(key)
            merged.append(rel)
    return merged


def _resolve_raw_files(config: WikizConfig, target_file: Path | None) -> list[Path]:
    if target_file is not None:
        resolved = target_file if target_file.is_absolute() else (config.root_dir / target_file)
        if not resolved.exists():
            raise FileNotFoundError(f"Berkas sumber mentah tidak ditemukan: {resolved}")
        return [resolved]

    if not config.raw_dir.exists():
        return []

    files: list[Path] = []
    for path in sorted(config.raw_dir.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            continue
        relative_parts = path.relative_to(config.raw_dir).parts
        parts_lower = {part.lower() for part in relative_parts[:-1]}
        # Berkas TeX di dalam ekspor makalah biasanya berisi bagian, bukan sumber lengkap.
        if suffix == ".tex" and path.name.lower() != "main.tex":
            continue
        # PDF di direktori gambar/grafik adalah ilustrasi, bukan makalah untuk diserap.
        if suffix == ".pdf":
            image_dirs = {"figures", "figure", "graphs", "graph", "img", "images", "figs", "pics", "vis", "eps"}
            if parts_lower.intersection(image_dirs):
                continue
            # Ambil PDF yang memang berada di direktori koleksi atau PDF utama tunggal
            # dari ekspor makalah tanpa sumber main.tex; abaikan PDF lampiran/gambar.
            if len(relative_parts) > 2 and "main" not in path.stem.lower():
                continue
        files.append(path)
    return files


def _read_raw_text(raw_file: Path) -> str:
    """Baca sumber teks atau ekstrak teks PDF tanpa menyentuh berkas mentah."""
    if raw_file.suffix.lower() != ".pdf":
        return raw_file.read_text(encoding="utf-8-sig", errors="replace")

    try:
        result = subprocess.run(
            ["pdftotext", "-layout", str(raw_file), "-"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Perintah `pdftotext` tidak ditemukan. Pasang Poppler atau MiKTeX agar PDF dapat diproses."
        ) from exc
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() if exc.stderr else str(exc)
        raise RuntimeError(f"Gagal mengekstrak teks PDF {raw_file.name}: {detail}") from exc

    if not result.stdout.strip():
        raise ValueError(f"PDF tidak berisi teks yang dapat diekstrak: {raw_file}")
    return result.stdout


def ingest_sources(
    config: WikizConfig,
    file_path: Path | None = None,
    force: bool = False,
) -> IngestResult:
    """Jalankan alur ingest dari knowledge/raw/ ke knowledge/wiki/ dan knowledge/okf/."""
    config.wiki_dir.mkdir(parents=True, exist_ok=True)
    raw_files = _resolve_raw_files(config, file_path)
    state = _load_ingest_state(config.ingest_state_file)
    existing_pages, _ = load_wiki_pages(config)
    existing_by_slug = {page.slug: page for page in existing_pages}
    cited_raw_paths = {
        src.path.replace("\\", "/") for page in existing_pages for src in page.frontmatter.sources
    }

    llm = LLMClient(config)
    result = IngestResult()
    now_iso = utc_now_iso()

    for raw_file in raw_files:
        try:
            rel_raw = f"raw/{raw_file.relative_to(config.raw_dir).as_posix()}"
        except ValueError:
            rel_raw = raw_file.as_posix()

        file_hash = _sha256(raw_file)
        previous = state.get(rel_raw)
        already_known = (previous and previous.get("sha256") == file_hash) or (
            previous is None and rel_raw in cited_raw_paths
        )
        if not force and file_path is None and already_known:
            result.skipped_files.append(rel_raw)
            continue

        try:
            raw_text = _read_raw_text(raw_file)
        except (OSError, UnicodeError, RuntimeError, ValueError) as exc:
            result.failed_files.append(f"{rel_raw}: {exc}")
            continue
        if llm.is_online_ready:
            try:
                concepts = _extract_llm_concepts(llm, rel_raw, raw_text, existing_pages)
            except Exception:  # noqa: BLE001
                concepts = _extract_offline_concepts(rel_raw, raw_text, existing_pages)
        else:
            concepts = _extract_offline_concepts(rel_raw, raw_text, existing_pages)

        source_title = raw_file.stem.replace("-", " ").replace("_", " ").title()
        new_source = SourceRef(path=rel_raw, title=source_title, credibility="medium")

        for item in concepts:
            slug = slugify(str(item.get("slug") or item.get("title") or raw_file.stem))
            page_type = str(item.get("type", "concept"))
            if page_type not in {"concept", "entity", "guide", "synthesis", "system", "person"}:
                page_type = "concept"

            raw_relations = item.get("relations", [])
            incoming_relations = [
                RelationRef.model_validate(rel) for rel in raw_relations if isinstance(rel, dict)
            ]
            incoming_tags = [str(t).strip() for t in item.get("tags", []) if str(t).strip()]
            body_md = str(item.get("body_markdown") or "").strip()

            if slug in existing_by_slug:
                current_page = existing_by_slug[slug]
                fm = current_page.frontmatter
                updated_fm = fm.model_copy(
                    update={
                        "updated_at": now_iso,
                        "tags": list(dict.fromkeys([*fm.tags, *incoming_tags])),
                        "sources": _merge_sources(fm.sources, new_source),
                        "relations": _merge_relations(fm.relations, incoming_relations),
                    }
                )
                merged_body = current_page.body.rstrip()
                if rel_raw not in merged_body:
                    merged_body = (
                        f"{merged_body}\n\n## Pembaruan dari `{rel_raw}` ({now_iso})\n\n{body_md}\n"
                    )
                target_path = current_page.path
                target_path.write_text(
                    dump_frontmatter(updated_fm.model_dump(mode="json", exclude_none=True), merged_body),
                    encoding="utf-8",
                )
                rel_wiki = target_path.relative_to(config.wiki_dir).as_posix()
                if rel_wiki not in result.updated_pages:
                    result.updated_pages.append(rel_wiki)
            else:
                subdir = _CATEGORY_DIR_MAP.get(page_type, "concepts")
                target_dir = config.wiki_dir / subdir
                target_dir.mkdir(parents=True, exist_ok=True)
                target_path = target_dir / f"{slug}.md"

                fm = WikiFrontmatter(
                    id=f"okf:{page_type}:{slug}",
                    title=str(item.get("title") or slug.replace("-", " ").title()),
                    type=page_type,  # type: ignore[arg-type]
                    status=item.get("status", "draft"),
                    confidence=float(item.get("confidence", 0.75)),
                    tags=incoming_tags,
                    created_at=now_iso,
                    updated_at=now_iso,
                    sources=[new_source],
                    relations=incoming_relations,
                )
                target_path.write_text(
                    dump_frontmatter(fm.model_dump(mode="json", exclude_none=True), body_md),
                    encoding="utf-8",
                )
                rel_wiki = target_path.relative_to(config.wiki_dir).as_posix()
                result.created_pages.append(rel_wiki)

            # Muat ulang daftar halaman agar konsep berikutnya dapat menaut ke halaman baru
            existing_pages, _ = load_wiki_pages(config)
            existing_by_slug = {page.slug: page for page in existing_pages}

        state[rel_raw] = {"sha256": file_hash, "processed_at": now_iso}
        result.processed_files.append(rel_raw)

    _save_ingest_state(config.ingest_state_file, state)

    if result.processed_files:
        sync_okf(config)
        build_index(config)
        log_details = [
            f"Sumber diproses: {', '.join(result.processed_files)}",
            f"Halaman baru: {', '.join(result.created_pages) or '-'}",
            f"Halaman diperbarui: {', '.join(result.updated_pages) or '-'}",
        ]
        append_log(config, "INGEST", f"Penyerapan {len(result.processed_files)} sumber mentah", log_details, now_iso)

    return result
