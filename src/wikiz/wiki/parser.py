"""Parser Markdown, YAML frontmatter OKF, dan ekstraktor wikilink."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import yaml

from wikiz.config import WikizConfig
from wikiz.models import WikiFrontmatter, WikiPage

RESERVED_WIKI_FILES = {"index.md", "_index.md", "log.md", "changelog.md"}

_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_WIKILINK_RE = re.compile(r"\[\[([^\[\]\n]+?)\]\]")


def slugify(text: str) -> str:
    """Ubah teks menjadi slug kebab-case yang aman untuk nama berkas dan ID OKF."""
    normalized = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", normalized.lower()).strip("-")
    return slug or "untitled"


def parse_frontmatter(markdown_text: str) -> tuple[dict[str, Any], str]:
    """Pisahkan YAML frontmatter dan isi Markdown."""
    match = _FRONTMATTER_RE.match(markdown_text)
    if not match:
        return {}, markdown_text

    raw_yaml = match.group(1)
    loaded = yaml.safe_load(raw_yaml) or {}
    if not isinstance(loaded, dict):
        raise ValueError("Frontmatter YAML harus berupa mapping (key-value).")
    body = markdown_text[match.end() :]
    return loaded, body


def dump_frontmatter(frontmatter: dict[str, Any], body: str) -> str:
    """Serialisasi frontmatter OKF dan isi Markdown secara deterministik."""
    yaml_text = yaml.safe_dump(
        frontmatter,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
        width=100,
    ).strip()
    clean_body = body.lstrip("\r\n").rstrip() + "\n"
    return f"---\n{yaml_text}\n---\n\n{clean_body}"


def normalize_wikilink_target(raw_target: str) -> str:
    """Normalisasi target [[slug|label]] atau [[folder/slug#section]] ke bentuk kunci."""
    target = raw_target.split("|", 1)[0]
    target = target.split("#", 1)[0].strip()
    if target.endswith(".md"):
        target = target[:-3]
    if "/" in target and not target.startswith("okf:"):
        target = target.rsplit("/", 1)[-1]
    return target.strip().lower()


def extract_wikilinks(body: str) -> list[str]:
    """Ekstrak daftar target [[wikilinks]] unik di luar blok dan span kode."""
    stripped = _CODE_FENCE_RE.sub("", body)
    stripped = _INLINE_CODE_RE.sub("", stripped)
    seen: list[str] = []
    for match in _WIKILINK_RE.finditer(stripped):
        target = normalize_wikilink_target(match.group(1))
        if target and target not in seen:
            seen.append(target)
    return seen


def extract_summary(body: str, max_chars: int = 180) -> str:
    """Ambil ringkasan satu baris berbahasa Indonesia dari bagian Ringkasan atau paragraf awal."""
    lines = body.splitlines()
    in_summary_section = False
    collected: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip().lower()
            if heading in {"ringkasan", "summary", "ikhtisar"}:
                in_summary_section = True
                continue
            if in_summary_section and collected:
                break
            in_summary_section = False
            continue

        if not stripped:
            if collected:
                break
            continue

        if stripped.startswith(("|", ">", "```", "---")):
            continue

        # Bersihkan markup tautan [[slug|Label]] -> Label
        clean_line = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", stripped)
        clean_line = re.sub(r"\[\[([^\]]+)\]\]", r"\1", clean_line)
        clean_line = re.sub(r"[*_`]", "", clean_line)
        collected.append(clean_line)
        if not in_summary_section:
            break

    summary = " ".join(collected).strip()
    if len(summary) > max_chars:
        summary = summary[: max_chars - 3].rstrip() + "..."
    return summary


def resolve_wiki_target_index(pages: list[WikiPage]) -> dict[str, WikiPage]:
    """Bangun peta resolusi target wikilink/relasi (slug, id, dan relative_path) -> WikiPage."""
    index: dict[str, WikiPage] = {}
    for page in pages:
        index[page.slug.lower()] = page
        index[page.frontmatter.id.lower()] = page
        rel_no_ext = page.relative_path.removesuffix(".md").lower()
        index[rel_no_ext] = page
    return index


def load_wiki_pages(config: WikizConfig) -> tuple[list[WikiPage], list[tuple[Path, str]]]:
    """Muat semua halaman wiki valid beserta daftar galat parsing jika ada."""
    wiki_dir = config.wiki_dir
    if not wiki_dir.exists():
        return [], []

    pages: list[WikiPage] = []
    errors: list[tuple[Path, str]] = []

    for md_path in sorted(wiki_dir.rglob("*.md")):
        rel = md_path.relative_to(wiki_dir).as_posix()
        if md_path.name in RESERVED_WIKI_FILES or md_path.name.startswith("."):
            continue

        text = md_path.read_text(encoding="utf-8")
        try:
            fm_raw, body = parse_frontmatter(text)
            if not fm_raw:
                raise ValueError("Halaman wiki tidak memiliki blok YAML frontmatter.")
            fm = WikiFrontmatter.model_validate(fm_raw)
        except Exception as exc:  # noqa: BLE001
            errors.append((md_path, str(exc)))
            continue

        category = rel.split("/", 1)[0] if "/" in rel else "root"
        pages.append(
            WikiPage(
                path=md_path,
                relative_path=rel,
                slug=md_path.stem,
                category=category,
                frontmatter=fm,
                body=body,
                summary=extract_summary(body),
                wikilinks=extract_wikilinks(body),
            )
        )

    return pages, errors
