"""Pembangun indeks (wiki/index.md) dan pencatat log kronologis (wiki/log.md)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from wikiz.config import WikizConfig
from wikiz.models import WikiPage, utc_now_iso
from wikiz.wiki.parser import load_wiki_pages

_CATEGORY_HEADINGS = {
    "concepts": "Konsep (`concepts/`)",
    "guides": "Panduan (`guides/`)",
    "syntheses": "Sintesis (`syntheses/`)",
    "root": "Halaman Umum",
}


@dataclass
class BuildIndexResult:
    """Ringkasan hasil pembaruan indeks wiki."""

    total_pages: int
    total_entities: int
    changed: bool
    index_path: str


def render_index_markdown(pages: list[WikiPage], total_entities: int) -> str:
    """Bangun teks Markdown Bahasa Indonesia untuk wiki/index.md."""
    grouped: dict[str, list[WikiPage]] = defaultdict(list)
    for page in pages:
        grouped[page.category].append(page)

    lines: list[str] = [
        "# Indeks Basis Pengetahuan Wikiz",
        "",
        "> Dokumen ini dikelola otomatis oleh `wikiz build-index`. Seluruh ringkasan ditulis dalam Bahasa Indonesia.",
        "",
        f"Total halaman terindeks: **{len(pages)}** | Total entitas OKF: **{total_entities}**",
        "",
    ]

    ordered_categories = ["concepts", "guides", "syntheses"] + sorted(
        cat for cat in grouped if cat not in {"concepts", "guides", "syntheses"}
    )

    for category in ordered_categories:
        items = grouped.get(category, [])
        if not items:
            continue
        heading = _CATEGORY_HEADINGS.get(category, f"Kategori `{category}`")
        lines.append(f"## {heading}")
        lines.append("")
        for page in sorted(items, key=lambda p: p.frontmatter.title.lower()):
            fm = page.frontmatter
            summary = page.summary or "Belum ada ringkasan."
            lines.append(
                f"- [[{page.slug}|{fm.title}]] (`{fm.id}`, status: `{fm.status}`, "
                f"confidence: `{fm.confidence:.2f}`) — {summary}"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def build_index(config: WikizConfig, check_only: bool = False) -> BuildIndexResult:
    """Bangun ulang wiki/index.md dari seluruh halaman wiki yang ada."""
    config.wiki_dir.mkdir(parents=True, exist_ok=True)
    pages, _ = load_wiki_pages(config)
    entities_count = (
        len(list(config.entities_dir.glob("*.yaml"))) if config.entities_dir.exists() else 0
    )
    rendered = render_index_markdown(pages, entities_count)

    index_path = config.index_file
    current = index_path.read_text(encoding="utf-8") if index_path.exists() else None
    changed = current != rendered
    if changed and not check_only:
        index_path.write_text(rendered, encoding="utf-8")

    return BuildIndexResult(
        total_pages=len(pages),
        total_entities=entities_count,
        changed=changed,
        index_path=str(index_path),
    )


def append_log(
    config: WikizConfig,
    action: str,
    title: str,
    details: list[str],
    timestamp: str | None = None,
) -> None:
    """Tambahkan entri kronologis baru ke wiki/log.md (append-only)."""
    config.wiki_dir.mkdir(parents=True, exist_ok=True)
    log_path = config.log_file
    if not log_path.exists():
        header = (
            "# Log Kronologis Wikiz\n\n"
            "> Catatan kronologis *append-only* untuk seluruh operasi `ingest`, `query`, `sync-okf`, dan `lint`.\n\n"
        )
        log_path.write_text(header, encoding="utf-8")

    ts = timestamp or utc_now_iso()
    entry_lines = [f"## [{ts}] {action.upper()} — {title}"]
    for detail in details:
        entry_lines.append(f"- {detail}")
    entry_text = "\n".join(entry_lines) + "\n"

    existing = log_path.read_text(encoding="utf-8").rstrip()
    log_path.write_text(f"{existing}\n\n{entry_text}", encoding="utf-8")
