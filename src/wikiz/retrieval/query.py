"""Mesin tanya-jawab & penyimpanan sintesis ke wiki/syntheses/."""

from __future__ import annotations

from dataclasses import dataclass, field

from wikiz.config import WikizConfig
from wikiz.llm import LLMClient
from wikiz.models import RelationRef, SourceRef, WikiFrontmatter, utc_now_iso
from wikiz.okf.sync import sync_okf
from wikiz.retrieval.search import SearchHit, hybrid_search
from wikiz.wiki.indexer import append_log, build_index
from wikiz.wiki.parser import dump_frontmatter, slugify


@dataclass
class QueryResult:
    """Hasil eksekusi `wikiz query`."""

    question: str
    answer_markdown: str
    hits: list[SearchHit] = field(default_factory=list)
    synthesis_path: str | None = None


def _synthesize_offline(question: str, hits: list[SearchHit]) -> str:
    if not hits:
        return (
            "## Jawaban\n\n"
            f"Belum ditemukan halaman wiki yang relevan untuk pertanyaan: *{question}*.\n\n"
            "Saran: tambahkan sumber mentah ke `knowledge/raw/` lalu jalankan `wikiz ingest`.\n"
        )

    lines = [
        "## Ringkasan Jawaban",
        "",
        (
            f"Berdasarkan penelusuran hibrida (teks + graf relasi OKF) untuk pertanyaan *\"{question}\"*, "
            "berikut intisari dari halaman wiki yang paling relevan:"
        ),
        "",
    ]

    disputed_notes: list[str] = []
    source_paths: list[str] = []

    for hit in hits:
        page = hit.page
        fm = page.frontmatter
        lines.append(
            f"- **[[{page.slug}|{fm.title}]]** (`{fm.status}`, confidence `{fm.confidence:.2f}`, "
            f"skor `{hit.score}`): {page.summary}"
        )
        if hit.via_relations:
            lines.append(f"  - Keterkaitan graf OKF: {', '.join(hit.via_relations)}")
        if fm.status == "disputed":
            disputed_notes.append(f"[[{page.slug}|{fm.title}]]")
        for src in fm.sources:
            if src.path not in source_paths:
                source_paths.append(src.path)

    if disputed_notes:
        lines.extend(
            [
                "",
                "## Catatan Klaim Bertentangan (`disputed`)",
                "",
                f"Perhatian: halaman {', '.join(disputed_notes)} berstatus `disputed` sehingga perlu ditinjau ulang.",
            ]
        )

    if source_paths:
        lines.extend(["", "## Rujukan Sumber Mentah", ""])
        for src_path in source_paths:
            lines.append(f"- `{src_path}`")

    return "\n".join(lines).strip() + "\n"


def _synthesize_with_llm(llm: LLMClient, question: str, hits: list[SearchHit]) -> str:
    system_prompt = llm.load_prompt(
        "query",
        default="Jawab pertanyaan dalam Bahasa Indonesia berdasarkan konteks wiki yang diberikan.",
    )
    context_blocks = []
    for hit in hits:
        p = hit.page
        context_blocks.append(
            f"### [[{p.slug}|{p.frontmatter.title}]] (id: {p.frontmatter.id}, status: {p.frontmatter.status})\n"
            f"{p.body[:3000]}"
        )
    context_text = "\n\n---\n\n".join(context_blocks) if context_blocks else "(Tidak ada halaman relevan)"
    user_prompt = f"Pertanyaan:\n{question}\n\nKonteks Wiki:\n{context_text}"
    return llm.complete_text(system_prompt, user_prompt, temperature=0.2)


def answer_query(
    config: WikizConfig,
    question: str,
    top_k: int = 5,
    save_synthesis: bool = False,
) -> QueryResult:
    """Jawab pertanyaan dari wiki dan opsional simpan hasilnya ke wiki/syntheses/."""
    hits = hybrid_search(config, question, top_k=top_k)
    llm = LLMClient(config)

    if llm.is_online_ready and hits:
        try:
            answer_md = _synthesize_with_llm(llm, question, hits)
        except Exception:  # noqa: BLE001
            answer_md = _synthesize_offline(question, hits)
    else:
        answer_md = _synthesize_offline(question, hits)

    synthesis_rel: str | None = None
    if save_synthesis:
        syntheses_dir = config.wiki_dir / "syntheses"
        syntheses_dir.mkdir(parents=True, exist_ok=True)
        slug = slugify(question)[:64].strip("-") or "sintesis"
        target_path = syntheses_dir / f"{slug}.md"
        now_iso = utc_now_iso()

        aggregated_sources: dict[str, SourceRef] = {}
        relations: list[RelationRef] = []
        tags: list[str] = ["sintesis"]

        for hit in hits:
            for src in hit.page.frontmatter.sources:
                aggregated_sources[src.path] = src
            relations.append(
                RelationRef(
                    target=hit.page.frontmatter.id,
                    type="derived_from",
                    note=f"Sintesis untuk pertanyaan: {question}",
                )
            )
            for tag in hit.page.frontmatter.tags[:2]:
                if tag not in tags:
                    tags.append(tag)

        avg_conf = (
            round(sum(h.page.frontmatter.confidence for h in hits) / len(hits), 2) if hits else 0.65
        )
        fm = WikiFrontmatter(
            id=f"okf:synthesis:{slug}",
            title=question.rstrip("?").strip() or "Sintesis Pengetahuan",
            type="synthesis",
            status="active" if hits else "draft",
            confidence=avg_conf,
            tags=tags,
            created_at=now_iso,
            updated_at=now_iso,
            sources=list(aggregated_sources.values()),
            relations=relations,
        )
        full_body = f"## Pertanyaan\n\n{question}\n\n{answer_md}"
        target_path.write_text(
            dump_frontmatter(fm.model_dump(mode="json", exclude_none=True), full_body),
            encoding="utf-8",
        )
        synthesis_rel = target_path.relative_to(config.wiki_dir).as_posix()

        sync_okf(config)
        build_index(config)
        append_log(
            config,
            "QUERY",
            f"Sintesis disimpan: {synthesis_rel}",
            [
                f"Pertanyaan: {question}",
                f"Halaman rujukan: {', '.join(h.page.relative_path for h in hits) or '-'}",
            ],
            now_iso,
        )

    return QueryResult(
        question=question,
        answer_markdown=answer_md,
        hits=hits,
        synthesis_path=synthesis_rel,
    )
