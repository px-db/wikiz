"""Pencarian hibrida: pencocokan leksikal + ekspansi tetangga graf OKF & wikilinks."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

import yaml

from wikiz.config import WikizConfig
from wikiz.models import WikiPage
from wikiz.wiki.parser import load_wiki_pages

_STOPWORDS_ID_EN = {
    "apa",
    "apakah",
    "bagaimana",
    "mengapa",
    "siapa",
    "kapan",
    "dimana",
    "yang",
    "dan",
    "atau",
    "untuk",
    "dengan",
    "dari",
    "pada",
    "dalam",
    "antara",
    "adalah",
    "itu",
    "ini",
    "the",
    "and",
    "for",
    "with",
    "what",
    "how",
    "why",
}


@dataclass
class SearchHit:
    """Satu hasil pencarian hibrida pada basis pengetahuan Wikiz."""

    page: WikiPage
    score: float
    lexical_score: float
    graph_score: float
    matched_terms: list[str] = field(default_factory=list)
    via_relations: list[str] = field(default_factory=list)


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9_-]{2,}", text.lower())
    return [tok for tok in tokens if tok not in _STOPWORDS_ID_EN]


def _load_okf_neighbors(config: WikizConfig) -> dict[str, list[tuple[str, str]]]:
    """Bangun peta tetangga dua arah dari knowledge/okf/relations/graph.yaml."""
    neighbors: dict[str, list[tuple[str, str]]] = defaultdict(list)
    if not config.relations_file.exists():
        return neighbors

    data = yaml.safe_load(config.relations_file.read_text(encoding="utf-8")) or {}
    for edge in data.get("edges", []):
        src = str(edge.get("source", "")).lower()
        tgt = str(edge.get("target", "")).lower()
        rel_type = str(edge.get("type", "relates_to"))
        if src and tgt:
            neighbors[src].append((tgt, rel_type))
            neighbors[tgt].append((src, f"inverse:{rel_type}"))
    return neighbors


def hybrid_search(config: WikizConfig, query: str, top_k: int = 5) -> list[SearchHit]:
    """Cari halaman wiki dengan menggabungkan skor leksikal dan graf relasi OKF."""
    pages, _ = load_wiki_pages(config)
    if not pages:
        return []

    query_terms = _tokenize(query)
    if not query_terms:
        return [
            SearchHit(page=page, score=page.frontmatter.confidence, lexical_score=0.0, graph_score=0.0)
            for page in pages[:top_k]
        ]

    # 1. Hitung skor leksikal berbobot pada title, tags, summary, dan body
    lexical_scores: dict[str, float] = {}
    matched_by_id: dict[str, list[str]] = {}
    pages_by_id = {page.frontmatter.id.lower(): page for page in pages}

    for page in pages:
        pid = page.frontmatter.id.lower()
        title_text = page.frontmatter.title.lower()
        tags_text = " ".join(page.frontmatter.tags).lower()
        summary_text = page.summary.lower()
        body_text = page.body.lower()

        score = 0.0
        matched: list[str] = []
        for term in query_terms:
            hit = False
            if term in title_text:
                score += 3.5
                hit = True
            if term in tags_text:
                score += 2.5
                hit = True
            if term in summary_text:
                score += 1.5
                hit = True
            body_occurrences = body_text.count(term)
            if body_occurrences > 0:
                score += min(body_occurrences, 5) * 0.6
                hit = True
            if hit:
                matched.append(term)

        lexical_scores[pid] = score
        matched_by_id[pid] = matched

    # 2. Ekspansi graf 1-hop melalui sisi graf OKF
    neighbors = _load_okf_neighbors(config)
    graph_scores: dict[str, float] = defaultdict(float)
    via_relations: dict[str, list[str]] = defaultdict(list)

    for pid, lex_score in lexical_scores.items():
        if lex_score <= 0:
            continue
        source_page = pages_by_id[pid]
        for neighbor_id, rel_type in neighbors.get(pid, []):
            if neighbor_id in pages_by_id and neighbor_id != pid:
                graph_scores[neighbor_id] += lex_score * 0.35
                via_relations[neighbor_id].append(f"{source_page.slug} -[{rel_type}]->")

    # 3. Gabungkan skor akhir bersama faktor kepercayaan OKF
    hits: list[SearchHit] = []
    for pid, page in pages_by_id.items():
        lex = lexical_scores[pid]
        grp = graph_scores[pid]
        total = lex + grp
        if total <= 0:
            continue
        total *= 0.8 + 0.2 * page.frontmatter.confidence
        hits.append(
            SearchHit(
                page=page,
                score=round(total, 3),
                lexical_score=round(lex, 3),
                graph_score=round(grp, 3),
                matched_terms=matched_by_id[pid],
                via_relations=via_relations[pid],
            )
        )

    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:top_k]
