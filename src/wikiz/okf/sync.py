"""Sinkronisasi dua arah antara halaman wiki Markdown dan lapisan OKF."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from wikiz.config import WikizConfig
from wikiz.models import OKFEdge, OKFEntity, OKFRelationsGraph, utc_now_iso
from wikiz.wiki.parser import load_wiki_pages, resolve_wiki_target_index


@dataclass
class SyncOKFResult:
    """Ringkasan hasil sinkronisasi lapisan OKF."""

    entities_written: int = 0
    edges_count: int = 0
    removed_entities: list[str] = field(default_factory=list)
    out_of_sync_files: list[str] = field(default_factory=list)


def _dump_yaml(data: dict[str, Any]) -> str:
    return (
        yaml.safe_dump(
            data,
            allow_unicode=True,
            sort_keys=False,
            default_flow_style=False,
            width=100,
        ).strip()
        + "\n"
    )


def _build_expected_entities_and_edges(
    config: WikizConfig,
) -> tuple[dict[str, OKFEntity], list[OKFEdge], str]:
    pages, _ = load_wiki_pages(config)
    target_index = resolve_wiki_target_index(pages)

    entities: dict[str, OKFEntity] = {}
    edges: list[OKFEdge] = []
    seen_edge_keys: set[tuple[str, str, str]] = set()
    latest_updated = ""

    for page in pages:
        fm = page.frontmatter
        if fm.updated_at > latest_updated:
            latest_updated = fm.updated_at

        entity = OKFEntity(
            id=fm.id,
            slug=page.slug,
            title=fm.title,
            type=fm.type,
            status=fm.status,
            confidence=fm.confidence,
            summary=page.summary,
            wiki_path=f"wiki/{page.relative_path}",
            tags=fm.tags,
            sources=fm.sources,
            updated_at=fm.updated_at,
        )
        entities[page.slug] = entity

        # 1. Relasi eksplisit dari frontmatter
        for rel in fm.relations:
            resolved_target = target_index.get(rel.target.lower())
            target_id = resolved_target.frontmatter.id if resolved_target else rel.target
            edge_key = (fm.id, target_id, rel.type)
            if edge_key not in seen_edge_keys:
                seen_edge_keys.add(edge_key)
                edges.append(
                    OKFEdge(
                        source=fm.id,
                        target=target_id,
                        type=rel.type,
                        note=rel.note,
                        origin="frontmatter",
                    )
                )

        # 2. Relasi implisit dari [[wikilinks]] yang ter-resolve ke halaman valid
        for link_slug in page.wikilinks:
            linked_page = target_index.get(link_slug)
            if not linked_page or linked_page.frontmatter.id == fm.id:
                continue
            target_id = linked_page.frontmatter.id
            # Hindari duplikasi edge apabila sudah ada relasi eksplisit ke target yang sama
            if any(src == fm.id and tgt == target_id for (src, tgt, _) in seen_edge_keys):
                continue
            edge_key = (fm.id, target_id, "relates_to")
            if edge_key not in seen_edge_keys:
                seen_edge_keys.add(edge_key)
                edges.append(
                    OKFEdge(
                        source=fm.id,
                        target=target_id,
                        type="relates_to",
                        note=f"Tautan wikilink dari {page.slug}",
                        origin="wikilink",
                    )
                )

    edges.sort(key=lambda e: (e.source, e.target, e.type))
    graph_timestamp = latest_updated or utc_now_iso()
    return entities, edges, graph_timestamp


def sync_okf(config: WikizConfig, check_only: bool = False) -> SyncOKFResult:
    """Sinkronkan entitas dan graf relasi OKF dari seluruh halaman wiki."""
    config.entities_dir.mkdir(parents=True, exist_ok=True)
    config.relations_dir.mkdir(parents=True, exist_ok=True)

    entities, edges, graph_timestamp = _build_expected_entities_and_edges(config)
    result = SyncOKFResult(edges_count=len(edges))

    expected_filenames = {f"{slug}.yaml" for slug in entities}
    for existing_file in sorted(config.entities_dir.glob("*.yaml")):
        if existing_file.name not in expected_filenames:
            result.removed_entities.append(existing_file.name)
            if check_only:
                result.out_of_sync_files.append(str(existing_file))
            else:
                existing_file.unlink()

    for slug, entity in sorted(entities.items()):
        entity_path: Path = config.entities_dir / f"{slug}.yaml"
        serialized = _dump_yaml(entity.model_dump(mode="json", exclude_none=True))
        current = entity_path.read_text(encoding="utf-8") if entity_path.exists() else None
        if current != serialized:
            if check_only:
                result.out_of_sync_files.append(str(entity_path))
            else:
                entity_path.write_text(serialized, encoding="utf-8")
        result.entities_written += 1

    graph = OKFRelationsGraph(version="1.0", updated_at=graph_timestamp, edges=edges)
    graph_serialized = _dump_yaml(graph.model_dump(mode="json", exclude_none=True))
    graph_path = config.relations_file
    current_graph = graph_path.read_text(encoding="utf-8") if graph_path.exists() else None
    if current_graph != graph_serialized:
        if check_only:
            result.out_of_sync_files.append(str(graph_path))
        else:
            graph_path.write_text(graph_serialized, encoding="utf-8")

    return result
