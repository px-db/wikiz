"""Model data Pydantic untuk frontmatter OKF, halaman wiki, graf, dan hasil audit."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

PageType = Literal["concept", "entity", "guide", "synthesis", "system", "person"]
PageStatus = Literal["draft", "active", "verified", "disputed", "deprecated"]
CredibilityLevel = Literal["low", "medium", "high"]
RelationType = Literal[
    "relates_to",
    "depends_on",
    "part_of",
    "contradicts",
    "implements",
    "extends",
    "derived_from",
]


def utc_now_iso() -> str:
    """Kembalikan timestamp ISO-8601 UTC dengan akhiran Z."""
    return datetime.now(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


class SourceRef(BaseModel):
    """Rujukan sumber mentah sesuai konvensi OKF."""

    path: str
    title: str | None = None
    credibility: CredibilityLevel = "medium"
    excerpt: str | None = None


class RelationRef(BaseModel):
    """Relasi terarah dari satu konsep ke konsep lain."""

    target: str
    type: RelationType = "relates_to"
    note: str | None = None


class WikiFrontmatter(BaseModel):
    """Skema YAML frontmatter halaman wiki Wikiz berbasis OKF."""

    id: str = Field(pattern=r"^okf:[a-z0-9-]+:[a-z0-9-]+$")
    title: str = Field(min_length=1)
    type: PageType = "concept"
    status: PageStatus = "draft"
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    tags: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    sources: list[SourceRef] = Field(default_factory=list)
    relations: list[RelationRef] = Field(default_factory=list)

    @field_validator("tags", mode="before")
    @classmethod
    def _normalize_tags(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        return [str(value).strip()]


class WikiPage(BaseModel):
    """Representasi lengkap satu halaman wiki Markdown."""

    path: Path
    relative_path: str
    slug: str
    category: str
    frontmatter: WikiFrontmatter
    body: str
    summary: str
    wikilinks: list[str] = Field(default_factory=list)


class OKFEntity(BaseModel):
    """Entitas terstruktur di knowledge/okf/entities/."""

    id: str
    slug: str
    title: str
    type: PageType
    status: PageStatus
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str = ""
    wiki_path: str
    tags: list[str] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    updated_at: str


class OKFEdge(BaseModel):
    """Satu sisi graf relasi antar-entitas OKF."""

    source: str
    target: str
    type: str
    note: str | None = None
    origin: Literal["frontmatter", "wikilink"] = "frontmatter"


class OKFRelationsGraph(BaseModel):
    """Graf relasi terkompilasi di knowledge/okf/relations/graph.yaml."""

    version: str = "1.0"
    updated_at: str = Field(default_factory=utc_now_iso)
    edges: list[OKFEdge] = Field(default_factory=list)


class LintIssue(BaseModel):
    """Satu temuan hasil audit kesehatan wiki."""

    severity: Literal["error", "warning", "info"]
    code: str
    path: str
    message: str
    suggestion: str | None = None


class MergeCandidate(BaseModel):
    """Pasangan halaman yang berpotensi digabungkan."""

    page_a: str
    page_b: str
    similarity: float
    reason: str


class LintReport(BaseModel):
    """Laporan lengkap hasil pemeriksaan `wikiz lint`."""

    issues: list[LintIssue] = Field(default_factory=list)
    total_pages: int = 0
    total_entities: int = 0
    broken_links: list[str] = Field(default_factory=list)
    orphan_pages: list[str] = Field(default_factory=list)
    disputed_pages: list[str] = Field(default_factory=list)
    unprocessed_raw: list[str] = Field(default_factory=list)
    merge_candidates: list[MergeCandidate] = Field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return any(issue.severity == "error" for issue in self.issues)
