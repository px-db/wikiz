"""Konfigurasi ruang kerja Wikiz."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field


class WikizConfig(BaseModel):
    """Konfigurasi jalur dan model LLM untuk Wikiz."""

    root_dir: Path = Field(default_factory=Path.cwd)
    knowledge_dir: Path = Field(default_factory=lambda: Path("knowledge"))
    model: str = Field(default="gpt-4o-mini")
    offline: bool = Field(default=False)
    index_filename: str = Field(default="index.md")
    log_filename: str = Field(default="log.md")

    @property
    def resolved_knowledge_dir(self) -> Path:
        if self.knowledge_dir.is_absolute():
            return self.knowledge_dir
        return self.root_dir / self.knowledge_dir

    @property
    def raw_dir(self) -> Path:
        return self.resolved_knowledge_dir / "raw"

    @property
    def okf_dir(self) -> Path:
        return self.resolved_knowledge_dir / "okf"

    @property
    def entities_dir(self) -> Path:
        return self.okf_dir / "entities"

    @property
    def relations_dir(self) -> Path:
        return self.okf_dir / "relations"

    @property
    def relations_file(self) -> Path:
        return self.relations_dir / "graph.yaml"

    @property
    def schemas_dir(self) -> Path:
        return self.okf_dir / "schemas"

    @property
    def wiki_dir(self) -> Path:
        return self.resolved_knowledge_dir / "wiki"

    @property
    def prompts_dir(self) -> Path:
        return self.resolved_knowledge_dir / "prompts"

    @property
    def index_file(self) -> Path:
        primary = self.wiki_dir / self.index_filename
        if primary.exists():
            return primary
        alt = self.wiki_dir / "_index.md"
        return alt if alt.exists() else primary

    @property
    def log_file(self) -> Path:
        primary = self.wiki_dir / self.log_filename
        if primary.exists():
            return primary
        alt = self.wiki_dir / "changelog.md"
        return alt if alt.exists() else primary

    @property
    def ingest_state_file(self) -> Path:
        return self.wiki_dir / ".ingest-state.json"

    @classmethod
    def from_env(
        cls,
        knowledge_dir: Path | None = None,
        root_dir: Path | None = None,
        offline: bool | None = None,
    ) -> WikizConfig:
        """Muat konfigurasi dari .env dan variabel lingkungan."""
        base = (root_dir or Path.cwd()).resolve()
        load_dotenv(base / ".env", override=False)

        env_kdir = os.getenv("WIKIZ_KNOWLEDGE_DIR", "knowledge")
        kdir = knowledge_dir if knowledge_dir is not None else Path(env_kdir)
        env_offline = os.getenv("WIKIZ_OFFLINE", "false").strip().lower() in {"1", "true", "yes"}
        return cls(
            root_dir=base,
            knowledge_dir=kdir,
            model=os.getenv("WIKIZ_MODEL", "gpt-4o-mini"),
            offline=env_offline if offline is None else offline,
            index_filename=os.getenv("WIKIZ_INDEX_FILE", "index.md"),
            log_filename=os.getenv("WIKIZ_LOG_FILE", "log.md"),
        )
