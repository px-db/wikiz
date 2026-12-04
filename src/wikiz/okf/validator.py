"""Validator kontrak skema Open Knowledge Format berbasis JSON Schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema

from wikiz.config import WikizConfig


def _load_schema(config: WikizConfig, filename: str) -> dict[str, Any]:
    schema_path: Path = config.schemas_dir / filename
    if not schema_path.exists():
        raise FileNotFoundError(f"Skema OKF tidak ditemukan: {schema_path}")
    return json.loads(schema_path.read_text(encoding="utf-8"))


def _validate_with_schema(payload: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(payload), key=lambda err: list(err.path))
    formatted: list[str] = []
    for err in errors:
        field_path = ".".join(str(part) for part in err.path) or "<root>"
        formatted.append(f"[{field_path}] {err.message}")
    return formatted


def validate_frontmatter_dict(config: WikizConfig, frontmatter: dict[str, Any]) -> list[str]:
    """Validasi dictionary frontmatter halaman wiki terhadap skema OKF."""
    schema = _load_schema(config, "wiki-frontmatter.schema.json")
    return _validate_with_schema(frontmatter, schema)


def validate_entity_dict(config: WikizConfig, entity: dict[str, Any]) -> list[str]:
    """Validasi dictionary entitas OKF terhadap entity.schema.json."""
    schema = _load_schema(config, "entity.schema.json")
    return _validate_with_schema(entity, schema)


def validate_relations_dict(config: WikizConfig, graph: dict[str, Any]) -> list[str]:
    """Validasi dictionary graf relasi OKF terhadap relations.schema.json."""
    schema = _load_schema(config, "relations.schema.json")
    return _validate_with_schema(graph, schema)
