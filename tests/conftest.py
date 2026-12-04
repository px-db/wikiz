"""Fixture bersama untuk pengujian unit Wikiz."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from wikiz.config import WikizConfig

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def temp_workspace(tmp_path: Path) -> WikizConfig:
    """Siapkan salinan ruang kerja knowledge/ terisolasi untuk pengujian."""
    kdir = tmp_path / "knowledge"
    (kdir / "raw").mkdir(parents=True)
    (kdir / "okf" / "entities").mkdir(parents=True)
    (kdir / "okf" / "relations").mkdir(parents=True)
    (kdir / "okf" / "schemas").mkdir(parents=True)
    (kdir / "wiki" / "concepts").mkdir(parents=True)
    (kdir / "wiki" / "guides").mkdir(parents=True)
    (kdir / "wiki" / "syntheses").mkdir(parents=True)
    (kdir / "prompts").mkdir(parents=True)

    shutil.copytree(REPO_ROOT / "knowledge" / "okf" / "schemas", kdir / "okf" / "schemas", dirs_exist_ok=True)
    shutil.copytree(REPO_ROOT / "knowledge" / "prompts", kdir / "prompts", dirs_exist_ok=True)

    return WikizConfig(
        root_dir=tmp_path,
        knowledge_dir=kdir,
        offline=True,
    )
