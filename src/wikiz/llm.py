"""Antarmuka LLM berbasis LiteLLM dengan dukungan mode luring deterministik."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from wikiz.config import WikizConfig


def _has_api_key_for_model(model: str) -> bool:
    """Periksa apakah kredensial API relevan tersedia di lingkungan."""
    lowered = model.lower()
    if lowered.startswith("ollama/") or lowered.startswith("ollama_chat/"):
        return True
    if lowered.startswith("gemini/"):
        return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    if lowered.startswith("anthropic/") or "claude" in lowered:
        return bool(os.getenv("ANTHROPIC_API_KEY"))
    return bool(
        os.getenv("OPENAI_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("ANTHROPIC_API_KEY")
        or os.getenv("LITELLM_API_KEY")
    )


def _strip_json_fences(raw_text: str) -> str:
    match = re.search(r"```(?:json)?\s*(.*?)```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return raw_text.strip()


class LLMClient:
    """Pembungkus LiteLLM untuk tugas ingest dan sintesis query."""

    def __init__(self, config: WikizConfig) -> None:
        self.config = config

    @property
    def is_online_ready(self) -> bool:
        return not self.config.offline and _has_api_key_for_model(self.config.model)

    def load_prompt(self, name: str, default: str = "") -> str:
        prompt_path: Path = self.config.prompts_dir / f"{name}.md"
        if prompt_path.exists():
            return prompt_path.read_text(encoding="utf-8")
        return default

    def complete_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        """Panggil LiteLLM chat completion dan kembalikan teks respons."""
        if not self.is_online_ready:
            raise RuntimeError("Mode luring aktif atau kunci API LLM belum dikonfigurasi.")

        import litellm  # impor malas agar startup CLI tetap cepat

        response = litellm.completion(
            model=self.config.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
        )
        return str(response.choices[0].message.content or "").strip()

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Panggil LLM dan parsing keluarannya sebagai JSON."""
        raw = self.complete_text(system_prompt, user_prompt, temperature=0.1)
        cleaned = _strip_json_fences(raw)
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("Keluaran JSON LLM harus berupa objek.")
        return data
