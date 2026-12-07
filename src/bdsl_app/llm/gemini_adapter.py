"""Gemini generateContent adapter (plan §7.5 provider #2).

REST through ``requests`` (DEMO-012); key from ``.env`` (plan §6), never
printed.  Failures raise so the corrector falls through to the next provider.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

import requests

from .base import env_key

API_TEMPLATE = ("https://generativelanguage.googleapis.com/v1beta/models/"
                "{model}:generateContent")
MAX_TOKENS = 512


class GeminiAdapter:
    """``Provider`` for ``llm.provider_order: gemini``."""

    name = "gemini"

    def __init__(self, cfg: dict[str, Any]) -> None:
        llm = dict(cfg.get("llm") or {})
        self.model = str(dict(llm.get("gemini") or {}).get("model", "gemini-flash-latest"))
        self._key = env_key("GEMINI_API_KEY")

    def available(self) -> bool:
        return bool(self._key)

    def complete(self, system: str, user: str, timeout_s: float) -> str:
        resp = requests.post(
            API_TEMPLATE.format(model=quote(self.model, safe="")),
            params={"key": str(self._key)},
            json={"system_instruction": {"parts": [{"text": system}]},
                  "contents": [{"role": "user", "parts": [{"text": user}]}],
                  "generationConfig": {"maxOutputTokens": MAX_TOKENS}},
            timeout=timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        cands = data.get("candidates") or []
        if not cands:
            raise ValueError("gemini response has no candidates")
        parts = (cands[0].get("content") or {}).get("parts") or []
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        if not text:
            raise ValueError("gemini response has no text content")
        return text
