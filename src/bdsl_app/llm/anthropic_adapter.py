"""Anthropic Messages API adapter (plan §7.5 provider #1).

Uses the REST API through ``requests`` (DEMO-012) — no SDK dependency.  The
key comes from ``.env`` (plan §6) and is never logged or printed.  Any
failure (missing key, timeout, HTTP error) surfaces as an exception so the
corrector's fallback chain moves on.
"""

from __future__ import annotations

from typing import Any

import requests

from .base import env_key

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
MAX_TOKENS = 512                     # enough for the short JSON object (§7.5 rule 5)


class AnthropicAdapter:
    """``Provider`` for ``llm.provider_order: anthropic``."""

    name = "anthropic"

    def __init__(self, cfg: dict[str, Any]) -> None:
        llm = dict(cfg.get("llm") or {})
        self.model = str(dict(llm.get("anthropic") or {}).get("model", "claude-haiku-5-5"))
        self._key = env_key("ANTHROPIC_API_KEY")

    def available(self) -> bool:
        return bool(self._key)

    def complete(self, system: str, user: str, timeout_s: float) -> str:
        resp = requests.post(
            API_URL,
            headers={"x-api-key": str(self._key),
                     "anthropic-version": API_VERSION,
                     "content-type": "application/json"},
            json={"model": self.model, "max_tokens": MAX_TOKENS, "system": system,
                  "messages": [{"role": "user", "content": user}]},
            timeout=timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        parts = data.get("content") or []
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        if not text:
            raise ValueError("anthropic response has no text content")
        return text
