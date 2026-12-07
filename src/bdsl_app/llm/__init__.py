"""LLM grammar correction — plan §7.5 / §M4 step 1."""

from __future__ import annotations

from typing import Any

from .base import Cache, Corrector, Provider, env_key

__all__ = ["Cache", "Corrector", "Provider", "build_corrector", "env_key"]


def build_corrector(cfg: dict[str, Any]) -> Corrector:
    """Corrector with the configured providers (missing keys -> unavailable)."""
    return Corrector(cfg)
