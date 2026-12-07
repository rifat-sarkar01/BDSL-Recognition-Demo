"""Segmenter selection — plan §6 ``segmenter.mode`` (gated | sliding)."""

from __future__ import annotations

from ..config import get_cfg
from ..types import Segmenter
from .gate import GatedSegmenter
from .sliding import SlidingSegmenter

__all__ = ["GatedSegmenter", "SlidingSegmenter", "build_segmenter"]


def build_segmenter(cfg: dict, mode: str | None = None) -> Segmenter:
    """Instantiate the configured segmenter (``mode`` overrides the config)."""
    chosen = mode or str(get_cfg(cfg, "segmenter.mode", "gated"))
    if chosen == "gated":
        return GatedSegmenter.from_config(cfg)
    if chosen == "sliding":
        return SlidingSegmenter.from_config(cfg)
    raise ValueError(f"unknown segmenter mode: {chosen!r} (expected gated|sliding)")
