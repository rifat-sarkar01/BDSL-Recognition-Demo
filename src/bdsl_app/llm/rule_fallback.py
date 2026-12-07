"""Plan §7.5 terminal fallback: join top-1 words with spaces, end with "।"."""

from __future__ import annotations

from typing import Sequence

from ..types import WordEvent


def rule_correct(words: Sequence[WordEvent], labels: Sequence[str]) -> tuple[list[str], str]:
    """Deterministic fallback — no network, no validation needed."""
    chosen = [labels[int(w.idx)] if 0 <= int(w.idx) < len(labels) else "" for w in words]
    chosen = [c for c in chosen if c]
    sentence = " ".join(chosen) + ("।" if chosen else "")
    return chosen, sentence
