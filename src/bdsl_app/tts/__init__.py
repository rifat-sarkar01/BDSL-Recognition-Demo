"""TTS chain — plan §7.6: order from config (``tts.backend_order``).

``TTSManager`` implements the frozen §5 ``TTSBackend.speak``: it tries each
configured backend in order and returns the first audio path (``None`` when
every backend fails — never raises).  ``preload()`` warms the offline MMS
model once at start-up from a worker thread (plan §7.6 / §M5).
"""

from __future__ import annotations

from typing import Any

from .base import TTSBackend
from .gtts_backend import GttsBackend
from .mms_backend import MmsBackend
from .player import AudioPlayer

__all__ = ["AudioPlayer", "GttsBackend", "MmsBackend", "TTSBackend",
           "TTSManager", "build_tts"]


class TTSManager:
    """Ordered backend chain (plan §7.6 ``backend_order``)."""

    name = "chain"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        order = list(dict(cfg.get("tts") or {}).get("backend_order") or ["gtts", "mms"])
        built: dict[str, TTSBackend] = {"gtts": GttsBackend(cfg), "mms": MmsBackend(cfg)}
        self.backends: list[TTSBackend] = [built[n] for n in order if n in built]
        self.last_backend: str | None = None

    def speak(self, text: str) -> str | None:
        for b in self.backends:
            try:
                path = b.speak(text)
            except Exception:                # §7.6: a TTS failure never crashes
                continue
            if path is not None:
                self.last_backend = b.name
                return path
        self.last_backend = None
        return None

    def preload(self) -> bool:
        """Warm every backend that has a ``preload`` (MMS); True if all ok."""
        ok = True
        for b in self.backends:
            pre = getattr(b, "preload", None)
            if callable(pre):
                ok = bool(pre()) and ok
        return ok


def build_tts(cfg: dict[str, Any]) -> TTSManager:
    return TTSManager(cfg)
