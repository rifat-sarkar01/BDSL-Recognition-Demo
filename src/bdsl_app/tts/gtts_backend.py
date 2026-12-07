"""gTTS backend (plan §7.6: needs internet)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import DEFAULT_CACHE_DIR, cached_speak


class GttsBackend:
    """``TTSBackend`` via Google Translate TTS (``lang='bn'``)."""

    name = "gtts"
    ext = "mp3"

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        cache = dict((cfg or {}).get("tts") or {}).get("cache_dir")
        self.cache_dir = Path(cache) if cache else DEFAULT_CACHE_DIR
        if not self.cache_dir.is_absolute():
            from ..config import REPO_ROOT
            self.cache_dir = REPO_ROOT / self.cache_dir

    def speak(self, text: str) -> str | None:
        def synth(path: Path) -> None:
            from gtts import gTTS
            gTTS(text=text, lang="bn").save(str(path))

        return cached_speak(self.cache_dir, self.name, self.ext, text, synth)
