"""TTS backends — plan §7.6 / §M4 step 2.

Frozen §5: ``TTSBackend.speak(text) -> str | None`` (audio path, ``None`` on
failure — a TTS failure shows a status message and never crashes).  Every
backend caches by text hash in ``tts.cache_dir`` (``runs/tts_cache``).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Protocol

from ..config import REPO_ROOT

DEFAULT_CACHE_DIR = REPO_ROOT / "runs" / "tts_cache"


class TTSBackend(Protocol):                    # plan §5
    name: str
    ext: str

    def speak(self, text: str) -> str | None: ...


def cache_path(cache_dir: Path | str, backend: str, ext: str, text: str) -> Path:
    """``<cache_dir>/<backend>_<sha256(text)[:12]>.<ext>`` (plan §7.6)."""
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return Path(cache_dir) / f"{backend}_{h}.{ext}"


def cached_speak(cache_dir: Path | str, backend: str, ext: str, text: str,
                 synth: Callable[[Path], None]) -> str | None:
    """Return the cached file or run ``synth(path)`` once and remember it.

    ``synth`` writes the file; any exception (network, model, disk) means the
    backend fails soft and returns ``None`` (plan §7.6).
    """
    if not text or not text.strip():
        return None
    path = cache_path(cache_dir, backend, ext, text)
    if path.exists() and path.stat().st_size > 0:
        return str(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        synth(path)
    except Exception:
        return None
    if not path.exists() or path.stat().st_size == 0:
        return None
    return str(path)
