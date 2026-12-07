"""MMS-TTS Bengali backend (plan §7.6: offline; load once at start-up).

The model ``facebook/mms-tts-ben`` is loaded with ``local_files_only=True``
so synthesis never needs the network (plan §M4 step 4: tested with the
network off).  The download itself happened once at setup (model present in
the Hugging Face cache — measured 2026-12-07).  ``preload()`` is called from
a worker thread at start-up (plan §7.6 / §M5 threads); ``speak`` synthesises
lazily if the model is not loaded yet and returns ``None`` on any failure.
"""

from __future__ import annotations

import threading
import wave
from pathlib import Path
from typing import Any

from .base import DEFAULT_CACHE_DIR, cached_speak

DEFAULT_MODEL = "facebook/mms-tts-ben"


class MmsBackend:
    """``TTSBackend`` wrapping transformers MMS-TTS (wav output)."""

    name = "mms"
    ext = "wav"

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        tts = dict((cfg or {}).get("tts") or {})
        self.model_id = str(tts.get("mms_model") or DEFAULT_MODEL)
        cache = tts.get("cache_dir")
        self.cache_dir = Path(cache) if cache else DEFAULT_CACHE_DIR
        if not self.cache_dir.is_absolute():
            from ..config import REPO_ROOT
            self.cache_dir = REPO_ROOT / self.cache_dir
        self._lock = threading.Lock()
        self._processor: Any = None
        self._model: Any = None
        self.load_error: str | None = None

    # ----------------------------------------------------------- lifecycle --
    def preload(self) -> bool:
        """Load processor+model once (call from a worker thread, §7.6)."""
        with self._lock:
            if self._model is not None:
                return True
            try:
                from transformers import AutoProcessor, VitsModel
                self._processor = AutoProcessor.from_pretrained(
                    self.model_id, local_files_only=True)
                self._model = VitsModel.from_pretrained(
                    self.model_id, local_files_only=True)
                self._model.eval()
                self.load_error = None
                return True
            except Exception as exc:          # never crash the app (§7.6)
                self.load_error = f"{type(exc).__name__}: {exc}"
                return False

    # ---------------------------------------------------------- §5 speak --
    def speak(self, text: str) -> str | None:
        def synth(path: Path) -> None:
            if not self.preload():
                raise RuntimeError(self.load_error or "MMS model unavailable")
            import numpy as np
            import torch
            with self._lock:
                inputs = self._processor(text=text, return_tensors="pt")
                with torch.no_grad():
                    waveform = self._model(**inputs).waveform
                sr = int(getattr(self._model.config, "sampling_rate", 16000))
            audio = waveform.squeeze().cpu().numpy()
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            # int16 PCM via the wave module keeps the dependency surface tiny
            pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
            with wave.open(str(path), "wb") as fh:
                fh.setnchannels(1)
                fh.setsampwidth(2)
                fh.setframerate(sr)
                fh.writeframes(pcm.tobytes())

        return cached_speak(self.cache_dir, self.name, self.ext, text, synth)
