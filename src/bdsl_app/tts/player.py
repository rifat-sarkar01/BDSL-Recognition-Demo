"""Audio playback via ``QMediaPlayer`` (plan §7.6).

PySide6 is **not installed yet** (M5 adds it — see DEMO-012); the import is
lazy so the rest of the TTS stack works headless (M4 CLI stops at the audio
file).  A new sentence stops the old audio (plan §7.6).  Unit tests inject a
fake PySide6 module; no real playback is attempted in tests.
"""

from __future__ import annotations

from typing import Any


class AudioPlayer:
    """One ``QMediaPlayer`` + ``QAudioOutput`` pair (§7.6 playback)."""

    def __init__(self) -> None:
        self._player: Any = None
        self._out: Any = None
        self.last_path: str | None = None
        self.available = False
        self.error: str | None = None

    def _ensure(self) -> bool:
        if self._player is not None:
            return True
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
        except ImportError as exc:
            self.error = f"PySide6 unavailable: {exc}"
            return False
        self._out = QAudioOutput()
        self._player = QMediaPlayer()
        self._player.setAudioOutput(self._out)
        self.available = True
        return True

    def play(self, path: str) -> bool:
        """Play ``path``; a new sentence stops the previous one (§7.6)."""
        if not self._ensure():
            return False
        from PySide6.QtCore import QUrl
        self.last_path = path
        self._player.stop()                    # new sentence stops the old audio
        self._player.setSource(QUrl.fromLocalFile(path))
        self._player.play()
        return True

    def stop(self) -> None:
        if self._player is not None:
            self._player.stop()

    @property
    def is_playing(self) -> bool:
        return self._player is not None and self._player.state() == 1  # PlaybackState.PlayingState
