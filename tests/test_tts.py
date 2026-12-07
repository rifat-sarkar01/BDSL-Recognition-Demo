"""Unit tests for tts/* (plan §7.6 / §M4 step 2) — mocked, no network."""

from __future__ import annotations

import sys
import types as pytypes
import wave
from pathlib import Path

import pytest

from bdsl_app.tts import AudioPlayer, TTSManager, build_tts
from bdsl_app.tts.base import cache_path, cached_speak
from bdsl_app.tts.gtts_backend import GttsBackend
from bdsl_app.tts.mms_backend import MmsBackend

TEXT = "আমি ভাত খাই।"


# ------------------------------------------------------------------ cache ---
def test_cache_path_is_stable_and_backend_specific(tmp_path):
    a = cache_path(tmp_path, "gtts", "mp3", TEXT)
    b = cache_path(tmp_path, "gtts", "mp3", TEXT)
    c = cache_path(tmp_path, "mms", "wav", TEXT)
    assert a == b and a != c
    assert a.suffix == ".mp3" and c.suffix == ".wav"
    assert a.parent == tmp_path


def test_cached_speak_writes_once_then_hits(tmp_path):
    calls = {"n": 0}

    def synth(path: Path) -> None:
        calls["n"] += 1
        path.write_bytes(b"ID3fake")

    p1 = cached_speak(tmp_path, "gtts", "mp3", TEXT, synth)
    p2 = cached_speak(tmp_path, "gtts", "mp3", TEXT, synth)
    assert p1 == p2 and calls["n"] == 1
    assert Path(p1).exists()


def test_cached_speak_fail_soft_and_empty_text(tmp_path):
    def boom(path: Path) -> None:
        raise RuntimeError("no network")

    assert cached_speak(tmp_path, "gtts", "mp3", TEXT, boom) is None
    assert not (tmp_path / cache_path(tmp_path, "gtts", "mp3", TEXT).name).exists()
    assert cached_speak(tmp_path, "gtts", "mp3", "   ", lambda p: None) is None


def test_cached_speak_rejects_empty_artifact(tmp_path):
    def writes_nothing(path: Path) -> None:
        path.write_bytes(b"")

    assert cached_speak(tmp_path, "mms", "wav", TEXT, writes_nothing) is None


# ------------------------------------------------------------------ gtts ----
def test_gtts_backend_uses_cache_and_lang_bn(tmp_path, monkeypatch):
    seen = {}

    class FakeGTTS:
        def __init__(self, text, lang):
            seen["text"], seen["lang"] = text, lang

        def save(self, path):
            Path(path).write_bytes(b"fake-mp3")

    monkeypatch.setattr("gtts.gTTS", FakeGTTS)
    b = GttsBackend({"tts": {"cache_dir": str(tmp_path)}})
    p = b.speak(TEXT)
    assert p is not None and Path(p).exists()
    assert seen == {"text": TEXT, "lang": "bn"}
    # second call: cache hit, gTTS not constructed again
    seen.clear()
    assert b.speak(TEXT) == p and seen == {}


def test_gtts_backend_returns_none_on_network_error(tmp_path, monkeypatch):
    def boom(**kwargs):
        raise OSError("network down")

    monkeypatch.setattr("gtts.gTTS", boom)
    b = GttsBackend({"tts": {"cache_dir": str(tmp_path)}})
    assert b.speak(TEXT) is None                    # never raises (§7.6)


# ------------------------------------------------------------------- mms ----
def test_mms_preload_fails_soft_with_unknown_model():
    b = MmsBackend({"tts": {"mms_model": "definitely/not-a-real-model",
                            "cache_dir": "runs/tts_cache"}})
    assert b.preload() is False
    assert b.load_error                             # reason recorded, not raised


def test_mms_speak_none_when_model_unavailable(tmp_path):
    b = MmsBackend({"tts": {"mms_model": "definitely/not-a-real-model",
                            "cache_dir": str(tmp_path)}})
    assert b.speak(TEXT) is None


def test_mms_speak_writes_wav_with_injected_model(tmp_path):
    b = MmsBackend({"tts": {"cache_dir": str(tmp_path)}})

    class FakeProcessor:
        def __call__(self, text, return_tensors):
            return {"input_ids": "x"}

    class FakeConfig:
        sampling_rate = 16000

    class FakeModel:
        config = FakeConfig()

        def eval(self):
            return self

        def __call__(self, **inputs):
            import torch
            out = pytypes.SimpleNamespace()
            out.waveform = torch.zeros(1600, dtype=torch.float32)
            return out

    b._processor, b._model = FakeProcessor(), FakeModel()
    p = b.speak(TEXT)
    assert p is not None and Path(p).exists()
    with wave.open(p, "rb") as fh:
        assert fh.getframerate() == 16000 and fh.getnchannels() == 1
        assert fh.getnframes() == 1600
    # cached: second call does not synthesise
    assert b.speak(TEXT) == p


# ---------------------------------------------------------------- manager ----
class _FakeBackend:
    def __init__(self, name, paths):
        self.name = name
        self.ext = "mp3"
        self.paths = list(paths)
        self.preloaded = 0

    def speak(self, text):
        p = self.paths.pop(0) if self.paths else None
        return p

    def preload(self):
        self.preloaded += 1
        return True


def test_manager_tries_backends_in_config_order():
    m = TTSManager({"tts": {"backend_order": ["mms", "gtts"],
                            "cache_dir": "runs/tts_cache"}})
    assert [b.name for b in m.backends] == ["mms", "gtts"]


def test_manager_falls_through_and_records_backend():
    m = TTSManager({"tts": {"backend_order": ["gtts", "mms"]}})
    gtts, mms = _FakeBackend("gtts", []), _FakeBackend("mms", ["a.wav"])
    m.backends = [gtts, mms]
    assert m.speak(TEXT) == "a.wav" and m.last_backend == "mms"
    m.backends = [_FakeBackend("gtts", []), _FakeBackend("mms", [])]
    assert m.speak(TEXT) is None and m.last_backend is None


def test_manager_never_raises_when_backends_raise():
    class Exploding:
        name = "gtts"
        ext = "mp3"

        def speak(self, text):
            raise RuntimeError("boom")

    m = TTSManager({"tts": {"backend_order": ["gtts"]}})
    m.backends = [Exploding()]
    assert m.speak(TEXT) is None


def test_manager_preload_calls_each_backend():
    m = TTSManager({"tts": {"backend_order": ["gtts", "mms"]}})
    a, b = _FakeBackend("gtts", []), _FakeBackend("mms", [])
    m.backends = [a, b]
    assert m.preload() is True and a.preloaded == 1 and b.preloaded == 1


def test_build_tts_returns_manager():
    m = build_tts({"tts": {"backend_order": ["mms"]}})
    assert isinstance(m, TTSManager) and [b.name for b in m.backends] == ["mms"]


# ----------------------------------------------------------------- player ----
def test_player_without_pyside6_fails_soft(monkeypatch):
    # PySide6 is installed since DEMO-014; hide it at import time to
    # exercise the fail-soft path (playback failure shows a message and
    # never raises).  Note: sys.modules[name] = None segfaults PySide6's
    # importer on Python 3.14 (measured), so patch builtins.__import__.
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("PySide6"):
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    p = AudioPlayer()
    assert p.play("x.wav") is False
    assert "PySide6" in (p.error or "")


def test_player_new_sentence_stops_old(monkeypatch):
    events: list[str] = []

    class FakePlayer:
        def setAudioOutput(self, out):
            events.append("audio_out")

        def stop(self):
            events.append("stop")

        def setSource(self, url):
            events.append(f"source:{url}")

        def play(self):
            events.append("play")

        def state(self):
            return 1

    class FakeOut:
        pass

    qtcore = pytypes.ModuleType("PySide6.QtCore")

    class QUrl:
        @staticmethod
        def fromLocalFile(p):
            return p

    qtcore.QUrl = QUrl
    qtmult = pytypes.ModuleType("PySide6.QtMultimedia")
    qtmult.QAudioOutput = FakeOut
    qtmult.QMediaPlayer = FakePlayer
    pkg = pytypes.ModuleType("PySide6")
    monkeypatch.setitem(sys.modules, "PySide6", pkg)
    monkeypatch.setitem(sys.modules, "PySide6.QtCore", qtcore)
    monkeypatch.setitem(sys.modules, "PySide6.QtMultimedia", qtmult)

    p = AudioPlayer()
    assert p.play("one.wav") is True and p.last_path == "one.wav"
    assert p.play("two.wav") is True
    # the second play stopped the first (new sentence stops old audio, §7.6)
    stop_idx = events.index("stop", events.index("source:one.wav") + 1)
    assert stop_idx < events.index("source:two.wav")
    assert p.is_playing is True
    p.stop()
