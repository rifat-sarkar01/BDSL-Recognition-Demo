"""Unit tests for cli.py (plan §M3 step 2)."""

from __future__ import annotations

import numpy as np

from bdsl_app.cli import format_report, load_labels, main
from bdsl_app.models.ensemble import model_out
from bdsl_app.pipeline.runner import RunResult, SegmentRecord
from bdsl_app.types import WordEvent

N = 550


def _out(name: str, top1: int, p1: float) -> object:
    p = np.full(N, (1.0 - p1) / (N - 1), dtype=np.float32)
    p[top1] = p1
    return model_out(name, p, ms=1.5)


def _sample_result() -> RunResult:
    a, b, e = _out("gcn_joint", 7, 0.8), _out("gcn_fused", 7, 0.7), _out("ensemble", 7, 0.75)
    ev = WordEvent(t_start=0.3, t_end=1.7, a=a, b=b, ens=e,
                   status="accepted", idx=7)
    rec = SegmentRecord(t_start=0.3, t_end=1.7, a=a, b=b, ens=e, word=ev)
    return RunResult(source="demo.mp4", n_frames=50, stream_s=1.7, wall_s=0.42,
                     segments=[rec], words=[ev], sentences=[[ev]])


def test_load_labels_is_ascii_and_complete():
    labels = load_labels()
    assert len(labels) == 550
    assert all(isinstance(s, str) and s and s.isascii() for s in labels)


def test_format_report_sections():
    labels = load_labels()
    out = format_report(_sample_result(), labels, top_k=3)
    assert "source: demo.mp4" in out
    assert "segments: 1  words: 1 (accepted 1, uncertain 0)  sentences: 1" in out
    assert "[seg 1] 0.30-1.70s" in out
    assert "gcn_joint" in out and "gcn_fused" in out and "ensemble" in out
    assert "word sequence:" in out and "sentence 1:" in out
    assert out.isascii()                      # cp1252 console (measured)


def test_format_report_empty_run():
    labels = load_labels()
    res = RunResult(source="x.mp4", n_frames=0, stream_s=0.0, wall_s=0.0)
    out = format_report(res, labels)
    assert "word sequence: (none)" in out
    assert "segments: 0" in out


def test_main_runs_and_returns_zero(capsys):
    created = {}

    class FakeRunner:
        def __init__(self, cfg):
            created["cfg"] = cfg

        def run_video(self, path):
            created["path"] = path
            return _sample_result()

        def close(self):
            created["closed"] = True

    rc = main(["--video", "demo.mp4"], runner_factory=FakeRunner)
    assert rc == 0
    assert created["path"] == "demo.mp4" and created["closed"]
    out = capsys.readouterr().out
    assert "word sequence:" in out


def test_main_missing_video_returns_error(tmp_path, capsys):
    missing = str(tmp_path / "nope.mp4")

    class FakeRunner:
        def __init__(self, cfg):
            pass

        def run_video(self, path):
            raise FileNotFoundError(path)

        def close(self):
            pass

    rc = main(["--video", missing], runner_factory=FakeRunner)
    assert rc == 2
    assert "not found" in capsys.readouterr().err


def test_main_applies_mode_and_vocab_overrides():
    seen = {}

    class FakeRunner:
        def __init__(self, cfg):
            seen["mode"] = cfg.get("segmenter", {}).get("mode")
            seen["vocab"] = cfg.get("words", {}).get("vocab_preset")

        def run_video(self, path):
            return _sample_result()

        def close(self):
            pass

    rc = main(["--video", "x.mp4", "--mode", "sliding", "--vocab", "demo38"],
              runner_factory=FakeRunner)
    assert rc == 0
    assert seen["mode"] == "sliding" and seen["vocab"] == "demo38"
