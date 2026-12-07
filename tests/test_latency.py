"""Unit tests for eval/latency.py (plan §M6 step 4, DEMO-016)."""

from __future__ import annotations

import json
from pathlib import Path

from bdsl_app.eval import latency as la


def test_pct_matches_runstats_nearest_rank():
    values = [10.0, 1.0, 2.0, 3.0, 100.0]
    assert la.pct(values, 0.50) == 3.0
    assert la.pct(values, 0.95) == 100.0
    assert la.pct(values, 1.0) == 100.0
    assert la.pct([], 0.5) is None
    assert la.stats([1.111, 2.226]) == {
        "n": 2, "p50": 1.11, "p95": 2.23, "max": 2.23}


def test_paired_spans_joins_by_n_and_tracks_unpaired():
    events = [
        {"kind": "commit", "n": 1, "t_mono": 1.0},
        {"kind": "commit", "n": 2, "t_mono": 2.0},
        {"kind": "llm", "n": 1, "t_mono": 1.025},
        {"kind": "llm", "n": 3, "t_mono": 3.1},
    ]
    spans, meta = la.paired_spans(events, "commit", "llm")
    assert spans == [25.0]
    assert meta == {"first_n": 2, "second_n": 2, "paired": 1,
                    "unpaired_first": 1, "unpaired_second": 1}


def _write_run(path: Path):
    path.mkdir()
    events = [
        {"kind": "segment", "landmark_ms": 10.1, "infer_ms": 20.0},
        {"kind": "segment", "landmark_ms": 12.2, "infer_ms": 30.0},
        {"kind": "commit", "n": 7, "t_mono": 1.0},
        {"kind": "llm", "n": 7, "t_mono": 1.025},
        {"kind": "tts", "n": 7, "t_mono": 1.1},
    ]
    (path / "events.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    summary = {
        "latency_ms": {
            "landmark_ms": {"n": 10, "p50": 11.5, "p95": 20.0, "max": 30.0},
            "infer_ms": {"n": 2, "p50": 25.0, "p95": 30.0, "max": 30.0},
            "llm_ms": {"n": 1, "p50": 0.2, "p95": 0.2, "max": 0.2},
            "tts_ms": {"n": 1, "p50": 4.0, "p95": 4.0, "max": 4.0},
        },
        "counts": {"commits": 1}, "run": {"tag": "test"},
    }
    (path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def test_compute_derives_four_stages(tmp_path: Path):
    run = tmp_path / "run1"
    _write_run(run)
    res = la.compute(run)
    s = res["stages"]
    # Capture→landmarks uses summary's per-frame aggregate.
    assert s["capture_to_landmarks"]["n"] == 10
    assert s["capture_to_landmarks"]["p50"] == 11.5
    # Segment→words uses per-segment event timings.
    assert s["segment_to_words"]["n"] == 2
    assert s["segment_to_words"]["p50"] == 20.0
    assert s["segment_to_words"]["p95"] == 30.0
    assert s["segment_to_words"]["summary_crosscheck"]["n"] == 2
    assert s["segment_to_words"]["segment_landmark_crosscheck"]["n"] == 2
    # Commit→LLM and LLM→audio spans are matched by sentence n.
    assert s["commit_to_llm"]["n"] == 1
    assert s["commit_to_llm"]["p50"] == 25.0
    assert s["llm_to_audio"]["n"] == 1
    assert s["llm_to_audio"]["p50"] == 75.0
    assert s["llm_to_audio"]["summary_crosscheck"]["p50"] == 4.0


def test_load_run_requires_both_artifacts(tmp_path: Path):
    try:
        la.load_run(tmp_path)
    except FileNotFoundError as e:
        assert "events.jsonl" in str(e) and "summary.json" in str(e)
    else:
        raise AssertionError("missing run artifacts should raise")


def test_write_table_uses_injected_directory(tmp_path: Path):
    run = tmp_path / "run1"
    _write_run(run)
    res = la.compute(run)
    out = la.write_table(res, tables_dir=tmp_path / "tables")
    text = out.read_text(encoding="utf-8")
    assert out.name == "m6_latency.md"
    assert "capture → landmarks" in text
    assert "commit → LLM" in text
    assert "LLM → audio" in text
    assert "run1" in text
