"""Unit tests for eval/parity_landmarks.py (sampling, diffing, gate math).

No MediaPipe inference: ``extract_fn`` is injected into ``evaluate_clip``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bdsl_app.eval.parity_landmarks import (
    GATE_MIN_CLIPS,
    allocate,
    best_offset_mad,
    compare,
    evaluate_clip,
    summarize,
)


def _arr(t: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(t, 144)).astype(np.float32)


# --------------------------------------------------------------- sampling ---

def test_allocate_largest_remainder() -> None:
    assert allocate({"a": 700, "b": 200, "c": 100}, 10) == {"a": 7, "b": 2, "c": 1}


def test_allocate_exact_tie_goes_to_first_key() -> None:
    assert allocate({"a": 50, "b": 50}, 3) == {"a": 2, "b": 1}


def test_allocate_keeps_total() -> None:
    out = allocate({"a": 1, "b": 1, "c": 1}, 7)
    assert sum(out.values()) == 7


# --------------------------------------------------------------- comparison ---

def test_compare_identical_passes() -> None:
    ref = _arr(12)
    res = compare(ref, ref.copy(), 1e-3)
    assert res["status"] == "aligned"
    assert res["mad"] == 0.0
    assert res["passed"] is True


def test_compare_tiny_noise_passes() -> None:
    ref = _arr(12)
    got = ref + np.float32(1e-4)
    res = compare(ref, got, 1e-3)
    assert res["mad"] == pytest.approx(1e-4, abs=1e-6)
    assert res["passed"] is True


def test_compare_large_noise_fails() -> None:
    ref = _arr(12)
    got = ref + np.float32(1e-2)
    res = compare(ref, got, 1e-3)
    assert res["passed"] is False


def test_compare_best_offset_alignment() -> None:
    ref = _arr(20, seed=1)
    got = ref[5:15].copy()          # stored array is 5 frames longer at the front
    res = compare(ref, got, 1e-3)
    assert res["status"] == "aligned_offset"
    assert res["mad"] == 0.0
    assert res["offset"] == 5
    assert res["slid"] == "ref"
    assert res["passed"] is True


def test_compare_got_longer_slides_got() -> None:
    ref = _arr(8, seed=2)
    got = np.concatenate([_arr(3, seed=3), ref, _arr(2, seed=4)]).astype(np.float32)
    res = compare(ref, got, 1e-3)
    assert res["slid"] == "got"
    assert res["offset"] == 3
    assert res["passed"] is True


def test_compare_bad_width_fails() -> None:
    res = compare(_arr(5), np.zeros((5, 143), np.float32), 1e-3)
    assert res["status"] == "bad_shape"
    assert res["passed"] is False


def test_compare_non_finite_fails() -> None:
    got = _arr(5)
    got[2, 7] = np.nan
    res = compare(_arr(5), got, 1e-3)
    assert res["status"] == "non_finite"
    assert res["passed"] is False


def test_best_offset_mad_zero_for_exact_overlap() -> None:
    ref = _arr(10, seed=5)
    mad, off, which = best_offset_mad(ref, ref[2:7])
    assert mad == 0.0
    assert off == 2
    assert which == "ref"


# ----------------------------------------------------------- evaluate_clip ---

def _row(tmp_path: Path, ref: np.ndarray) -> dict[str, str]:
    npy = tmp_path / "clip.npy"
    np.save(npy, ref)
    return {"uid": "u1", "dataset": "BdSLW60",
            "video_path": str(tmp_path / "clip.mp4"), "npy_path": str(npy)}


def test_evaluate_clip_ok(tmp_path: Path) -> None:
    ref = _arr(6)
    row = _row(tmp_path, ref)
    rec = evaluate_clip(row, 1e-3, lambda p: ref.copy())
    assert rec["passed"] is True
    assert rec["mad"] == 0.0
    assert rec["n_frames_ref"] == rec["n_frames_got"] == 6
    assert rec["extract_fps"] > 0


def test_evaluate_clip_extract_error_is_fail_not_crash(tmp_path: Path) -> None:
    row = _row(tmp_path, _arr(6))

    def boom(_path: str) -> np.ndarray:
        raise ValueError("zero frames")

    rec = evaluate_clip(row, 1e-3, boom)
    assert rec["status"] == "error"
    assert rec["passed"] is False
    assert "zero frames" in rec["error"]


def test_evaluate_clip_missing_npy_is_fail(tmp_path: Path) -> None:
    row = {"uid": "u2", "dataset": "BDSLW200",
           "video_path": str(tmp_path / "clip.mp4"),
           "npy_path": str(tmp_path / "missing.npy")}
    rec = evaluate_clip(row, 1e-3, lambda p: _arr(4))
    assert rec["status"] == "error"
    assert rec["passed"] is False


# ------------------------------------------------------------------- gate ---

def _records(passed: list[bool], n: int | None = None) -> list[dict]:
    n = len(passed) if n is None else n
    return [{"dataset": "BdSLW60", "status": "aligned" if p else "aligned",
             "mad": 0.0 if p else 1.0, "passed": p} for p in passed] + [
        {"dataset": "BDSLW200", "status": "error", "mad": None, "passed": False}
        for _ in range(n - len(passed))
    ]


def test_summarize_gate_pass() -> None:
    recs = _records([True] * 48 + [False] * 2)   # 48/50 = 96%
    s = summarize(recs, 1e-3, 0.95, GATE_MIN_CLIPS)
    assert s["n_clips"] == 50
    assert s["pass_rate"] == 0.96
    assert s["gate_pass"] is True


def test_summarize_gate_fail_below_pass_rate() -> None:
    recs = _records([True] * 47 + [False] * 3)   # 47/50 = 94%
    s = summarize(recs, 1e-3, 0.95, GATE_MIN_CLIPS)
    assert s["pass_rate"] == 0.94
    assert s["gate_pass"] is False


def test_summarize_gate_fail_below_min_clips() -> None:
    recs = _records([True] * 40, n=40)           # perfect but only 40 clips
    s = summarize(recs, 1e-3, 0.95, GATE_MIN_CLIPS)
    assert s["gate_pass"] is False


def test_summarize_counts_errors_in_denominator() -> None:
    recs = _records([True] * 48, n=50)           # 2 errors -> 48/50
    s = summarize(recs, 1e-3, 0.95, GATE_MIN_CLIPS)
    assert s["statuses"] == {"aligned": 48, "error": 2}
    assert s["n_pass"] == 48
    assert s["gate_pass"] is True


def test_summarize_excludes_legacy_datasets_from_gate() -> None:
    # 50 gate clips all passing + 10 failing legacy clips: gate still passes,
    # legacy is reported per dataset but never counted in or against the gate.
    recs = ([{"dataset": "BdSLW60", "status": "aligned", "mad": 0.0, "passed": True}]
            * 50
            + [{"dataset": "BDSLW401", "status": "aligned", "mad": 1.0, "passed": False}]
            * 10)
    s = summarize(recs, 1e-3, 0.95, GATE_MIN_CLIPS)
    assert s["n_clips"] == 50
    assert s["pass_rate"] == 1.0
    assert s["n_clips_all"] == 60
    assert s["pass_rate_all"] == pytest.approx(50 / 60, abs=1e-4)
    assert s["by_dataset"]["BDSLW401"]["in_gate"] is False
    assert s["by_dataset"]["BdSLW60"]["in_gate"] is True
    assert s["gate_pass"] is True


def test_summarize_legacy_only_never_passes_gate() -> None:
    recs = [{"dataset": "BDSLW401", "status": "aligned", "mad": 0.0, "passed": True}] * 60
    s = summarize(recs, 1e-3, 0.95, GATE_MIN_CLIPS)
    assert s["n_clips"] == 0
    assert s["gate_pass"] is False
