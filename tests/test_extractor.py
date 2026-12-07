"""Unit tests for landmarks/extractor.py (row layout, FrameLM building, stamps).

No MediaPipe inference here except the optional landmarker construction test;
detection results are stubbed with SimpleNamespace objects that carry the same
attribute names as ``mp.tasks.vision.DetectionResult``.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bdsl_app.landmarks.extractor import (
    DEFAULT_MODEL_PATH,
    extract_frame_landmarks,
    frame_lm_from_raw,
)
from bdsl_app.landmarks.normalize import NUM_TOTAL


def _lm(x: float, y: float, z: float) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=z)


def _hand(n: int = 21) -> list[SimpleNamespace]:
    return [_lm(float(i), float(i) + 0.5, 0.25) for i in range(n)]


def _pose(n: int = 17) -> list[SimpleNamespace]:
    return [_lm(float(i), float(i) * 2.0, -0.5) for i in range(n)]


def _result(left=True, right=False, pose=True) -> SimpleNamespace:
    return SimpleNamespace(
        left_hand_landmarks=_hand() if left else None,
        right_hand_landmarks=_hand() if right else None,
        pose_landmarks=_pose() if pose else None,
    )


def test_extract_row_layout_left_hand_only() -> None:
    row = extract_frame_landmarks(_result(left=True, right=False, pose=True))
    assert row.shape == (NUM_TOTAL,)
    # left hand occupies [0:63], 21 triplets (x, y, z)
    assert np.allclose(row[0:3], (0.0, 0.5, 0.25))
    assert np.allclose(row[60:63], (20.0, 20.5, 0.25))
    # right hand block stays NaN
    assert np.isnan(row[63:126]).all()
    # pose block holds indices 11..16 in order
    assert np.allclose(row[126:129], (11.0, 22.0, -0.5))
    assert np.allclose(row[141:144], (16.0, 32.0, -0.5))


def test_extract_row_no_pose_leaves_pose_nan() -> None:
    row = extract_frame_landmarks(_result(pose=False))
    assert np.isnan(row[126:144]).all()
    assert np.isfinite(row[0:63]).all()


def test_extract_row_short_pose_skips_missing_indices() -> None:
    # pose list of length 15 -> indices 15,16 absent (03 guards `idx < len`)
    row = extract_frame_landmarks(
        SimpleNamespace(left_hand_landmarks=None, right_hand_landmarks=None,
                        pose_landmarks=_pose(15)))
    assert np.isfinite(row[126:138]).all()   # indices 11, 12, 13, 14
    assert np.isnan(row[138:144]).all()      # indices 15, 16 missing


def test_frame_lm_normalizes_valid_frame() -> None:
    raw = np.zeros(NUM_TOTAL, dtype=float)
    raw[0:63] = np.linspace(0, 1, 63)
    raw[126:132] = (0.1, 0.2, 0.0, 0.3, 0.2, 0.0)
    flm = frame_lm_from_raw(raw, hands=(True, False), t=1.5)
    assert flm.t == 1.5
    assert flm.hands == (True, False)
    assert flm.vec is not None and flm.vec.shape == (NUM_TOTAL,)
    assert flm.vec.dtype == np.float32
    assert np.isfinite(flm.vec).all()
    mid = (flm.vec[126:129] + flm.vec[129:132]) / 2.0
    assert np.allclose(mid, 0.0, atol=1e-6)   # shoulder midpoint is the origin


def test_frame_lm_none_when_pose_unusable() -> None:
    raw = np.zeros(NUM_TOTAL, dtype=float)
    raw[0:63] = 1.0
    raw[126:144] = np.nan
    flm = frame_lm_from_raw(raw, hands=(True, True), t=0.0)
    assert flm.vec is None


def test_frame_lm_zeros_missing_hand() -> None:
    # Left hand absent this frame: raw 0 fill, exactly like interpolate_nans'
    # all-NaN column -> 0.0, so the normalised value is (0 - mid) / width.
    raw = np.zeros(NUM_TOTAL, dtype=float)
    raw[0:63] = np.nan
    raw[63:126] = np.linspace(0, 1, 63)
    raw[126:132] = (0.1, 0.2, 0.0, 0.3, 0.2, 0.0)
    flm = frame_lm_from_raw(raw, hands=(False, True), t=0.0)
    assert flm.vec is not None
    assert np.isfinite(flm.vec).all()
    # (0 - mid) / width with mid=(0.2,0.2,0), width=0.2 -> (-1,-1,0) per triplet
    assert np.allclose(flm.vec[0:63], np.tile((-1.0, -1.0, 0.0), 21))
    assert np.any(flm.vec[63:126] != 0.0)


def test_frame_lm_zeros_missing_pose_joint() -> None:
    raw = np.zeros(NUM_TOTAL, dtype=float)
    raw[126:132] = (0.1, 0.2, 0.0, 0.3, 0.2, 0.0)
    raw[132:144] = np.nan  # elbows/wrists missing, shoulders fine
    flm = frame_lm_from_raw(raw, hands=(False, False), t=0.0)
    assert flm.vec is not None
    assert np.isfinite(flm.vec).all()
    assert np.allclose(flm.vec[132:144], np.tile((-1.0, -1.0, 0.0), 4))


def test_detect_raw_timestamps_strictly_increase() -> None:
    """Tasks VIDEO mode needs increasing stamps; equal/going-back t is bumped."""
    mediapipe = pytest.importorskip("mediapipe")
    from bdsl_app.landmarks.extractor import HolisticExtractor

    seen: list[int] = []

    class _StubLandmarker:
        def detect_for_video(self, image, ts_ms: int):
            seen.append(ts_ms)
            return _result()

        def close(self) -> None:  # pragma: no cover - never called here
            pass

    ext = HolisticExtractor.__new__(HolisticExtractor)
    ext._landmarker = _StubLandmarker()
    ext._last_ts_ms = -1
    ext._in_size = None
    frame = np.zeros((16, 16, 3), np.uint8)
    ext.detect_raw(frame, 0.0)      # -> 0
    ext.detect_raw(frame, 0.0)      # equal stamp -> bumped to 1
    ext.detect_raw(frame, 0.0005)   # 0.5 ms -> 0, already used -> 2
    assert seen == [0, 1, 2]
    assert mediapipe is not None


def test_detect_raw_locks_frame_size_for_mixed_resolutions() -> None:
    """MediaPipe RET_CHECKs equal frame sizes on every detect call.

    Measured (M5 multi-clip soak): cycling 1280x720 and 1920x1080 clips
    into one landmarker crashes with ``current_mat->rows ==
    previous_mat->rows (1080 vs 720)``.  ``detect_raw`` must feed the
    graph the first frame's size for every later frame (landmarks are
    normalised, so the resize is geometry-neutral).
    """
    pytest.importorskip("mediapipe")
    from bdsl_app.landmarks.extractor import HolisticExtractor

    shapes: list[tuple[int, ...]] = []

    class _StubLandmarker:
        def detect_for_video(self, image, ts_ms: int):
            shapes.append(image.numpy_view().shape)
            return _result()

        def close(self) -> None:  # pragma: no cover - never called here
            pass

    ext = HolisticExtractor.__new__(HolisticExtractor)
    ext._landmarker = _StubLandmarker()
    ext._last_ts_ms = -1
    ext._in_size = None
    ext.detect_raw(np.zeros((720, 1280, 3), np.uint8), 0.0)
    ext.detect_raw(np.zeros((1080, 1920, 3), np.uint8), 0.033)   # other res
    ext.detect_raw(np.zeros((720, 1280, 3), np.uint8), 0.066)
    assert shapes[0] == (720, 1280, 3)
    assert shapes[1] == shapes[0]          # 1080p frame resized down
    assert shapes[2] == shapes[0]          # native frame untouched


def test_create_landmarker_uses_stored_model() -> None:
    pytest.importorskip("mediapipe")
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip(f"landmarker model missing: {DEFAULT_MODEL_PATH}")
    from bdsl_app.landmarks.extractor import create_landmarker

    lm = create_landmarker()
    try:
        assert lm is not None
    finally:
        lm.close()
        assert Path(DEFAULT_MODEL_PATH).exists()
