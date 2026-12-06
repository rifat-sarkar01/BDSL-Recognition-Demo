"""Unit tests for landmarks/normalize.py (verbatim original logic)."""

from __future__ import annotations

import numpy as np

from bdsl_app.landmarks.normalize import (
    NUM_TOTAL,
    POSE_OFFSET,
    interpolate_nans,
    normalize_by_shoulders,
    normalize_frame,
    pose_present,
)


def test_layout_constants() -> None:
    assert NUM_TOTAL == 144
    assert POSE_OFFSET == 126


def test_interpolate_partial_column() -> None:
    arr = np.array([[0.0, 5.0], [np.nan, 5.0], [np.nan, 5.0], [3.0, 5.0], [4.0, 5.0]])
    out = interpolate_nans(arr)
    assert np.allclose(out[:, 0], [0.0, 1.0, 2.0, 3.0, 4.0])
    assert np.all(out[:, 1] == 5.0)


def test_interpolate_all_nan_column_becomes_zero() -> None:
    arr = np.full((4, 2), np.nan)
    out = interpolate_nans(arr)
    assert np.all(out == 0.0)


def test_interpolate_leaves_finite_column_untouched() -> None:
    arr = np.arange(12, dtype=float).reshape(4, 3)
    original = arr.copy()
    out = interpolate_nans(arr)
    assert np.array_equal(out, original)


def _pose_arr(t: int = 3) -> np.ndarray:
    """(t,144) with valid shoulders/elbows/wrists and a simple hand."""
    arr = np.zeros((t, 144), dtype=float)
    for i in range(t):
        arr[i, 0:63] = np.linspace(0, 1, 63) + i * 0.01
        arr[i, 126:129] = (0.1, 0.2, 0.0)   # L shoulder
        arr[i, 129:132] = (0.3, 0.2, 0.0)   # R shoulder
        arr[i, 132:144] = 0.4
    return arr


def test_normalize_is_translation_invariant() -> None:
    arr = _pose_arr()
    shifted = arr + 7.5
    assert np.allclose(normalize_by_shoulders(arr), normalize_by_shoulders(shifted))


def test_normalize_is_scale_invariant() -> None:
    arr = _pose_arr()
    scaled = arr * 3.0
    assert np.allclose(normalize_by_shoulders(arr), normalize_by_shoulders(scaled))


def test_normalize_zero_width_falls_back_to_divisor_one() -> None:
    arr = _pose_arr(t=1)
    arr[0, 126:132] = (0.2, 0.2, 0.0, 0.2, 0.2, 0.0)  # shoulders coincide
    out = normalize_by_shoulders(arr)
    # divisor 1.0 -> result is (arr - mid); shoulders map to exactly 0
    mid = np.tile((0.2, 0.2, 0.0), 48)
    assert np.allclose(out, arr - mid)


def test_normalize_shoulders_map_to_zero() -> None:
    out = normalize_by_shoulders(_pose_arr(t=1))
    # the midpoint between the two normalised shoulders is the origin
    mid = (out[0, 126:129] + out[0, 129:132]) / 2.0
    assert np.allclose(mid, 0.0, atol=1e-6)


def test_normalize_frame_matches_single_row_of_clip_path() -> None:
    arr = _pose_arr()
    clip = normalize_by_shoulders(arr.copy())
    for i in range(arr.shape[0]):
        assert np.allclose(normalize_frame(arr[i]), clip[i])


def test_pose_present() -> None:
    arr = _pose_arr(t=1)
    assert pose_present(arr[0])
    bad = arr[0].copy()
    bad[126:132] = np.nan
    assert not pose_present(bad)
