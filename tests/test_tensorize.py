"""M2 tests: segment/tensorize.py against the real scripts/08_harmonize.py.

The point of tensorize is that it *is* the training preprocessing, so the
strongest test is equivalence with the original file: the same trim, the same
resample, the same fit, then the training-time front alignment
(``sample_eval.realign`` / ``clamp_len``).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from bdsl_app.eval.sample_eval import clamp_len, realign
from bdsl_app.segment.tensorize import (
    DEFAULT_LENGTH,
    WINSOR_ABS,
    fit_length_front,
    frames_to_array,
    resample_fps,
    tensorize,
    trim_bounds,
)
from bdsl_app.types import FrameLM

SCRIPT_08 = Path(r"F:\BDSL\scripts\08_harmonize.py")

pytestmark = pytest.mark.skipif(
    not SCRIPT_08.exists(), reason="scripts/08_harmonize.py not on this machine")


def _h08():
    """Import the original harmonisation script (constants + signal chain)."""
    spec = importlib.util.spec_from_file_location("_h08", SCRIPT_08)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _clip(t: int, seed: int, fps_like: bool = False) -> np.ndarray:
    """(t,144) array with idle lead-in, a motion burst and an idle tail."""
    rng = np.random.default_rng(seed)
    arr = rng.normal(scale=0.01, size=(t, 144)).astype(np.float32)
    burst = slice(t // 4, t // 2)
    arr[burst] += rng.normal(scale=0.6, size=(t // 2 - t // 4, 144)).astype(np.float32)
    if fps_like:  # make the motion frame-to-frame like a real signer
        arr[burst] = np.cumsum(arr[burst], axis=0) * 0.2
    return arr


# ------------------------------------------------------------ vs 08_harmonize ---

@pytest.mark.parametrize("seed", range(6))
def test_trim_bounds_matches_08(seed: int) -> None:
    h08 = _h08()
    for t in (3, 10, 47, 128, 300):
        arr = _clip(t, seed, fps_like=True)
        assert trim_bounds(arr) == h08.trim_bounds(arr), f"t={t} seed={seed}"


def test_trim_bounds_short_and_inactive_clip_keeps_everything() -> None:
    h08 = _h08()
    short = np.zeros((2, 144), dtype=np.float32)
    assert trim_bounds(short) == (0, 2) == h08.trim_bounds(short)
    flat = np.full((40, 144), 0.5, dtype=np.float32)   # no motion at all
    assert trim_bounds(flat) == (0, 40) == h08.trim_bounds(flat)


@pytest.mark.parametrize("fps", [12.5, 25.0, 30.0, 59.94])
def test_resample_matches_08(fps: float) -> None:
    h08 = _h08()
    seg = _clip(73, seed=3, fps_like=True)
    got = resample_fps(seg, fps, 30.0)
    want = h08.resample_30fps(seg, fps)
    assert got.dtype == np.float32
    assert np.array_equal(got, want)


def test_resample_single_frame_and_bad_fps() -> None:
    seg = _clip(1, seed=0)
    assert np.array_equal(resample_fps(seg, 30.0), seg)
    with pytest.raises(ValueError):
        resample_fps(_clip(10, seed=0), 0.0)


@pytest.mark.parametrize("n", [7, 100, 128, 129, 400])
def test_fit_front_equals_08_then_realign(n: int) -> None:
    h08 = _h08()
    seg = _clip(n, seed=5, fps_like=True)
    x, n_valid = fit_length_front(seg, DEFAULT_LENGTH)
    stored = h08.fit_length(seg, DEFAULT_LENGTH)          # centre pad / crop
    assert np.array_equal(x, realign(stored, n))           # training-time front align
    assert n_valid == clamp_len(n, DEFAULT_LENGTH)
    assert x.shape == (DEFAULT_LENGTH, 144) and x.dtype == np.float32


def test_tensorize_full_pipeline_matches_08() -> None:
    """trim → resample → fit → ±6 clamp, then realign: app == training."""
    h08 = _h08()
    arr = _clip(260, seed=7, fps_like=True)
    arr[200, 5] = 500.0                                  # winsor candidate
    fps = 25.0

    x, n_valid = tensorize(arr, fps, DEFAULT_LENGTH, resample_to_fps=30.0)

    start, end = h08.trim_bounds(arr)
    out = h08.fit_length(h08.resample_30fps(arr[start:end], fps), DEFAULT_LENGTH)
    out = np.clip(out, -h08.WINSOR_ABS, h08.WINSOR_ABS)
    want = realign(out, out.shape[0])
    assert np.array_equal(x, want)
    assert n_valid == clamp_len(out.shape[0], DEFAULT_LENGTH)
    assert float(np.abs(x).max()) <= WINSOR_ABS

    # The only difference from the stored file is 08's float16 save.
    stored16 = want.astype(np.float16).astype(np.float32)
    assert np.allclose(x, stored16, atol=0.01)


def test_tensorize_native_mode_skips_resample() -> None:
    arr = _clip(90, seed=9, fps_like=True)
    x, n_valid = tensorize(arr, 60.0, DEFAULT_LENGTH, resample_to_fps=None)
    start, end = trim_bounds(arr)
    want, want_n = fit_length_front(arr[start:end], DEFAULT_LENGTH)
    assert np.array_equal(x, want) and n_valid == want_n
    # at 60 fps native keeps ~2x the frames of the 30 fps basis
    _, n30 = tensorize(arr, 60.0, DEFAULT_LENGTH, resample_to_fps=30.0)
    assert n30 <= n_valid


def test_tensorize_rejects_nan_and_bad_shape() -> None:
    bad = _clip(10, seed=1)
    bad[3, 4] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        tensorize(bad, 30.0)
    with pytest.raises(ValueError, match="expected"):
        tensorize(np.zeros((10, 143), np.float32), 30.0)
    with pytest.raises(ValueError, match="expected"):
        tensorize(np.zeros((0, 144), np.float32), 30.0)


# --------------------------------------------------------------- live helper ---

def test_frames_to_array_fills_none_with_zeros() -> None:
    vec = np.arange(144, dtype=np.float32)
    frames = [FrameLM(t=0.0, vec=vec, hands=(True, False)),
              FrameLM(t=0.1, vec=None, hands=(False, False))]
    x = frames_to_array(frames)
    assert x.shape == (2, 144) and x.dtype == np.float32
    assert np.array_equal(x[0], vec)
    assert not x[1].any()
    with pytest.raises(ValueError, match="empty"):
        frames_to_array([])
