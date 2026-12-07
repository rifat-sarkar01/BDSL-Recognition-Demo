"""Segment frames → training tensor (plan §7.2, milestone M2).

Replicates the Phase-4 harmonisation of ``F:\\BDSL\\scripts\\08_harmonize.py``
(idle-trim → optional 30 fps timestamp resample → fit to T → clamp ±6) followed
by the training-time front alignment (``realign_corpus`` of the Optuna notebook,
decision DEMO-005): valid frames move to the front, the tail is zero padding
(``n_valid = min(trimmed_len, T)``, everything after it masked by ``lengths``).

The constants and the trim/resample/fit functions are copied from
``08_harmonize.py`` (L58–67, L73–116); only the target fps became an argument
so ``configs/app.yaml`` ``tensor.resample_to_fps`` (``null`` = native vs ``30``)
can be compared by ``eval/parity_recognition.py``.  Do not tune them: the stored
``phase4/tensors`` were built with exactly these values.

Input contract: a **finite** ``(T, 144)`` landmark array — the clip path
(``landmarks.extractor.extract_clip``) interpolates NaNs first, the live path
fills them (DEMO-008), so a NaN reaching here is a bug, not missing data.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..landmarks.normalize import NUM_TOTAL
from ..types import FrameLM

# Verbatim from scripts/08_harmonize.py L58-67.
TARGET_FPS = 30.0
REL_THR = 0.15
FLOOR = 1e-4
MARGIN = 2
MIN_ACTIVE = 5
WINSOR_ABS = 6.0
DEFAULT_LENGTH = 128


def trim_bounds(arr: np.ndarray) -> tuple[int, int]:
    """Idle-trim window ``[start, end)`` — 08_harmonize.py ``trim_bounds`` verbatim.

    ``motion_t = mean|Δhand cols 0:126|`` (first value prepended),
    ``thr = max(1e-4, 0.15 * p90(motion))``, keep
    ``[first_active - 2, last_active + 1 + 2)``; fewer than ``MIN_ACTIVE``
    active frames → keep the whole clip.  With ``MIN_ACTIVE`` active frames the
    window is never empty (``end >= start + 7``).
    """
    t = arr.shape[0]
    if t < 3:
        return 0, t
    hands = arr[:, :126].astype(np.float64)
    motion = np.mean(np.abs(np.diff(hands, axis=0)), axis=1)
    motion = np.concatenate([[motion[0]], motion])
    p90 = float(np.percentile(motion, 90))
    thr = max(FLOOR, REL_THR * p90)
    active = np.where(motion >= thr)[0]
    if len(active) < MIN_ACTIVE:
        return 0, t
    return max(0, int(active[0]) - MARGIN), min(t, int(active[-1]) + 1 + MARGIN)


def resample_fps(seg: np.ndarray, fps: float, target_fps: float = TARGET_FPS) -> np.ndarray:
    """Linear resample of a trimmed segment to ``target_fps`` by timestamp.

    08_harmonize.py ``resample_30fps`` verbatim, with ``TARGET_FPS`` replaced by
    the argument.  ``fps`` is the source clip's native frame rate (03 uses
    ``cap.get(CAP_PROP_FPS) or 30.0``).
    """
    m = seg.shape[0]
    if m <= 1:
        return seg.copy()
    if not fps or fps <= 0:
        raise ValueError(f"invalid source fps: {fps!r}")
    duration = (m - 1) / fps
    n30 = int(np.floor(duration * target_fps + 1e-9)) + 1
    src_t = np.arange(m, dtype=np.float64) / fps
    dst_t = np.arange(n30, dtype=np.float64) / target_fps
    out = np.empty((n30, seg.shape[1]), dtype=np.float32)
    for d in range(seg.shape[1]):
        out[:, d] = np.interp(dst_t, src_t, seg[:, d])
    return out


def fit_length_front(seg: np.ndarray, length: int) -> tuple[np.ndarray, int]:
    """Fit to ``length`` frames **front-aligned** — 08 ``fit_length`` + ``realign``.

    Equivalent to the training path by construction (both branches checked in
    ``tests/test_tensorize.py`` against the real functions):

    * ``n > length`` → 08's centre crop ``(n - length) // 2``; the notebook's
      ``realign`` then leaves such a clip untouched (``trimmed_len >= T``).
    * ``n <= length`` → valid frames at the front, **zero** pad in the tail
      (``realign`` zeroes what it does not fill; pad value 0.0, INPUTS §6).

    Returns ``(x, n_valid)`` with ``n_valid = min(n, length)``.
    """
    n = seg.shape[0]
    if n > length:
        start = (n - length) // 2
        out = np.asarray(seg[start:start + length], dtype=np.float32)
        return out, length
    out = np.zeros((length, seg.shape[1]), dtype=np.float32)
    out[:n] = seg
    return out, n


def tensorize(arr: np.ndarray, fps: float, length: int = DEFAULT_LENGTH,
              resample_to_fps: float | None = None,
              winsor_abs: float | None = WINSOR_ABS) -> tuple[np.ndarray, int]:
    """Turn one clip/segment's ``(T, 144)`` landmarks into the model tensor.

    ``resample_to_fps=None`` keeps the native frame rate (config
    ``tensor.resample_to_fps: null``); ``30`` reproduces the training basis.
    ``winsor_abs`` clamps to ±6.0 *after* fitting, exactly as 08 does (every
    padded/trimmed value is finite here, so the clip only affects real values).

    Returns ``(x, n_valid)``: ``x`` is ``(length, 144)`` float32 front-aligned,
    ``n_valid`` the number of real frames before the zero pad.
    """
    arr = np.asarray(arr)
    if arr.ndim != 2 or arr.shape[1] != NUM_TOTAL or arr.shape[0] == 0:
        raise ValueError(f"expected (T, {NUM_TOTAL}) with T > 0, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("non-finite landmark array (NaN/inf must be resolved "
                         "before tensorize: extract_clip interpolates, "
                         "frame_lm_from_raw fills)")
    start, end = trim_bounds(arr)
    seg = arr[start:end]
    if resample_to_fps:
        seg = resample_fps(seg, fps, float(resample_to_fps))
    x, n_valid = fit_length_front(seg, length)
    if winsor_abs is not None:
        x = np.clip(x, -winsor_abs, winsor_abs)   # 08_harmonize.py L196-197
    return x, int(n_valid)


def frames_to_array(frames: Sequence[FrameLM]) -> np.ndarray:
    """Stack a segment's ``FrameLM`` rows into one ``(T, 144)`` float32 array.

    ``vec is None`` (pose unusable that frame, plan §5 / DEMO-008) becomes an
    all-zero row — the live missing-value convention.  fps for a resample comes
    from the source, not from these timestamps.
    """
    if not frames:
        raise ValueError("empty segment")
    rows = [np.zeros(NUM_TOTAL, dtype=np.float32) if f.vec is None
            else np.asarray(f.vec, dtype=np.float32) for f in frames]
    return np.stack(rows, axis=0)


def effective_fps(frames: Sequence[FrameLM]) -> float:
    """Average frame rate of a segment from its timestamps (30.0 if degenerate)."""
    if len(frames) < 2:
        return 30.0
    span = frames[-1].t - frames[0].t
    if span <= 0:
        return 30.0
    return (len(frames) - 1) / span


def tensorize_frames(frames: Sequence[FrameLM], length: int = DEFAULT_LENGTH,
                     resample_to_fps: float | None = None) -> tuple[np.ndarray, int, float]:
    """One segment's frames -> ``(x, n_valid, fps)`` (used by both segmenters).

    ``fps`` is measured from the frame timestamps (webcam timestamps are
    wall-clock, not a fixed rate) and only matters when ``resample_to_fps`` is
    set.
    """
    arr = frames_to_array(frames)
    fps = effective_fps(frames)
    x, n_valid = tensorize(arr, fps, length=length, resample_to_fps=resample_to_fps)
    return x, n_valid, fps
