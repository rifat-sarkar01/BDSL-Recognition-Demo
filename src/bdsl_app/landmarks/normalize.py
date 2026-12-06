"""144-d frame normalization — verbatim from F:\\BDSL\\scripts\\03_extract_landmarks.py.

Plan §7.1 / decision D6: the app must reproduce the original extraction logic
exactly (NaN interpolation per column over the clip, then shoulder-midpoint /
shoulder-width normalisation).  Do not "improve" these functions; parity is the
gate (eval/parity_landmarks.py).

Layout of one frame row (144 = 21*3 + 21*3 + 6*3):
    [0:63]    left hand  21 landmarks x 3 (x, y, z)
    [63:126]  right hand 21 landmarks x 3
    [126:144] pose indices 11..16 (shoulders, elbows, wrists) x 3
"""

from __future__ import annotations

import numpy as np

NUM_HAND_LMKS = 21
NUM_POSE_LMKS = 6
NUM_TOTAL = (NUM_HAND_LMKS * 2 + NUM_POSE_LMKS) * 3  # 144
POSE_INDICES = [11, 12, 13, 14, 15, 16]
POSE_OFFSET = NUM_HAND_LMKS * 2 * 3  # 126


def interpolate_nans(arr: np.ndarray) -> np.ndarray:
    """Per-column linear interpolation over time; all-NaN column -> 0.0.

    Mutates and returns ``arr`` (same as the original script).
    """
    n_frames = arr.shape[0]
    for col in range(arr.shape[1]):
        vals = arr[:, col]
        valid = ~np.isnan(vals)
        if valid.sum() == 0:
            arr[:, col] = 0.0
            continue
        if valid.all():
            continue
        indices = np.arange(n_frames)
        arr[:, col] = np.interp(indices, indices[valid], vals[valid])
    return arr


def normalize_by_shoulders(arr: np.ndarray) -> np.ndarray:
    """Subtract the shoulder midpoint and divide by shoulder width.

    Width < 1e-6 falls back to a divisor of 1.0 (original behaviour).
    """
    ls = arr[:, POSE_OFFSET : POSE_OFFSET + 3]
    rs = arr[:, POSE_OFFSET + 3 : POSE_OFFSET + 6]
    mid = (ls + rs) / 2.0
    width = np.linalg.norm(rs - ls, axis=1, keepdims=True)
    width = np.where(width < 1e-6, 1.0, width)
    n_triplets = arr.shape[1] // 3
    mid_tiled = np.tile(mid, (1, n_triplets))
    width_tiled = np.tile(np.tile(width, (1, 3)), (1, n_triplets))
    return (arr - mid_tiled) / width_tiled


def normalize_frame(row: np.ndarray) -> np.ndarray:
    """Shoulder normalisation of a single (144,) frame (same math, one row)."""
    out = normalize_by_shoulders(np.asarray(row, dtype=np.float32)[None, :])
    return out[0]


def pose_present(row: np.ndarray) -> bool:
    """True when the 6 pose triplets (shoulders..wrists) contain real values."""
    return bool(not np.isnan(row[POSE_OFFSET : POSE_OFFSET + 6]).all())
