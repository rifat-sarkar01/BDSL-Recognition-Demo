"""flip_144 — copied VERBATIM from F:\\BDSL\\scripts\\07_quality_checks.py (L75-85).

Horizontal mirror used by training-time augmentation and by flip-TTA:
negate all x, swap hand blocks, swap pose L/R pairs.  Applied per clip.
"""

from __future__ import annotations

import numpy as np


def flip_144(a: np.ndarray) -> np.ndarray:
    """Horizontal mirror: negate all x, swap hands, swap pose L/R pairs."""
    out = a.copy()
    out[:, 0::3] *= -1.0
    lh = out[:, 0:63].copy()
    out[:, 0:63] = out[:, 63:126]
    out[:, 63:126] = lh
    pose = out[:, 126:144].reshape(-1, 6, 3).copy()
    pose = pose[:, [1, 0, 3, 2, 5, 4], :]
    out[:, 126:144] = pose.reshape(-1, 18)
    return out
