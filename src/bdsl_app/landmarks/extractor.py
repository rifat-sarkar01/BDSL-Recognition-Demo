"""MediaPipe Holistic landmark extraction — wraps scripts/03_extract_landmarks.py.

Plan §7.1, decision D6: identical model file, options, timestamps and frame
order as the original extraction script; only the packaging differs (a class
the pipeline can hold, plus a clip-level helper used for parity).

Two entry points:
  * ``HolisticExtractor.process(frame_bgr, t)`` — plan §5 ``Extractor`` for the
    live loop.  Normalises the single frame with this frame's shoulders (no
    cross-frame interpolation is possible online; the parity path below is the
    bit-exact one).
  * ``extract_clip(video_path)`` — reproduces ``process_clip`` of
    scripts/03_extract_landmarks.py line for line (detect with
    ``int(frame_idx*1000/fps)``, stack, ``interpolate_nans``,
    ``normalize_by_shoulders``).  Used by eval/parity_landmarks.py.
"""

from __future__ import annotations

import os

# Quiet MediaPipe/TFLite C++ logging before it is imported (same as the original).
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from pathlib import Path

import numpy as np

from ..types import FrameLM
from .normalize import (
    NUM_HAND_LMKS,
    NUM_TOTAL,
    POSE_INDICES,
    interpolate_nans,
    normalize_by_shoulders,
    normalize_frame,
    pose_present,
)

# Private corpus root (same convention as eval/sample_eval.py).
BDSL_ROOT = Path(r"F:\BDSL")
DEFAULT_MODEL_PATH = BDSL_ROOT / "raw" / "BdSLW60" / "holistic_landmarker.task"


def create_landmarker(model_path: str | Path | None = None):
    """Create the Tasks HolisticLandmarker with the original options (03, verbatim)."""
    import mediapipe as mp

    path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    return mp.tasks.vision.HolisticLandmarker.create_from_options(
        mp.tasks.vision.HolisticLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            min_face_detection_confidence=0.5,
            min_pose_detection_confidence=0.5,
            min_hand_landmarks_confidence=0.5,
            min_pose_landmarks_confidence=0.5,
        )
    )


def extract_frame_landmarks(result) -> np.ndarray:
    """One NaN-filled (144,) row from a detection result (03, verbatim)."""
    row = np.full(NUM_TOTAL, np.nan)
    offset = 0
    if result.left_hand_landmarks:
        for i, lm in enumerate(result.left_hand_landmarks[:NUM_HAND_LMKS]):
            row[offset + i * 3 : offset + i * 3 + 3] = (lm.x, lm.y, lm.z)
    offset += NUM_HAND_LMKS * 3
    if result.right_hand_landmarks:
        for i, lm in enumerate(result.right_hand_landmarks[:NUM_HAND_LMKS]):
            row[offset + i * 3 : offset + i * 3 + 3] = (lm.x, lm.y, lm.z)
    offset += NUM_HAND_LMKS * 3
    if result.pose_landmarks:
        for i, idx in enumerate(POSE_INDICES):
            if idx < len(result.pose_landmarks):
                lm = result.pose_landmarks[idx]
                row[offset + i * 3 : offset + i * 3 + 3] = (lm.x, lm.y, lm.z)
    return row


def frame_lm_from_raw(raw: np.ndarray, hands: tuple[bool, bool], t: float) -> FrameLM:
    """Build a FrameLM from one raw row (shared by live and test paths).

    ``vec`` is None when the pose is unusable (all 6 pose triplets NaN) — the
    shoulder normalisation would otherwise produce all-NaN.  Any other missing
    value (a hand or a pose joint absent this frame) is filled with 0.0
    **before** normalisation, exactly as ``interpolate_nans`` does for an
    all-NaN column in the clip-level pipeline (training-time convention:
    missing hand -> raw zero -> ``(0 - mid) / width`` after normalisation).
    Cross-frame interpolation itself is impossible online; the parity path
    (``extract_clip``) keeps the original interpolation untouched.
    """
    if not pose_present(raw):
        return FrameLM(t=t, vec=None, hands=hands)
    filled = np.where(np.isfinite(raw), raw, 0.0).astype(np.float32)
    vec = normalize_frame(filled)
    vec[~np.isfinite(vec)] = 0.0
    return FrameLM(t=t, vec=vec, hands=hands)


class HolisticExtractor:
    """Live extractor (plan §5 ``Extractor``).  Call ``close()`` when done."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        self._landmarker = create_landmarker(model_path)
        self._last_ts_ms = -1
        self._in_size: tuple[int, int] | None = None   # (h, w) of first frame

    def detect_raw(self, frame_bgr: np.ndarray, t: float) -> tuple[np.ndarray, tuple[bool, bool]]:
        """Raw (NaN-filled) 144-d row + hand presence for one BGR frame."""
        import cv2
        import mediapipe as mp

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # One landmarker graph per run: MediaPipe's segmentation smoothing
        # RET_CHECKs equal frame sizes on every call (measured crash cycling
        # mixed-resolution clips: 1080 vs 720 rows).  The original extraction
        # never hit this — extract_clip creates a fresh landmarker per clip.
        # Landmarks are normalised coordinates, so locking the graph to the
        # first frame's size is geometry-neutral (both corpus sizes are 16:9).
        if self._in_size is None:
            self._in_size = rgb.shape[:2]
        elif rgb.shape[:2] != self._in_size:
            h, w = self._in_size
            rgb = cv2.resize(rgb, (w, h))
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int(t * 1000)
        if ts_ms <= self._last_ts_ms:  # Tasks VIDEO mode needs increasing stamps
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms
        result = self._landmarker.detect_for_video(image, ts_ms)
        raw = extract_frame_landmarks(result)
        hands = (bool(result.left_hand_landmarks), bool(result.right_hand_landmarks))
        return raw, hands

    def process(self, frame_bgr: np.ndarray, t: float) -> FrameLM:  # noqa: D102 - plan §5
        raw, hands = self.detect_raw(frame_bgr, t)
        return frame_lm_from_raw(raw, hands, t)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HolisticExtractor":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def extract_clip(video_path: str | Path, model_path: str | Path | None = None) -> np.ndarray:
    """Reproduce scripts/03_extract_landmarks.py ``process_clip`` for one video.

    Returns the (T, 144) float32 array exactly as the original pipeline saved
    it (interpolated + shoulder-normalised).  Raises FileNotFoundError when the
    video cannot be opened and ValueError when it decodes to zero frames.
    """
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames: list[np.ndarray] = []
    frame_idx = 0
    landmarker = None
    try:
        landmarker = create_landmarker(model_path)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, int(frame_idx * 1000 / fps))
            frames.append(extract_frame_landmarks(result))
            frame_idx += 1
    finally:
        if landmarker is not None:
            landmarker.close()
        cap.release()

    if not frames:
        raise ValueError(f"zero frames: {video_path}")

    arr = np.asarray(frames, dtype=np.float32)
    arr = interpolate_nans(arr)
    arr = normalize_by_shoulders(arr)
    return arr
