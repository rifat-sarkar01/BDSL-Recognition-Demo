"""Video capture sources — plan §7.1 / §4.2.

D11: webcam frames are never saved; ``WebcamSource`` only yields frames to the
live pipeline and ``preview()`` returns a display-only mirrored copy —
landmarks always come from the un-mirrored frame (§4.2).

Both sources share one read contract:
    ok, frame_bgr, t = source.read()   # t = seconds since source start
``t`` is deterministic (frame_idx / fps) for files and wall-clock for the webcam.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config import get_cfg


def mirror(frame: np.ndarray) -> np.ndarray:
    """Horizontally flipped, contiguous copy (preview only — D11/§4.2)."""
    return np.ascontiguousarray(frame[:, ::-1])


class VideoFileSource:
    """Read a video file frame by frame with deterministic timestamps."""

    def __init__(self, path: str | Path) -> None:
        import cv2

        self._cv2 = cv2
        self.path = str(path)
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            raise FileNotFoundError(self.path)
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._fps = float(fps) if fps and fps > 0 else 30.0  # same fallback as 03
        self._n = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._i = 0

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def n_frames(self) -> int:
        return self._n

    @property
    def is_open(self) -> bool:
        return self._cap.isOpened()

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        ok, frame = self._cap.read()
        if not ok:
            return False, None, 0.0
        t = self._i / self._fps
        self._i += 1
        return True, frame, t

    def release(self) -> None:
        self._cap.release()

    def __enter__(self) -> "VideoFileSource":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


class WebcamSource:
    """Live capture at the configured resolution with wall-clock timestamps."""

    def __init__(self, index: int = 0, width: int = 640, height: int = 480,
                 mirror_preview: bool = True) -> None:
        import cv2

        self._cv2 = cv2
        self.index = index
        self.mirror_preview = mirror_preview
        self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise RuntimeError(f"webcam {index} is not available")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or width)
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or height)
        self._t0 = time.monotonic()

    @property
    def fps(self) -> float:
        fps = self._cap.get(self._cv2.CAP_PROP_FPS)
        return float(fps) if fps and fps > 0 else 30.0

    @property
    def size(self) -> tuple[int, int]:
        return self._width, self._height

    @property
    def is_open(self) -> bool:
        return self._cap.isOpened()

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        """Un-mirrored frame + seconds since open (landmarks use this — §4.2)."""
        ok, frame = self._cap.read()
        if not ok:
            return False, None, 0.0
        return True, frame, time.monotonic() - self._t0

    def preview(self, frame: np.ndarray) -> np.ndarray:
        """Display-only mirrored copy when mirror_preview is on (D11/§4.2)."""
        return mirror(frame) if self.mirror_preview else frame

    def release(self) -> None:
        self._cap.release()

    def __enter__(self) -> "WebcamSource":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


def open_source(cfg: dict[str, Any], kind: str, video_path: str | Path | None = None):
    """Build a source from configs/app.yaml (plan §6 ``source:`` block)."""
    if kind == "webcam":
        return WebcamSource(
            index=int(get_cfg(cfg, "source.webcam_index", 0)),
            width=int(get_cfg(cfg, "source.width", 640)),
            height=int(get_cfg(cfg, "source.height", 480)),
            mirror_preview=bool(get_cfg(cfg, "source.mirror_preview", True)),
        )
    if kind == "video":
        if video_path is None:
            raise ValueError("kind='video' needs a video_path")
        return VideoFileSource(video_path)
    raise ValueError(f"unknown source kind: {kind!r}")


def bench(source: Any, process_fn: Callable[[np.ndarray, float], Any],
          n_frames: int) -> dict[str, Any]:
    """Measure read+process throughput (the M1 FPS gate).

    ``process_fn(frame, t)`` is usually ``extractor.process``.  Stops at the
    end of the stream.  Returns frames processed, elapsed seconds and FPS.
    """
    t0 = time.perf_counter()
    n = 0
    first = t0
    while n < n_frames:
        ok, frame, t = source.read()
        if not ok:
            break
        process_fn(frame, t)
        n += 1
        if n == 1:
            first = time.perf_counter()  # exclude source warm-up (first decode)
    elapsed = time.perf_counter() - first
    if n <= 1:
        return {"frames": n, "seconds": 0.0, "fps": 0.0}
    return {"frames": n, "seconds": round(elapsed, 3),
            "fps": round((n - 1) / elapsed, 2)}
