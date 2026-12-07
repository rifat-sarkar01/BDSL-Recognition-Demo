"""Sliding-window segmenter — plan §7.2 "Sliding mode" (milestone M3).

Every ``stride_s`` after the window first fills, emit the last ``window_s``
seconds as a ``Segment`` (tensorised exactly like the gated path); the word
filter downstream keeps windows passing ``tau``/``margin`` and suppresses
repeats within ``dedupe_s`` — de-duplication is *not* done here so both
segmenter modes share one word policy (§7.4).

Memory is bounded: only the last ``window_s`` seconds of frames are kept.
``flush()`` emits a final window when a full stride has elapsed since the
previous emit and the tail still holds ``window_s`` of frames.
"""

from __future__ import annotations

from ..config import get_cfg
from ..types import FrameLM, Segment, Segmenter
from .tensorize import DEFAULT_LENGTH, tensorize_frames


class SlidingSegmenter(Segmenter):
    """Plan §7.2 sliding mode (plan §5 ``Segmenter``: push/flush)."""

    def __init__(self, window_s: float = 1.8, stride_s: float = 0.3,
                 length: int = DEFAULT_LENGTH,
                 resample_to_fps: float | None = None) -> None:
        if window_s <= 0 or stride_s <= 0:
            raise ValueError("window_s and stride_s must be > 0")
        self.window_s = float(window_s)
        self.stride_s = float(stride_s)
        self.length = int(length)
        self.resample_to_fps = resample_to_fps
        self._buf: list[FrameLM] = []
        self._last_emit_t: float | None = None

    @classmethod
    def from_config(cls, cfg: dict) -> "SlidingSegmenter":
        """Build from ``configs/app.yaml`` (``segmenter.sliding`` + ``tensor``)."""
        sliding = get_cfg(cfg, "segmenter.sliding", {}) or {}
        return cls(
            window_s=float(get_cfg(sliding, "window_s", 1.8)),
            stride_s=float(get_cfg(sliding, "stride_s", 0.3)),
            length=int(get_cfg(cfg, "tensor.length", DEFAULT_LENGTH)),
            resample_to_fps=get_cfg(cfg, "tensor.resample_to_fps", None),
        )

    @property
    def in_flight(self) -> bool:
        """Sliding mode has no open/closed state — windows are emitted on a
        fixed stride, so sentence commits are driven purely by the §7.4 idle
        timer (decision DEMO-011).
        """
        return False

    def push(self, f: FrameLM) -> list[Segment]:  # noqa: D102 - plan §5
        self._buf.append(f)
        out: list[Segment] = []
        span = f.t - self._buf[0].t
        stride_due = (self._last_emit_t is None
                      or f.t - self._last_emit_t >= self.stride_s)
        if span >= self.window_s and stride_due:
            seg = self._emit(f.t - self.window_s, f.t)
            if seg is not None:
                out.append(seg)
            self._last_emit_t = f.t
            floor = f.t - self.window_s
            self._buf = [g for g in self._buf if g.t >= floor]
        return out

    def flush(self) -> list[Segment]:  # noqa: D102 - plan §5
        if not self._buf:
            return []
        t_last = self._buf[-1].t
        stride_due = (self._last_emit_t is None
                      or t_last - self._last_emit_t >= self.stride_s)
        if t_last - self._buf[0].t >= self.window_s and stride_due:
            seg = self._emit(t_last - self.window_s, t_last)
            self._last_emit_t = t_last
            return [seg] if seg is not None else []
        return []

    def _emit(self, t0: float, t1: float) -> Segment | None:
        frames = [g for g in self._buf if t0 - 1e-9 <= g.t <= t1 + 1e-9]
        if not frames:
            return None
        x, n_valid, _fps = tensorize_frames(frames, self.length, self.resample_to_fps)
        return Segment(t_start=float(t0), t_end=float(t1), x=x, n_valid=n_valid)
