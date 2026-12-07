"""Gated segmenter — plan §7.2 (milestone M3).

State machine per frame (fps-independent, seconds)::

    hands_any = any hand present
    wrist_y   = min y of the present wrists (smaller = higher; y down)
    speed     = EMA of max wrist displacement per second (shoulder-width units)
    active    = hands_any and (wrist_y < y_rest or speed > v_move)

    IDLE:     on_t = on_t + dt if active else 0
              if on_t >= on_hold_s:  state = SIGNING, t_start = t - on_t - pre_pad_s
    SIGNING:  off_t = 0 if active else off_t + dt
              if off_t >= off_hold_s:  emit [t_start, t - off_t + post_pad_s]; IDLE
              elif t - t_start >= max_len_s: emit [t_start, t]; t_start = t  # forced cut
    emit only when (t_end - t_start) >= min_len_s

Wrist definition: the plan says "min y of wrist(s) present".  The normalised
row's pose block also carries wrists (landmarks 15/16), but a missing pose
joint is filled with 0.0 before normalisation (DEMO-008) so it cannot be told
apart from a real value; hand presence, in contrast, is known exactly from
``FrameLM.hands`` and hand landmark 0 *is* the wrist.  The gate therefore uses
the present hands' landmark-0 y — same anatomical landmark, presence known.

A frame with ``vec is None`` (pose unusable) contributes no wrist and decays
the speed EMA toward 0, so it cannot open a segment on its own.

Emit semantics: ``pre_pad_s``/``post_pad_s`` are baked into the emitted
boundaries; the emitted ``Segment.x`` is the tensorised window
(``segment.tensorize`` — the same 08 idle-trim + front-align the training data
got), so approximate boundaries are refined again by the trim rule.
``flush()`` emits the pending SIGNING segment against the last frame's
timestamp (stream end); a never-confirmed IDLE run is dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import get_cfg
from ..types import FrameLM, Segment, Segmenter
from .tensorize import DEFAULT_LENGTH, tensorize_frames

# Hand landmark 0 (wrist) coordinates inside the 144-d row:
# left block starts at 0, right block at 63, each (x, y, z).
LEFT_X, LEFT_Y = 0, 1
RIGHT_X, RIGHT_Y = 63, 64

# Seconds of history kept behind "now" while IDLE (covers on_hold + pre_pad
# plus one frame of jitter, so t_start's pre-pad window is always buffered).
IDLE_SLACK_S = 1.0


@dataclass
class Activity:
    """One frame's activity signals (plan §7.2)."""

    hands_any: bool
    wrist_y: float | None   # min y of present wrists; None when no wrist this frame
    speed: float            # EMA wrist speed, shoulder-widths / second


class ActivityFeatures:
    """Per-frame wrist y + EMA wrist speed (shared by gate and calibration).

    ``speed_ema`` is the per-frame retention measured at the reference frame
    interval ``DT_REF = 1/30`` s (the datasets' native rate); at any other
    interval ``dt`` the effective alpha is ``1 - (1-speed_ema)**(dt/DT_REF)``,
    so the EMA's wall-clock time constant — and therefore the segmenter's
    boundaries — do not depend on the source fps (webcam timestamps are
    wall-clock and irregular, plan §7.1).
    """

    DT_REF = 1.0 / 30.0

    def __init__(self, speed_ema: float = 0.5) -> None:
        if not 0.0 < float(speed_ema) <= 1.0:
            raise ValueError("speed_ema must be in (0, 1]")
        self.alpha = float(speed_ema)
        self.speed = 0.0
        self._prev: dict[int, tuple[float, float]] = {}

    def update(self, f: FrameLM, dt: float) -> Activity:
        """Advance the EMA with this frame and return its activity signals.

        ``speed <- a * inst + (1 - a) * speed`` with the time-corrected ``a``
        above; ``inst`` is the largest per-wrist displacement/second against
        the previous frame that had that wrist (0 when nothing is measurable,
        so the EMA decays while hands/pose are absent instead of holding a
        stale value).  ``dt <= 0`` keeps the speed unchanged (duplicate
        timestamps carry no motion information).
        """
        hands_any = bool(f.hands[0] or f.hands[1])
        ys: list[float] = []
        inst = 0.0
        new_prev: dict[int, tuple[float, float]] = {}
        if f.vec is not None:
            for hand, (ix, iy) in ((0, (LEFT_X, LEFT_Y)), (1, (RIGHT_X, RIGHT_Y))):
                if not f.hands[hand]:
                    continue
                x, y = float(f.vec[ix]), float(f.vec[iy])
                ys.append(y)
                prev = self._prev.get(hand)
                if prev is not None and dt > 0.0:
                    inst = max(inst, ((x - prev[0]) ** 2 + (y - prev[1]) ** 2) ** 0.5 / dt)
                new_prev[hand] = (x, y)
        self._prev = new_prev
        if dt > 0.0:
            a = 1.0 - (1.0 - self.alpha) ** (dt / self.DT_REF)
            self.speed = a * inst + (1.0 - a) * self.speed
        return Activity(hands_any=hands_any,
                        wrist_y=min(ys) if ys else None,
                        speed=self.speed)


class GatedSegmenter(Segmenter):
    """Plan §7.2 gated segmenter (plan §5 ``Segmenter``: push/flush)."""

    def __init__(self, on_hold_s: float = 0.15, off_hold_s: float = 0.50,
                 min_len_s: float = 0.40, max_len_s: float = 4.00,
                 pre_pad_s: float = 0.20, post_pad_s: float = 0.20,
                 y_rest: float = 0.80, v_move: float = 0.50,
                 speed_ema: float = 0.5, length: int = DEFAULT_LENGTH,
                 resample_to_fps: float | None = None) -> None:
        self.on_hold_s = float(on_hold_s)
        self.off_hold_s = float(off_hold_s)
        self.min_len_s = float(min_len_s)
        self.max_len_s = float(max_len_s)
        self.pre_pad_s = float(pre_pad_s)
        self.post_pad_s = float(post_pad_s)
        self.y_rest = float(y_rest)
        self.v_move = float(v_move)
        self.length = int(length)
        self.resample_to_fps = resample_to_fps
        self._features = ActivityFeatures(speed_ema)

        self._state = "IDLE"
        self._on_t = 0.0
        self._off_t = 0.0
        self._t_start = 0.0
        self._buf: list[FrameLM] = []
        self._prev_t: float | None = None
        self._last_t: float | None = None

    @classmethod
    def from_config(cls, cfg: dict) -> "GatedSegmenter":
        """Build from ``configs/app.yaml`` (``segmenter:`` + ``tensor:``)."""
        return cls(
            on_hold_s=get_cfg(cfg, "segmenter.on_hold_s", 0.15),
            off_hold_s=get_cfg(cfg, "segmenter.off_hold_s", 0.50),
            min_len_s=get_cfg(cfg, "segmenter.min_len_s", 0.40),
            max_len_s=get_cfg(cfg, "segmenter.max_len_s", 4.00),
            pre_pad_s=get_cfg(cfg, "segmenter.pre_pad_s", 0.20),
            post_pad_s=get_cfg(cfg, "segmenter.post_pad_s", 0.20),
            y_rest=get_cfg(cfg, "segmenter.y_rest", 0.80),
            v_move=get_cfg(cfg, "segmenter.v_move", 0.50),
            speed_ema=get_cfg(cfg, "segmenter.speed_ema", 0.5),
            length=int(get_cfg(cfg, "tensor.length", DEFAULT_LENGTH)),
            resample_to_fps=get_cfg(cfg, "tensor.resample_to_fps", None),
        )

    # ------------------------------------------------------------- activity ---
    def _active(self, f: FrameLM, dt: float) -> bool:
        act = self._features.update(f, dt)
        if not act.hands_any:
            return False
        y_ok = act.wrist_y is not None and act.wrist_y < self.y_rest
        return y_ok or act.speed > self.v_move

    @property
    def in_flight(self) -> bool:
        """True while a SIGNING run is open (its segment not yet emitted).

        The pipeline runner (plan §7.4) uses this to hold sentence commits
        while the signer may still be signing — the off-hold has not elapsed
        yet, so "idle for ``commit_idle_s``" cannot be true.  Optional
        capability: unknown segmenters default to False (decision DEMO-011).
        """
        return self._state == "SIGNING"

    # ------------------------------------------------------------ state machine
    def push(self, f: FrameLM) -> list[Segment]:  # noqa: D102 - plan §5
        dt = 0.0 if self._prev_t is None else max(0.0, f.t - self._prev_t)
        self._prev_t = f.t
        self._last_t = f.t
        self._buf.append(f)
        active = self._active(f, dt)
        out: list[Segment] = []

        if self._state == "IDLE":
            self._on_t = self._on_t + dt if active else 0.0
            if self._on_t >= self.on_hold_s:
                self._state = "SIGNING"
                self._t_start = max(0.0, f.t - self._on_t - self.pre_pad_s)
        else:  # SIGNING
            if active:
                self._off_t = 0.0
            else:
                self._off_t += dt
                if self._off_t >= self.off_hold_s:
                    seg = self._emit(self._t_start,
                                     f.t - self._off_t + self.post_pad_s)
                    if seg is not None:
                        out.append(seg)
                    self._state = "IDLE"
                    self._on_t = 0.0
                    self._off_t = 0.0
            if self._state == "SIGNING" and f.t - self._t_start >= self.max_len_s:
                seg = self._emit(self._t_start, f.t)   # forced cut, stay SIGNING
                if seg is not None:
                    out.append(seg)
                self._t_start = f.t
                self._off_t = 0.0

        self._trim_buf(f.t)
        return out

    def flush(self) -> list[Segment]:  # noqa: D102 - plan §5
        if self._state == "SIGNING" and self._last_t is not None:
            seg = self._emit(self._t_start, self._last_t + self.post_pad_s)
            self._state = "IDLE"
            self._on_t = 0.0
            self._off_t = 0.0
            return [seg] if seg is not None else []
        return []

    # -------------------------------------------------------------- internals --
    def _emit(self, t_start: float, t_end: float) -> Segment | None:
        t0 = max(0.0, t_start)
        if t_end - t0 < self.min_len_s:
            return None
        frames = [g for g in self._buf if t0 - 1e-9 <= g.t <= t_end + 1e-9]
        if not frames:
            return None
        x, n_valid, _fps = tensorize_frames(frames, self.length, self.resample_to_fps)
        return Segment(t_start=t0, t_end=float(t_end), x=x, n_valid=n_valid)

    def _trim_buf(self, now: float) -> None:
        if self._state == "SIGNING":
            floor = self._t_start
        else:
            floor = now - (self.on_hold_s + self.pre_pad_s + IDLE_SLACK_S)
        if self._buf and self._buf[0].t < floor:
            self._buf = [g for g in self._buf if g.t >= floor]
