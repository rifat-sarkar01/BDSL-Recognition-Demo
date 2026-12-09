"""UI main window and worker threads — plan §7.7 (UI), §4.2 (threads), §M5.

Thread chain exactly as plan §4.2::

    Capture -> q_frames(maxsize=2, drop-oldest) -> Landmark+Segment thread
           -> q_seg -> Inference worker -> q_words -> Orchestrator
           -> LLM+TTS worker -> Qt signals -> UI

The UI thread only renders: every widget update comes from a Qt signal
emitted by a worker thread (queued connection) or from the 500 ms stats
timer.  High-rate frames are coalesced — at most one ``frame_ready`` signal
is in flight, so a slow render drops frames instead of queueing them
(drop-oldest, §4.2).  Control messages (edits, toggles) travel through
plain queues so the UI never blocks on pipeline state.

Webcam preview is mirrored for the user; landmarks always come from the
un-mirrored frame (the source yields un-mirrored frames, §4.2).  D11: frames
are never saved — the event log (§7.8) contains text, timings and counters
only.  Run with ``QT_QPA_PLATFORM=offscreen`` for automated soak tests
(DEMO-014).

Entry point::

    python -m bdsl_app.ui.main_window [--video X.mp4 [Y.mp4 ...] | --webcam]
        [--loop] [--loop-gap-s 3] [--soak-s 600] [--auto-start]
        [--auto-speak] [--no-play] [--llm-off]
        [--tts both|gtts|mms|off] [--mode gated|sliding]
        [--vocab all|demo38] [--tag NAME]
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox,
                               QFileDialog, QHBoxLayout, QLabel,
                               QPushButton, QVBoxLayout, QWidget)

from ..config import REPO_ROOT, get_cfg, load_config
from ..io.source import mirror, open_source
from ..logging_utils import EventLog
from ..types import WordEvent
from .widgets import ModelPanel, SentencePanel, VideoPanel, WordChips

STATES = ("IDLE", "SIGNING", "PROCESSING")


# --------------------------------------------------------------------- util --
class DropOldestQueue:
    """Bounded queue that drops the oldest item when full (plan §4.2).

    Thread-safe; ``put`` never blocks.  ``get`` raises ``queue.Empty`` on
    timeout so callers can keep draining control messages.
    """

    def __init__(self, maxsize: int) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.maxsize = int(maxsize)
        self.dropped = 0
        self.put_total = 0
        self._items: deque[Any] = deque()
        self._cond = threading.Condition()

    def put(self, item: Any) -> bool:
        """Append ``item``; returns True when an older item was dropped."""
        with self._cond:
            self.put_total += 1
            dropped = len(self._items) >= self.maxsize
            if dropped:
                self._items.popleft()
                self.dropped += 1
            self._items.append(item)
            self._cond.notify()
        return dropped

    def get(self, timeout: float | None = None) -> Any:
        with self._cond:
            if not self._items and not self._cond.wait_for(
                    lambda: self._items, timeout):
                raise queue.Empty
            return self._items.popleft()

    def get_nowait(self) -> Any:
        return self.get(timeout=0)

    def empty(self) -> bool:
        with self._cond:
            return not self._items

    def qsize(self) -> int:
        with self._cond:
            return len(self._items)

    def clear(self) -> int:
        with self._cond:
            n = len(self._items)
            self._items.clear()
            return n


class FramePacer:
    """Real-time pacing for video-file input (files decode faster than fps).

    Drift-corrected: each deadline advances by one period; when behind,
    the deadline restarts from *now* (no burst to catch up).
    """

    def __init__(self, fps: float, enabled: bool = True) -> None:
        self.period = 1.0 / max(float(fps), 1e-6)
        self.enabled = bool(enabled)
        self._next: float | None = None

    def wait(self) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        if self._next is None:
            self._next = now + self.period
        delay = self._next - now
        if delay > 0:
            time.sleep(delay)
            self._next += self.period
        else:
            self._next = now + self.period

    def reset(self) -> None:
        self._next = None


class PipelineState:
    """Counters shared across worker threads (plain ints; GIL-safe access)."""

    def __init__(self) -> None:
        self.last_t = 0.0        # latest stream time seen by the landmark thread
        self.infer_busy = 0      # inference worker inside predict/decide
        self.llm_busy = 0        # LLM+TTS worker inside a job


class RunStats:
    """Aggregate measurements for the §M5 gate report (summary.json, §7.8)."""

    STAGES = ("landmark_ms", "infer_ms", "llm_ms", "tts_ms")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.lat: dict[str, list[float]] = {k: [] for k in self.STAGES}
        self.counts: dict[str, int] = {}
        self.ui_max_gap_ms = 0.0
        self.frame_gap_max_ms = 0.0
        self.peak_rss_mb = 0.0

    def add_lat(self, stage: str, ms: float) -> None:
        with self._lock:
            bucket = self.lat.get(stage)
            if bucket is not None:
                bucket.append(float(ms))

    def inc(self, key: str, n: int = 1) -> None:
        with self._lock:
            self.counts[key] = self.counts.get(key, 0) + n

    def set_count(self, key: str, n: int) -> None:
        with self._lock:
            self.counts[key] = int(n)

    def set_max(self, key: str, value: float) -> None:
        with self._lock:
            if key == "ui_gap":
                self.ui_max_gap_ms = max(self.ui_max_gap_ms, float(value))
            elif key == "frame_gap":
                self.frame_gap_max_ms = max(self.frame_gap_max_ms, float(value))

    def sample_rss(self) -> float:
        """Sample resident memory (MB) and remember the peak."""
        try:
            import psutil
            mb = psutil.Process().memory_info().rss / 1e6
        except Exception:
            return 0.0
        with self._lock:
            self.peak_rss_mb = max(self.peak_rss_mb, mb)
        return mb

    @staticmethod
    def _pct(vals: list[float], q: float) -> float | None:
        if not vals:
            return None
        s = sorted(vals)
        return round(s[min(len(s) - 1, int(round(q * (len(s) - 1))))], 2)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            counts = dict(self.counts)
            lat = {k: list(v) for k, v in self.lat.items()}
            ui_gap = self.ui_max_gap_ms
            frame_gap = self.frame_gap_max_ms
            peak = self.peak_rss_mb
        return {
            "counts": counts,
            "latency_ms": {
                stage: {"n": len(vals),
                        "p50": self._pct(vals, 0.50),
                        "p95": self._pct(vals, 0.95),
                        "max": round(max(vals), 2) if vals else None}
                for stage, vals in lat.items()},
            "ui_max_gap_ms": round(ui_gap, 1),
            "frame_gap_max_ms": round(frame_gap, 1),
            "peak_rss_mb": round(peak, 1),
        }


def _ensure_scripts_path() -> None:
    """Make ``scripts.overlay_preview`` importable (overlay drawing reuse)."""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


# ------------------------------------------------------------------- bridge --
class Bridge(QObject):
    """Signals emitted by worker threads and consumed on the UI thread."""

    frame_ready = Signal(object)      # np.ndarray (uniquely owned payload)
    segment_done = Signal(object)     # {"a": ModelOut, "b": ModelOut, "ens": ...}
    word_added = Signal(object)       # chip dict
    job_ready = Signal(object)        # committed sentence job (raw words line)
    sentence_ready = Signal(object)   # {chosen, sentence, source, timings, audio, auto}
    llm_status = Signal(str)
    tts_status = Signal(str)
    cleared = Signal()                # orchestrator buffer emptied
    notice = Signal(str)              # status-bar text
    source_info = Signal(str, bool)   # camera identity + connected flag
    run_stopped = Signal()            # background stop sequence finished

    def __init__(self) -> None:
        super().__init__()
        self.frame_pending = False    # coalescing flag for frame_ready


# ------------------------------------------------------------------ capture --
class CaptureThread(threading.Thread):
    """Reads the source and feeds ``q_frames`` (drop-oldest, §4.2).

    Video files are paced to their native fps (``FramePacer``) so the soak
    runs in real time.  With ``loop`` the input restarts at EOF; stream time
    stays **monotonic** across restarts (``t_offset``) so the word filter's
    dedupe and the §7.4 idle timer keep working over loop boundaries.  When
    ``gap_s > 0`` the restart inserts black, motion-free frames with
    advancing timestamps — a synthetic sentence pause that lets the gated
    segmenter close and the idle commit fire exactly as it would on a live
    signer's pause (black frames carry no landmarks: ``FrameLM.vec is None``
    contributes no motion, gate.py).
    """

    def __init__(self, source_factory: Callable[[], Any],
                 q_frames: DropOldestQueue, pacer: FramePacer, *,
                 loop: bool = False, gap_s: float = 0.0,
                 on_restart: Callable[[], None] | None = None,
                 bridge: Bridge | None = None) -> None:
        super().__init__(name="capture", daemon=True)
        self.source_factory = source_factory
        self.q_frames = q_frames
        self.pacer = pacer
        self.loop = bool(loop)
        self.gap_s = max(0.0, float(gap_s))
        self.on_restart = on_restart
        self.bridge = bridge
        self.stop_event = threading.Event()
        self.frames = 0
        self.eof = False
        self._last_shape: tuple[int, int] | None = None
        self._last_stream_t: float | None = None

    def stop(self) -> None:
        self.stop_event.set()

    def _emit_gap(self, offset: float) -> float:
        """Black idle frames between laps; returns the updated stream time."""
        import numpy as np

        if self._last_shape is None:
            return offset
        h, w = self._last_shape
        n = int(self.gap_s / max(self.pacer.period, 1e-6))
        t = self._last_stream_t if self._last_stream_t is not None else offset
        for _ in range(n):
            if self.stop_event.is_set():
                break
            self.pacer.wait()
            t += self.pacer.period
            self.frames += 1
            self.q_frames.put((np.zeros((h, w, 3), dtype=np.uint8), t))
        self._last_stream_t = t
        return t

    def run(self) -> None:
        offset = 0.0
        while not self.stop_event.is_set():
            try:
                src = self.source_factory()
            except Exception as exc:            # no webcam / bad path
                if self.bridge is not None:
                    self.bridge.notice.emit(f"source unavailable: {exc}")
                    self.bridge.source_info.emit(
                        f"camera unavailable — {exc}", False)
                self.eof = True
                return
            if self.bridge is not None:
                describe = getattr(src, "describe", None)
                if callable(describe):
                    self.bridge.source_info.emit(describe(), True)
            while not self.stop_event.is_set():
                self.pacer.wait()
                ok, frame, t = src.read()
                if not ok:
                    break
                self.frames += 1
                self._last_shape = frame.shape[:2]
                stream_t = t + offset
                self._last_stream_t = stream_t
                self.q_frames.put((frame, stream_t))
            src.release()
            if self.stop_event.is_set() or not self.loop:
                self.eof = True
                if not self.stop_event.is_set() and self.bridge is not None:
                    # a live camera that stops delivering frames is a
                    # disconnect, not an end of file (DEMO-018)
                    self.bridge.notice.emit(
                        "camera disconnected or produced no frames"
                        if getattr(src, "is_live", False) else "end of video")
                return
            if self.on_restart is not None:
                self.on_restart()
            if self.gap_s > 0:
                self._emit_gap(offset)
            # keep stream time monotonic across the restart (dedupe/idle)
            if self._last_stream_t is not None:
                offset = self._last_stream_t + self.pacer.period
            self.pacer.reset()


# ------------------------------------------------------- landmark + segment --
class LandmarkThread(threading.Thread):
    """MediaPipe extraction + overlay drawing + segmenter push (§4.2).

    Owns the extractor (created and closed inside ``run``), swaps the
    segmenter on a ``("segmenter", mode)`` control message, advances the
    shared stream clock and emits at most one frame signal at a time.
    """

    def __init__(self, q_frames: DropOldestQueue, q_seg: DropOldestQueue,
                 bridge: Bridge, state: PipelineState, cfg: dict[str, Any],
                 stats: RunStats, log: EventLog, *,
                 segmenter: Any, mirror_display: bool = False) -> None:
        super().__init__(name="landmark", daemon=True)
        self.q_frames = q_frames
        self.q_seg = q_seg
        self.bridge = bridge
        self.state = state
        self.cfg = cfg
        self.stats = stats
        self.log = log
        self.segmenter = segmenter
        self.mirror_display = bool(mirror_display)
        self.q_ctrl: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self.proc_frames = 0

    def stop(self) -> None:
        self.stop_event.set()

    def _drain_ctrl(self) -> None:
        while True:
            try:
                kind, value = self.q_ctrl.get_nowait()
            except queue.Empty:
                return
            if kind == "segmenter":
                from ..segment import build_segmenter
                self.segmenter = build_segmenter(self.cfg, mode=value)
                self.log.event("segmenter_mode", mode=str(value))

    def run(self) -> None:
        import cv2

        from ..landmarks.extractor import HolisticExtractor, frame_lm_from_raw

        _ensure_scripts_path()
        # Reuse M1's overlay drawing (constants + helpers) — do not reimplement.
        from scripts.overlay_preview import (COL_LH, COL_POSE, COL_RH,
                                             HAND_EDGES, POSE_EDGES,
                                             _draw_edges, _pts)

        extractor = HolisticExtractor()
        last_wall = time.monotonic()
        try:
            while not self.stop_event.is_set():
                self._drain_ctrl()
                try:
                    frame, t = self.q_frames.get(timeout=0.1)
                except queue.Empty:
                    continue
                t0 = time.perf_counter()
                raw, hands = extractor.detect_raw(frame, t)
                h, w = frame.shape[:2]
                _draw_edges(cv2, frame, _pts(raw, 126, w, h), POSE_EDGES, COL_POSE)
                _draw_edges(cv2, frame, _pts(raw, 0, w, h), HAND_EDGES, COL_LH)
                _draw_edges(cv2, frame, _pts(raw, 63, w, h), HAND_EDGES, COL_RH)
                cv2.putText(frame, f"hands L={int(hands[0])} R={int(hands[1])}",
                            (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1, cv2.LINE_AA)
                f = frame_lm_from_raw(raw, hands, t)
                segs = self.segmenter.push(f)   # includes tensorize on close
                stage_ms = (time.perf_counter() - t0) * 1000.0
                self.proc_frames += 1
                self.state.last_t = t
                self.stats.add_lat("landmark_ms", stage_ms)
                now = time.monotonic()
                self.stats.set_max("frame_gap", (now - last_wall) * 1000.0)
                last_wall = now
                for seg in segs:
                    self.q_seg.put((seg, {"landmark_ms": round(stage_ms, 2),
                                          "t_frame": t}))
                # display: mirrored for the webcam preview (§4.2), skeleton
                # drawn on the un-mirrored frame first, then flipped as a whole
                disp = mirror(frame) if self.mirror_display else frame
                if not self.bridge.frame_pending:
                    self.bridge.frame_pending = True
                    # popped frames are uniquely owned (cv2 allocates per read),
                    # so the payload needs no defensive copy
                    self.bridge.frame_ready.emit(disp)
        finally:
            extractor.close()


# --------------------------------------------------------------- inference --
class InferenceThread(threading.Thread):
    """Recognizer + word filter over ``q_seg`` (plan §5, §4.2).

    Swaps the word filter on a ``("vocab", preset)`` control message; logs
    one ``segment`` event (stage latencies, top-1s) and one ``word`` event
    per kept word (§7.8).
    """

    def __init__(self, q_seg: DropOldestQueue, word_sink: DropOldestQueue,
                 bridge: Bridge, state: PipelineState, stats: RunStats,
                 log: EventLog, *, recognizer: Any, word_filter: Any,
                 cfg: dict[str, Any], labels: list[str]) -> None:
        super().__init__(name="inference", daemon=True)
        self.q_seg = q_seg
        self.word_sink = word_sink
        self.bridge = bridge
        self.state = state
        self.stats = stats
        self.log = log
        self.recognizer = recognizer
        self.word_filter = word_filter
        self.cfg = cfg
        self.labels = labels
        self.q_ctrl: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()

    def stop(self) -> None:
        self.stop_event.set()

    def _drain_ctrl(self) -> None:
        while True:
            try:
                kind, value = self.q_ctrl.get_nowait()
            except queue.Empty:
                return
            if kind == "vocab":
                from ..postproc.words import VocabWordFilter
                self.cfg.setdefault("words", {})["vocab_preset"] = str(value)
                self.word_filter = VocabWordFilter.from_config(self.cfg)
                self.log.event("vocab_preset", preset=str(value))

    @staticmethod
    def _top1(out: Any) -> list[Any]:
        if not out.topk:
            return [None, None]
        idx, p = out.topk[0]
        return [int(idx), round(float(p), 4)]

    def run(self) -> None:
        while not self.stop_event.is_set():
            self._drain_ctrl()
            try:
                seg, meta = self.q_seg.get(timeout=0.1)
            except queue.Empty:
                continue
            self.state.infer_busy += 1
            ok = True
            try:
                t0 = time.perf_counter()
                a, b, ens = self.recognizer.predict(seg)
                ev = self.word_filter.decide(seg.t_start, seg.t_end, a, b, ens)
                infer_ms = (time.perf_counter() - t0) * 1000.0
            except Exception as exc:        # one bad segment must not kill us
                ok = False
                self.stats.inc("infer_errors")
                self.log.event("infer_error",
                               error=f"{type(exc).__name__}: {exc}")
            finally:
                self.state.infer_busy -= 1
            if not ok:
                continue
            self.stats.add_lat("infer_ms", infer_ms)
            self.stats.inc("segments")
            self.log.event(
                "segment", t_start=round(seg.t_start, 3),
                t_end=round(seg.t_end, 3),
                landmark_ms=meta.get("landmark_ms"),
                infer_ms=round(infer_ms, 2),
                a_ms=round(float(a.ms), 2), b_ms=round(float(b.ms), 2),
                a_top1=self._top1(a), b_top1=self._top1(b),
                ens_top1=self._top1(ens), kept=ev is not None)
            self.bridge.segment_done.emit({"a": a, "b": b, "ens": ens})
            if ev is not None:
                self.stats.inc("words")
                bangla = (self.labels[int(ev.idx)]
                          if 0 <= int(ev.idx) < len(self.labels) else "")
                self.log.event("word", idx=int(ev.idx), bangla=bangla,
                               status=ev.status,
                               t_start=round(ev.t_start, 3),
                               t_end=round(ev.t_end, 3))
                self.word_sink.put(ev)


# ----------------------------------------------------------- orchestrator --
class Orchestrator(QObject):
    """Sentence buffer, §7.4 idle commit and §7.7 edits (own thread via
    ``OrchestratorThread.step``).

    Commit rule mirrors ``pipeline.runner`` exactly: stream idle past
    ``words.commit_idle_s`` **and** no segment in flight (DEMO-011).  The
    shared stream clock comes from ``PipelineState.last_t``.  Control
    messages arrive through ``q_ctrl`` so widget edits never touch pipeline
    state from the UI thread.  Owns its output queue ``q_llm`` (never drops
    a committed sentence).
    """

    word_added = Signal(object)
    job_ready = Signal(object)
    cleared = Signal()

    def __init__(self, cfg: dict[str, Any], labels: list[str],
                 in_flight: Callable[[], bool],
                 log: EventLog | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.labels = list(labels)
        self.in_flight = in_flight
        self.log = log
        self.q_words: DropOldestQueue = DropOldestQueue(64)
        self.q_ctrl: queue.Queue = queue.Queue()
        self.q_llm: queue.Queue = queue.Queue()
        self.commit_idle_s = float(get_cfg(cfg, "words.commit_idle_s", 2.0))
        self.llm_enabled = True
        self.tts_order: tuple[str, ...] = ("gtts", "mms")
        self.auto_speak = False
        self.n_commits = 0
        self.words: list[WordEvent] = []
        self.chips: list[dict[str, Any]] = []

    # ---------------------------------------------------------- intake -----
    def _bw(self, idx: int) -> str:
        return self.labels[idx] if 0 <= idx < len(self.labels) else ""

    def add_word(self, ev: WordEvent) -> None:
        chip = {
            "idx": int(ev.idx),
            "bangla": self._bw(int(ev.idx)),
            "status": ev.status,
            "candidates": [(int(i), self._bw(int(i)))
                           for i, _ in ev.ens.topk[:3]],
        }
        self.words.append(ev)
        self.chips.append(chip)
        self.word_added.emit(chip)

    def step(self, t: float) -> None:
        """One iteration: drain control messages and words, then tick."""
        while True:
            try:
                kind, value = self.q_ctrl.get_nowait()
            except queue.Empty:
                break
            self._ctrl(kind, value)
        while not self.q_words.empty():
            self.add_word(self.q_words.get_nowait())
        self.tick(t)

    def _ctrl(self, kind: str, value: Any) -> None:
        if kind == "commit":
            self.flush(manual=True)
        elif kind == "flush":
            self.flush()
        elif kind == "clear":
            self.clear()
        elif kind == "chips":
            self.apply_chips(value)
        elif kind == "llm":
            self.llm_enabled = bool(value)
        elif kind == "tts":
            self.tts_order = tuple(value)
        elif kind == "auto":
            self.auto_speak = bool(value)

    # ----------------------------------------------------------- commit ----
    def tick(self, t: float) -> None:
        if not self.words:
            return
        if self.in_flight():            # DEMO-011: no commit mid-signing
            return
        if t - self.words[-1].t_end >= self.commit_idle_s:
            self.flush()

    def flush(self, manual: bool = False) -> None:
        """Commit the current buffer as one sentence (runner parity)."""
        if not self.words:
            return
        job = {
            "words": list(self.words),
            "raw": " ".join(self._bw(int(w.idx)) for w in self.words),
            "llm": bool(self.llm_enabled),
            "tts_order": tuple(self.tts_order),
            "auto": bool(self.auto_speak),
            "n": self.n_commits + 1,
            "manual": bool(manual),
        }
        self.n_commits += 1
        self.words.clear()
        self.chips.clear()
        if self.log is not None:
            self.log.event("commit", n=job["n"], raw=job["raw"],
                           manual=job["manual"])
        self.q_llm.put(job)
        self.job_ready.emit(job)
        self.cleared.emit()

    # ------------------------------------------------------------ edits ----
    def apply_chips(self, chips: list[dict[str, Any]]) -> None:
        """Sync the buffer after a chip delete/swap (chips mirror words 1:1)."""
        if len(chips) < len(self.words):
            del self.words[len(chips):]
        elif len(chips) > len(self.words):      # cannot happen; be safe
            chips = chips[:len(self.words)]
        for w, c in zip(self.words, chips):
            new_idx = int(c.get("idx", w.idx))
            if new_idx == int(w.idx):
                continue
            w.idx = new_idx
            # put the edited word first so the §7.5 prompt prefers it
            rest = [(int(i), float(p)) for i, p in w.ens.topk
                    if int(i) != new_idx]
            hit = [(int(i), float(p)) for i, p in w.ens.topk
                   if int(i) == new_idx]
            if hit:
                w.ens.topk = hit + rest
        self.chips = [dict(c) for c in chips]
        if self.log is not None:
            self.log.event("ui_edit", n_chips=len(chips))

    def clear(self) -> None:
        self.words.clear()
        self.chips.clear()
        if self.log is not None:
            self.log.event("clear")
        self.cleared.emit()


class OrchestratorThread(threading.Thread):
    """Ticks the orchestrator at 50 Hz; flushes the buffer at end of run."""

    def __init__(self, orch: Orchestrator, state: PipelineState) -> None:
        super().__init__(name="orchestrator", daemon=True)
        self.orch = orch
        self.state = state
        self.stop_event = threading.Event()

    def stop(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        while not self.stop_event.is_set():
            self.orch.step(self.state.last_t)
            self.stop_event.wait(0.02)
        # end-of-run: mirror the runner's final flush of the buffer
        self.orch.step(self.state.last_t)
        self.orch.flush()


# ------------------------------------------------------------ LLM + TTS ----
class LlmTtsThread(threading.Thread):
    """Sentence jobs -> LLM correction (§7.5) -> TTS (§7.6) -> signals.

    Jobs snapshot their controls (llm on/off, tts order, auto-speak) at
    commit time.  On stop the queue is drained first so no committed
    sentence is lost.  Any exception is logged and shown as a status —
    this thread never dies on a bad job (§M4 fall-through).
    """

    def __init__(self, orch: Orchestrator, bridge: Bridge,
                 state: PipelineState, stats: RunStats, log: EventLog, *,
                 corrector: Any, tts: Any, labels: list[str],
                 use_candidates: bool = True) -> None:
        super().__init__(name="llm-tts", daemon=True)
        self.q_llm = orch.q_llm
        self.bridge = bridge
        self.state = state
        self.stats = stats
        self.log = log
        self.corrector = corrector
        self.tts = tts
        self.labels = labels
        self.use_candidates = bool(use_candidates)
        self.stop_event = threading.Event()

    def stop(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        from ..llm.prompt import build_user_message

        backends = {b.name: b for b in self.tts.backends}
        while not (self.stop_event.is_set() and self.q_llm.empty()):
            try:
                job = self.q_llm.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._handle(job, backends, build_user_message)
            except Exception as exc:        # §7.6/§M4: never crash the app
                self.log.event("llm_tts_error", n=job.get("n"),
                               error=f"{type(exc).__name__}: {exc}")
                self.bridge.llm_status.emit(f"error: {type(exc).__name__}")
                self.bridge.tts_status.emit("skipped")
                self.bridge.sentence_ready.emit(
                    {"n": job.get("n"), "chosen": [], "sentence": "",
                     "source": "error", "timings": {}, "audio": None,
                     "auto": False})

    def _handle(self, job: dict[str, Any], backends: dict[str, Any],
                build_user_message: Any) -> None:
        import time as _time

        from ..llm.rule_fallback import rule_correct

        words: list[WordEvent] = job["words"]
        self.state.llm_busy += 1
        try:
            self.bridge.llm_status.emit("running ...")
            t0 = _time.perf_counter()
            if job["llm"]:
                chosen, sentence, source = self.corrector.correct(
                    words, self.labels)
            else:
                chosen, sentence = rule_correct(words, self.labels)
                source = "rule(off)"
            llm_ms = (_time.perf_counter() - t0) * 1000.0
            self.stats.add_lat("llm_ms", llm_ms)
            self.stats.inc("llm_jobs")
            try:
                request, _cands = build_user_message(
                    words, self.labels, self.use_candidates)
            except Exception:
                request = ""
            self.log.event("llm", n=job["n"], request=request,
                           sentence=sentence, source=source,
                           ms=round(llm_ms, 2))
            self.bridge.llm_status.emit(f"{source} {llm_ms:.0f} ms")

            timings: dict[str, float] = {"llm_wall_ms": round(llm_ms, 1),
                                         "tts_ms": 0.0,
                                         "commit_to_audio_ms": 0.0}
            audio: str | None = None
            order = [n for n in job["tts_order"] if n in backends]
            if sentence and order:
                self.bridge.tts_status.emit(
                    f"synthesising ({'+'.join(order)}) ...")
                self.tts.backends = [backends[n] for n in order]
                t1 = _time.perf_counter()
                audio = self.tts.speak(sentence)
                tts_ms = (_time.perf_counter() - t1) * 1000.0
                timings["tts_ms"] = round(tts_ms, 1)
                self.stats.add_lat("tts_ms", tts_ms)
                self.stats.inc("tts_ok" if audio else "tts_fail")
                nbytes = (Path(audio).stat().st_size
                          if audio and Path(audio).exists() else 0)
                self.log.event("tts", n=job["n"],
                               backend=self.tts.last_backend,
                               ms=round(tts_ms, 2), audio=audio, bytes=nbytes)
                self.bridge.tts_status.emit(
                    f"{self.tts.last_backend or 'failed'} {tts_ms:.0f} ms")
            elif not sentence:
                self.bridge.tts_status.emit("skipped (no sentence)")
            else:
                self.bridge.tts_status.emit("off")
                self.stats.inc("tts_off")
            timings["commit_to_audio_ms"] = round(llm_ms + timings["tts_ms"], 1)
            self.bridge.sentence_ready.emit(
                {"n": job["n"], "chosen": chosen, "sentence": sentence,
                 "source": source, "timings": timings, "audio": audio,
                 "auto": bool(job["auto"])})
        finally:
            self.state.llm_busy = max(0, self.state.llm_busy - 1)


# ------------------------------------------------------------------- UI -----
class MainWindow(QWidget):
    """Plan §7.7 layout: video | model A/B panels | chips + sentence.

    Composition root: owns the bridge, threads, orchestrator and the audio
    player (created on the UI thread, per Qt rules).  All widget mutations
    happen on the UI thread.
    """

    def __init__(self, cfg: dict[str, Any], *, labels: list[str],
                 recognizer: Any, corrector: Any, tts: Any,
                 stats: RunStats, log: EventLog,
                 kind: str = "webcam", video: list[str] | None = None,
                 loop: bool = False, loop_gap_s: float = 0.0,
                 soak_s: float | None = None,
                 auto_speak: bool = False, no_play: bool = False,
                 llm_on: bool = True, tts_mode: str = "both",
                 tag: str = "ui", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self.labels = labels
        self.recognizer = recognizer
        self.corrector = corrector
        self.tts = tts
        self.stats = stats
        self.log = log
        self.kind = kind
        self.video = list(video) if video else None   # clips cycled at EOF
        self.loop = bool(loop)
        self.loop_gap_s = max(0.0, float(loop_gap_s))
        self.soak_s = soak_s
        self.no_play = bool(no_play)
        self.tag = tag
        self.last_audio: str | None = None

        self.bridge = Bridge()
        self.state = PipelineState()
        self.orch = Orchestrator(cfg, labels, self._in_flight, log=log)
        self.orch.llm_enabled = bool(llm_on)
        self.orch.auto_speak = bool(auto_speak)
        self.orch.tts_order = self._order_for(tts_mode)

        self.capture: CaptureThread | None = None
        self.landmark: LandmarkThread | None = None
        self.infer: InferenceThread | None = None
        self.orch_thread: OrchestratorThread | None = None
        self.llm_thread: LlmTtsThread | None = None
        self.q_frames: DropOldestQueue | None = None
        self.q_seg: DropOldestQueue | None = None
        self._running = False
        self._stopping = False
        self._stop_lock = threading.Lock()
        self._t_start = 0.0
        self._quit_after_stop = False

        from ..tts.player import AudioPlayer
        self.player = AudioPlayer()          # UI thread owns the player (§7.6)

        self._build_ui()
        # set checked states before wiring so no control signal fires early
        self.sentence.auto.setChecked(bool(auto_speak))
        self._wire()
        self._last_tick = time.monotonic()
        self._prev_cap = 0
        self._prev_proc = 0
        self._prev_time = self._last_tick
        self._last_stats_log = self._last_tick
        self._state_shown = ""
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._tick_stats)
        self._timer.start()

    # ------------------------------------------------------------- layout --
    def _build_ui(self) -> None:
        self.setWindowTitle("BDSL real-time demo")
        self.resize(1280, 720)

        # top bar (§7.7): inputs, start/stop/clear, vocab, mode, LLM, TTS
        self.btn_webcam = QPushButton("Webcam")
        self.btn_video = QPushButton("Open video")
        self.btn_start = QPushButton("Start")
        self.btn_clear = QPushButton("Clear")
        self.combo_vocab = QComboBox()
        self.combo_vocab.addItems(["all", "demo38"])
        self.combo_vocab.setCurrentText(
            str(get_cfg(self.cfg, "words.vocab_preset", "all")))
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["gated", "sliding"])
        self.combo_mode.setCurrentText(
            str(get_cfg(self.cfg, "segmenter.mode", "gated")))
        self.chk_llm = QCheckBox("LLM")
        self.chk_llm.setChecked(self.orch.llm_enabled)
        self.combo_tts = QComboBox()
        self.combo_tts.addItems(["gtts+mms", "gtts", "mms", "off"])
        self.combo_tts.setCurrentText(self._tts_label(self.orch.tts_order))
        self.status = QLabel("ready")
        top = QHBoxLayout()
        for w in (self.btn_webcam, self.btn_video, self.btn_start,
                  self.btn_clear, QLabel("vocab:"), self.combo_vocab,
                  QLabel("segmenter:"), self.combo_mode, self.chk_llm,
                  QLabel("tts:"), self.combo_tts):
            top.addWidget(w)
        top.addStretch(1)
        top.addWidget(self.status)

        # left: video + overlay + FPS + state badge
        self._device_text = ""          # last camera identity (status updates)
        self.video_panel = VideoPanel()
        # centre: model A / model B panels side by side
        name_a = str(get_cfg(self.cfg, "models.a.name", "gcn_joint"))
        name_b = str(get_cfg(self.cfg, "models.b.name", "gcn_fused"))
        self.panel_a = ModelPanel(f"Model A — {name_a}")
        self.panel_b = ModelPanel(f"Model B — {name_b}")
        centre = QHBoxLayout()
        centre.addWidget(self.panel_a, 1)
        centre.addWidget(self.panel_b, 1)
        # right: word chips + Commit + sentence + Speak/auto-speak + statuses
        self.chips = WordChips()
        self.sentence = SentencePanel()
        right = QVBoxLayout()
        right.addWidget(QLabel("Words"))
        right.addWidget(self.chips, 1)
        right.addWidget(self.sentence, 1)

        mid = QHBoxLayout()
        mid.addWidget(self.video_panel, 3)
        mid.addLayout(centre, 3)
        mid.addLayout(right, 2)

        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addLayout(mid)

    # --------------------------------------------------------------- wire --
    @staticmethod
    def _tts_label(order: tuple[str, ...]) -> str:
        if order == ("gtts", "mms"):
            return "gtts+mms"
        if not order:
            return "off"
        return order[0]

    @staticmethod
    def _order_for(mode: str) -> tuple[str, ...]:
        return {"both": ("gtts", "mms"), "gtts": ("gtts",),
                "mms": ("mms",), "off": ()}.get(mode, ("gtts", "mms"))

    def _in_flight(self) -> bool:
        lm = self.landmark
        return bool(lm is not None
                    and getattr(lm.segmenter, "in_flight", False))

    def _wire(self) -> None:
        b = self.bridge
        b.frame_ready.connect(self._on_frame)
        b.segment_done.connect(self._on_segment)
        b.word_added.connect(self.chips.add_word)
        b.job_ready.connect(self._on_job)
        b.sentence_ready.connect(self._on_sentence)
        b.llm_status.connect(self.sentence.set_llm_status)
        b.tts_status.connect(self.sentence.set_tts_status)
        b.cleared.connect(self.chips.clear)
        b.notice.connect(self.status.setText)
        b.source_info.connect(self._on_source_info)
        b.run_stopped.connect(self._on_run_stopped)

        self.chips.edited.connect(
            lambda new: self.orch.q_ctrl.put(("chips", new)))
        self.sentence.commit_requested.connect(
            lambda: self.orch.q_ctrl.put(("commit", None)))
        self.sentence.speak_requested.connect(self._on_speak)
        self.sentence.auto.toggled.connect(
            lambda on: self.orch.q_ctrl.put(("auto", bool(on))))
        self.btn_webcam.clicked.connect(
            lambda: self._select_input("webcam", None))
        self.btn_video.clicked.connect(self._open_video)
        self.btn_start.clicked.connect(self._on_start_stop)
        self.btn_clear.clicked.connect(
            lambda: self.orch.q_ctrl.put(("clear", None)))
        self.combo_vocab.currentTextChanged.connect(self._on_vocab)
        self.combo_mode.currentTextChanged.connect(self._on_mode)
        self.chk_llm.toggled.connect(
            lambda on: self.orch.q_ctrl.put(("llm", bool(on))))
        self.combo_tts.currentTextChanged.connect(self._on_tts)

    # ---------------------------------------------------------- slots ------
    def _on_frame(self, arr: Any) -> None:
        self.video_panel.show_frame(arr)
        self.bridge.frame_pending = False

    def _on_source_info(self, text: str, ok: bool) -> None:
        """Camera identity or open failure, reported by the capture thread.

        The camera itself is opened inside ``CaptureThread.run`` (via
        ``source_factory``), so this slot only ever paints a label on the UI
        thread and never waits for the device.
        """
        if ok:
            self._device_text = text
            self.video_panel.set_device(f"{text} | connected")
        else:
            self._device_text = ""
            self.video_panel.set_device(text, ok=False)

    def _on_segment(self, payload: dict[str, Any]) -> None:
        a, b = payload["a"], payload["b"]
        self.panel_a.update_out(a, self.labels)
        self.panel_b.update_out(b, self.labels)
        a_top = int(a.topk[0][0]) if a.topk else None
        b_top = int(b.topk[0][0]) if b.topk else None
        self.panel_a.set_agreement(b_top)
        self.panel_b.set_agreement(a_top)

    def _on_job(self, job: dict[str, Any]) -> None:
        self.sentence.set_words(job["raw"])

    def _on_sentence(self, payload: dict[str, Any]) -> None:
        sentence = payload.get("sentence") or "(no sentence)"
        self.sentence.set_sentence(payload.get("chosen") or [], sentence,
                                   payload.get("source") or "-",
                                   payload.get("timings") or {})
        self.last_audio = payload.get("audio")
        if payload.get("auto") and self.last_audio and not self.no_play:
            self.player.play(self.last_audio)

    def _on_speak(self) -> None:
        if self.no_play:
            self.sentence.set_tts_status("playback disabled (--no-play)")
        elif self.last_audio:
            ok = self.player.play(self.last_audio)
            self.sentence.set_tts_status(
                "playing" if ok else (self.player.error or "unavailable"))
        else:
            self.sentence.set_tts_status("no audio yet")

    def _select_input(self, kind: str, video: list[str] | None) -> None:
        if self._running:
            self.status.setText("Stop before switching input.")
            return
        self.kind = kind
        self.video = list(video) if video else None
        shown = (video[0] if video and len(video) == 1
                 else f"{len(video or [])} clips" if video else "webcam")
        self.status.setText(f"input: {shown} (applies on Start)")

    def _open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open video", "", "Video files (*.mp4 *.avi *.mov *.mkv)")
        if path:
            self._select_input("video", [path])

    def _on_vocab(self, preset: str) -> None:
        if preset == str(get_cfg(self.cfg, "words.vocab_preset", "all")):
            return
        if self.infer is not None and self._running:
            self.infer.q_ctrl.put(("vocab", preset))
        else:
            self.cfg.setdefault("words", {})["vocab_preset"] = preset

    def _on_mode(self, mode: str) -> None:
        if mode == str(get_cfg(self.cfg, "segmenter.mode", "gated")):
            return
        if self.landmark is not None and self._running:
            self.landmark.q_ctrl.put(("segmenter", mode))
        else:
            self.cfg.setdefault("segmenter", {})["mode"] = mode

    def _on_tts(self, label: str) -> None:
        self.orch.q_ctrl.put(("tts", self._order_for(label)))

    # ------------------------------------------------------- start / stop --
    def start_run(self) -> bool:
        if self._running or self._stopping:
            return False
        self._running = True
        self._quit_after_stop = False
        self._t_start = time.monotonic()
        self.q_frames = DropOldestQueue(2)          # §4.2: maxsize 2
        self.q_seg = DropOldestQueue(16)
        pacer = FramePacer(float(get_cfg(self.cfg, "source.target_fps", 30)),
                           enabled=(self.kind == "video"))
        # cycle through the clip list so a soak run sees varied input;
        # the idle gap between laps replaces a manual flush (§7.4 idle
        # commit fires during the gap exactly like a signer's pause)
        clips = list(self.video) if self.video else [None]
        self._clip_i = 0

        def factory():
            path = clips[self._clip_i % len(clips)]
            self._clip_i += 1
            return open_source(self.cfg, self.kind, path)

        self.capture = CaptureThread(factory, self.q_frames, pacer,
                                     loop=self.loop,
                                     gap_s=self.loop_gap_s,
                                     # gapless loop: flush at each lap end so
                                     # the buffer cannot grow without bound;
                                     # with a gap the §7.4 idle commit fires
                                     # during the gap instead (measured M5)
                                     on_restart=(None if self.loop_gap_s > 0
                                                 else self._flush_buffer),
                                     bridge=self.bridge)
        from ..segment import build_segmenter
        self.landmark = LandmarkThread(
            self.q_frames, self.q_seg, self.bridge, self.state, self.cfg,
            self.stats, self.log, segmenter=build_segmenter(self.cfg),
            mirror_display=(self.kind == "webcam"
                            and bool(get_cfg(self.cfg,
                                             "source.mirror_preview", True))))
        self.infer = InferenceThread(
            self.q_seg, self.orch.q_words, self.bridge, self.state,
            self.stats, self.log, recognizer=self.recognizer,
            word_filter=self._build_word_filter(), cfg=self.cfg,
            labels=self.labels)
        self.orch_thread = OrchestratorThread(self.orch, self.state)
        self.llm_thread = LlmTtsThread(
            self.orch, self.bridge, self.state, self.stats, self.log,
            corrector=self.corrector, tts=self.tts, labels=self.labels,
            use_candidates=bool(get_cfg(self.cfg, "llm.use_candidates", True)))
        # log before the threads start so a logging failure cannot leave
        # a half-started pipeline behind
        self.log.event("run_start", input_kind=self.kind, video=self.video,
                       loop=self.loop, loop_gap_s=self.loop_gap_s,
                       soak_s=self.soak_s,
                       mode=str(get_cfg(self.cfg, "segmenter.mode")),
                       vocab=str(get_cfg(self.cfg, "words.vocab_preset")))
        for th in (self.capture, self.landmark, self.infer,
                   self.orch_thread, self.llm_thread):
            th.start()
        self._prev_cap = 0
        self._prev_proc = 0
        self._prev_time = time.monotonic()
        self.btn_start.setText("Stop")
        self.status.setText("running")
        self.video_panel.set_device("source: connecting ...")
        return True

    def _build_word_filter(self) -> Any:
        from ..postproc.words import VocabWordFilter
        return VocabWordFilter.from_config(self.cfg)

    def _flush_buffer(self) -> None:
        """Commit the current sentence at a lap boundary (gapless loop)."""
        self.orch.q_ctrl.put(("flush", None))

    def _on_start_stop(self) -> None:
        if self._running:
            self.request_stop()
        else:
            self.start_run()

    def request_stop(self) -> None:
        """Stop in the background so the UI thread never blocks (§4.2)."""
        if not self._running or self._stopping:
            return
        self._stopping = True
        self.btn_start.setEnabled(False)
        self.status.setText("stopping ...")
        threading.Thread(target=self._stop_blocking, name="stop",
                         daemon=True).start()

    def _stop_blocking(self) -> None:
        with self._stop_lock:
            if not self._running and not self._stopping:
                return
            # producers first, then the chain: the orchestrator flushes its
            # buffer and the LLM+TTS worker drains the queue before exiting
            for attr in ("capture", "landmark", "infer"):
                th = getattr(self, attr, None)
                if th is not None:
                    th.stop()
                    th.join(timeout=15)
            if self.orch_thread is not None:
                self.orch_thread.stop()
                self.orch_thread.join(timeout=15)
            if self.llm_thread is not None:
                self.llm_thread.stop()
                self.llm_thread.join(timeout=30)
            if self.q_frames is not None:
                self.stats.set_count("frame_drops", self.q_frames.dropped)
                self.stats.set_count("frames_captured", self.capture.frames
                                     if self.capture else 0)
                self.stats.set_count("frames_processed", self.landmark.proc_frames
                                     if self.landmark else 0)
            if self.q_seg is not None:
                self.stats.set_count("segment_queue_drops", self.q_seg.dropped)
            self.stats.set_count("commits", self.orch.n_commits)
            self.stats.set_count("ui_buffer_words_left", len(self.orch.words))
            self.log.event("run_end", commits=self.orch.n_commits,
                           frames=self.capture.frames if self.capture else 0)
            self._running = False
            self._stopping = False
        self._write_summary()
        self.bridge.run_stopped.emit()

    def _on_run_stopped(self) -> None:
        self.btn_start.setEnabled(True)
        self.btn_start.setText("Start")
        self.status.setText("stopped")
        if self._device_text:
            self.video_panel.set_device(f"{self._device_text} | stopped")
        self.video_panel.set_state("IDLE")
        self._state_shown = "IDLE"
        if self._quit_after_stop:
            QApplication.quit()

    def _write_summary(self) -> None:
        import json
        summary = self.stats.summary()
        summary["run"] = {"kind": self.kind, "video": self.video,
                          "tag": self.tag,
                          "soak_target_s": self.soak_s,
                          "loop_gap_s": self.loop_gap_s,
                          "elapsed_s": round(time.monotonic() - self._t_start, 1)
                          if self._t_start else None}
        try:
            (self.log.dir / "summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False),
                encoding="utf-8")
        except OSError:
            return
        # ASCII-only console report (cp1252, DEMO-013 precedent)
        lat = summary["latency_ms"]
        print(f"--- run summary ({self.log.dir.name}) ---")
        for stage in ("landmark_ms", "infer_ms", "llm_ms", "tts_ms"):
            s = lat[stage]
            if s["n"]:
                print(f"{stage:12s} n={s['n']:6d} p50={s['p50']:8.2f} "
                      f"p95={s['p95']:8.2f} max={s['max']:8.2f}")
        print(f"ui_max_gap_ms={summary['ui_max_gap_ms']}  "
              f"frame_gap_max_ms={summary['frame_gap_max_ms']}  "
              f"peak_rss_mb={summary['peak_rss_mb']}")
        print(f"counts={json.dumps(summary['counts'], sort_keys=True)}")

    # ------------------------------------------------------------ stats ----
    def _tick_stats(self) -> None:
        now = time.monotonic()
        gap_ms = (now - self._last_tick) * 1000.0
        self._last_tick = now
        if self._running:
            self.stats.set_max("ui_gap", gap_ms)
            if gap_ms > 1500:
                self.log.event("ui_stall", gap_ms=round(gap_ms, 1))
            elif gap_ms > 200:
                # keep the large-gap distribution, not just the max (§M5 gate)
                self.log.event("ui_gap", gap_ms=round(gap_ms, 1))
        if not self._running:
            return
        dt = now - self._prev_time
        if dt > 0:
            cap = self.capture.frames if self.capture else 0
            proc = self.landmark.proc_frames if self.landmark else 0
            cf = (cap - self._prev_cap) / dt
            pf = (proc - self._prev_proc) / dt
            self._prev_cap, self._prev_proc, self._prev_time = cap, proc, now
            self.video_panel.set_fps(f"cap {cf:.1f} | proc {pf:.1f}")
            if now - self._last_stats_log >= 5.0:
                self._last_stats_log = now
                rss = self.stats.sample_rss()
                self.log.event(
                    "stats", cap_fps=round(cf, 2), proc_fps=round(pf, 2),
                    rss_mb=round(rss, 1),
                    q_frames=self.q_frames.qsize() if self.q_frames else 0,
                    q_seg=self.q_seg.qsize() if self.q_seg else 0,
                    q_words=self.orch.q_words.qsize(),
                    frame_drops=self.q_frames.dropped if self.q_frames else 0,
                    state=self._current_state())
        # state badge (§7.7)
        st = self._current_state()
        if st != self._state_shown:
            self._state_shown = st
            self.video_panel.set_state(st)
        # soak gate: stop after N seconds, then quit
        if (self.soak_s and self._running
                and now - self._t_start >= float(self.soak_s)):
            self._quit_after_stop = True
            self.request_stop()

    def _current_state(self) -> str:
        busy = (self.state.infer_busy > 0 or self.state.llm_busy > 0
                or not self.orch.q_words.empty()
                or not self.orch.q_llm.empty()
                or (self.q_seg is not None and not self.q_seg.empty()))
        if busy:
            return "PROCESSING"
        if self._in_flight():
            return "SIGNING"
        return "IDLE"

    # ----------------------------------------------------------- close -----
    def shutdown(self) -> None:
        """Idempotent final teardown (called from main after app.exec)."""
        self._stop_blocking()
        try:
            self.player.stop()
        except Exception:
            pass
        self.log.close()

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt naming
        self._stop_blocking()
        super().closeEvent(event)


# ------------------------------------------------------------------ main ----
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bdsl_app.ui.main_window",
        description="BDSL real-time demo UI (plan 7.7 / milestone M5)")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--video", nargs="+", default=None,
                     help="video file input(s); cycled in order when looping")
    src.add_argument("--webcam", action="store_true",
                     help="webcam input (default)")
    p.add_argument("--loop", action="store_true",
                   help="restart the video input at EOF (soak input)")
    p.add_argument("--loop-gap-s", type=float, default=0.0,
                   help="black idle seconds inserted between laps so the "
                        "idle-commit path fires during a soak run")
    p.add_argument("--soak-s", type=float, default=None,
                   help="auto-start and stop after N seconds (gate run)")
    p.add_argument("--auto-start", action="store_true")
    p.add_argument("--auto-speak", action="store_true",
                   help="synthesise + play every committed sentence")
    p.add_argument("--no-play", action="store_true",
                   help="synthesise but never play audio (soak/offscreen)")
    p.add_argument("--llm-off", action="store_true",
                   help="force the rule fallback (no providers)")
    p.add_argument("--tts", choices=["both", "gtts", "mms", "off"],
                   default="both", help="TTS backend order")
    p.add_argument("--mode", choices=["gated", "sliding"], default=None)
    p.add_argument("--vocab", choices=["all", "demo38"], default=None)
    p.add_argument("--tag", default="ui", help="EventLog run tag")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.video:
        missing = [p for p in args.video if not Path(p).exists()]
        if missing:
            print(f"error: video not found: {missing[0]}", file=sys.stderr)
            return 2

    cfg = load_config()
    if args.mode:
        cfg.setdefault("segmenter", {})["mode"] = args.mode
    if args.vocab:
        cfg.setdefault("words", {})["vocab_preset"] = args.vocab

    from ..cli import ascii_safe, load_labels
    from ..llm import build_corrector
    from ..models.ensemble import build_recognizer
    from ..tts import build_tts

    log = EventLog(tag=args.tag, cfg=cfg)
    stats = RunStats()
    print(f"run log: {ascii_safe(str(log.dir))}")

    labels = load_labels(key="bangla")
    print("loading models ...")
    recognizer = build_recognizer(cfg)          # heavy: before the UI shows
    corrector = build_corrector(cfg)
    tts = build_tts(cfg)

    # §7.6: warm the offline MMS model once at start-up (worker thread)
    def _preload() -> None:
        t0 = time.perf_counter()
        ok = tts.preload()
        log.event("tts_preload", ok=bool(ok),
                  ms=round((time.perf_counter() - t0) * 1000.0, 1))

    threading.Thread(target=_preload, name="tts-preload", daemon=True).start()

    app = QApplication([])
    win = MainWindow(
        cfg, labels=labels, recognizer=recognizer, corrector=corrector,
        tts=tts, stats=stats, log=log,
        kind="video" if args.video else "webcam", video=args.video,
        loop=args.loop or bool(args.soak_s), loop_gap_s=args.loop_gap_s,
        soak_s=args.soak_s,
        auto_speak=args.auto_speak, no_play=args.no_play,
        llm_on=not args.llm_off, tts_mode=args.tts, tag=args.tag)
    win.show()
    if args.auto_start or args.soak_s:
        win.start_run()
    rc = app.exec()
    win.shutdown()
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
