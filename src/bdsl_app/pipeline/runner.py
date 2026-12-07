"""Headless pipeline runner — plan §M3 step 2 (milestone M3).

Wires the plan §5 components into one loop::

    source -> Extractor.process -> Segmenter.push -> Recognizer.predict
           -> WordFilter.decide -> sentence buffer (idle commit, §7.4)

Sentence commit: when stream time runs ``words.commit_idle_s`` past the last
word's end, the buffer is committed as one sentence (a later word starts the
next one).  The final buffer is committed at end of stream.  LLM correction
and TTS are M4 (plan §M4); the runner only assembles the word sequence.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from ..config import get_cfg
from ..types import Extractor, ModelOut, Recognizer, Segment, Segmenter, WordEvent, WordFilter
from ..segment import build_segmenter


@dataclass
class SegmentRecord:
    """One recognised segment: model outputs + the word decision (if kept)."""

    t_start: float
    t_end: float
    a: ModelOut
    b: ModelOut
    ens: ModelOut
    word: WordEvent | None


@dataclass
class RunResult:
    """Everything one source produced (plan §7.8 logs are built from this)."""

    source: str
    n_frames: int
    stream_s: float
    wall_s: float
    segments: list[SegmentRecord] = field(default_factory=list)
    words: list[WordEvent] = field(default_factory=list)
    sentences: list[list[WordEvent]] = field(default_factory=list)

    def word_sequence(self) -> list[str]:
        """Ensemble top-1 romanised indices for every kept word, in order."""
        return [str(w.idx) for w in self.words]


class PipelineRunner:
    """Run one source through the M3 pipeline (plan §5 components).

    Components are injected in tests; by default the runner builds them from
    ``configs/app.yaml`` and owns the extractor's lifetime (``close()``).
    """

    def __init__(self, cfg: dict[str, Any], *,
                 extractor: Extractor | None = None,
                 segmenter: Segmenter | None = None,
                 recognizer: Recognizer | None = None,
                 word_filter: WordFilter | None = None) -> None:
        self.cfg = cfg
        self._owns_extractor = extractor is None
        self.extractor = extractor if extractor is not None else self._default_extractor()
        self.segmenter = segmenter if segmenter is not None else build_segmenter(cfg)
        if recognizer is None:
            from ..models.ensemble import build_recognizer
            recognizer = build_recognizer(cfg)
        self.recognizer = recognizer
        if word_filter is None:
            from ..postproc.words import VocabWordFilter
            word_filter = VocabWordFilter.from_config(cfg)
        self.word_filter = word_filter
        self.commit_idle_s = float(get_cfg(cfg, "words.commit_idle_s", 2.0))

    @staticmethod
    def _default_extractor() -> Extractor:
        from ..landmarks.extractor import HolisticExtractor
        return HolisticExtractor()

    # ------------------------------------------------------------------ runs --
    def run_video(self, path: str) -> RunResult:
        """Run one video file (deterministic ``t = frame_idx / fps``)."""
        from ..io.source import VideoFileSource

        with VideoFileSource(path) as src:
            return self.run_source(src, name=str(path))

    def run_source(self, source: Any, name: str = "<source>") -> RunResult:
        """Feed every frame of ``source`` through extract -> segment -> decide."""
        res = RunResult(source=name, n_frames=0, stream_s=0.0, wall_s=0.0)
        t_wall = time.perf_counter()
        committed = 0
        last_t = 0.0
        while True:
            ok, frame, t = source.read()
            if not ok:
                break
            res.n_frames += 1
            last_t = t
            f = self.extractor.process(frame, t)
            for seg in self.segmenter.push(f):
                self._consume(seg, res)
            # §7.4: commit only when the stream has been idle past
            # commit_idle_s *and* no segment is still in flight (DEMO-011).
            if (len(res.words) > committed
                    and not getattr(self.segmenter, "in_flight", False)
                    and t - res.words[-1].t_end >= self.commit_idle_s):
                res.sentences.append(res.words[committed:])
                committed = len(res.words)
        for seg in self.segmenter.flush():
            self._consume(seg, res)
        if len(res.words) > committed:
            res.sentences.append(res.words[committed:])
        res.stream_s = float(last_t)
        res.wall_s = time.perf_counter() - t_wall
        return res

    def _consume(self, seg: Segment, res: RunResult) -> None:
        a, b, ens = self.recognizer.predict(seg)
        ev = self.word_filter.decide(seg.t_start, seg.t_end, a, b, ens)
        res.segments.append(SegmentRecord(t_start=seg.t_start, t_end=seg.t_end,
                                          a=a, b=b, ens=ens, word=ev))
        if ev is not None:
            res.words.append(ev)

    def close(self) -> None:
        """Close the extractor if this runner created it (tests inject their own)."""
        if self._owns_extractor:
            close = getattr(self.extractor, "close", None)
            if callable(close):
                close()

    def __enter__(self) -> "PipelineRunner":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
