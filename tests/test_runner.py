"""Unit tests for pipeline/runner.py (plan §M3 step 2)."""

from __future__ import annotations

import numpy as np

from bdsl_app.models.ensemble import model_out
from bdsl_app.pipeline.runner import PipelineRunner, RunResult
from bdsl_app.postproc.words import VocabWordFilter
from bdsl_app.segment.gate import GatedSegmenter
from bdsl_app.types import FrameLM, ModelOut, Segment

DT = 1.0 / 30.0
N_CLASSES = 550
FAVOR = 7


def make_frames(schedule: list[tuple[float, float | None]]) -> list[FrameLM]:
    """[(duration_s, wrist_y or None)] -> FrameLM timeline (not moving)."""
    frames: list[FrameLM] = []
    t = 0.0
    for dur, y in schedule:
        for _ in range(max(1, int(round(dur / DT)))):
            vec = np.zeros(144, dtype=np.float32)
            if y is not None:
                vec[1] = vec[64] = y
            frames.append(FrameLM(t=t, vec=vec, hands=(True, True)))
            t += DT
    return frames


class FakeSource:
    """Yields the frames' own timestamps, then EOF."""

    def __init__(self, frames: list[FrameLM]) -> None:
        self._frames = frames
        self._i = 0

    def read(self):
        if self._i >= len(self._frames):
            return False, None, 0.0
        f = self._frames[self._i]
        self._i += 1
        return True, np.zeros((8, 8, 3), dtype=np.uint8), f.t


class FakeExtractor:
    """Returns the scripted FrameLM for each frame it is handed."""

    def __init__(self, frames: list[FrameLM]) -> None:
        self._frames = frames
        self._i = 0

    def process(self, frame, t) -> FrameLM:
        f = self._frames[self._i]
        self._i += 1
        assert abs(f.t - t) < 1e-9          # source and script must agree
        return f


class FakeRecognizer:
    """Always predicts class FAVOR with high confidence."""

    def predict(self, seg: Segment) -> tuple[ModelOut, ModelOut, ModelOut]:
        p = np.full(N_CLASSES, 0.1 / (N_CLASSES - 1), dtype=np.float32)
        p[FAVOR] = 0.9
        return (model_out("gcn_joint", p, ms=1.0),
                model_out("gcn_fused", p, ms=1.0),
                model_out("ensemble", p, ms=2.0))


def build_runner(frames: list[FrameLM], commit_idle_s: float = 2.0,
                 dedupe_s: float = 1.0) -> PipelineRunner:
    cfg = {"words": {"commit_idle_s": commit_idle_s}}
    return PipelineRunner(
        cfg,
        extractor=FakeExtractor(frames),
        segmenter=GatedSegmenter(),
        recognizer=FakeRecognizer(),
        word_filter=VocabWordFilter(tau=0.35, margin=0.10, dedupe_s=dedupe_s),
    )


def test_two_signs_two_words_two_sentences():
    # sign | long idle (>= commit_idle_s) | sign -> two committed sentences
    frames = make_frames([(0.5, 1.2), (1.0, 0.4), (3.0, 1.2), (1.0, 0.4),
                          (1.0, 1.2)])
    runner = build_runner(frames)
    res = runner.run_source(FakeSource(frames), name="fake")
    assert res.n_frames == len(frames)
    assert len(res.segments) == 2
    assert len(res.words) == 2
    assert all(w.status == "accepted" for w in res.words)
    assert len(res.sentences) == 2
    assert [len(s) for s in res.sentences] == [1, 1]
    assert res.word_sequence() == [str(FAVOR), str(FAVOR)]
    # segment boundaries carry the pads (gated path)
    assert res.segments[0].t_start < 0.5 < res.segments[0].t_end
    assert res.stream_s > 0 and res.wall_s > 0


def test_short_gap_keeps_one_sentence():
    frames = make_frames([(0.5, 1.2), (1.0, 0.4), (1.0, 1.2), (1.0, 0.4),
                          (1.0, 1.2)])
    runner = build_runner(frames, commit_idle_s=2.0)
    res = runner.run_source(FakeSource(frames), name="fake")
    assert len(res.words) == 2
    assert len(res.sentences) == 1            # gap 1.0 s < commit_idle_s


def test_dedupe_drops_immediate_repeat():
    # Two signs separated by 1.0 s of idle: long enough for the gate to close
    # (off_hold 0.5 s) but both words start within the widened dedupe_s=3.0
    # of each other and repeat the same top-1 -> the second is dropped.
    # (With the default dedupe_s=1.0 the pads alone keep the two gated
    # segments' word starts >= 1.0 s apart; that boundary lives in test_words.)
    frames = make_frames([(0.5, 1.2), (1.0, 0.4), (1.0, 1.2), (1.0, 0.4),
                          (2.0, 1.2)])
    runner = build_runner(frames, dedupe_s=3.0)
    res = runner.run_source(FakeSource(frames), name="fake")
    assert len(res.segments) == 2
    assert len(res.words) == 1                # immediate repeat suppressed
    assert len(res.sentences) == 1


def test_no_segments_yields_empty_result():
    frames = make_frames([(2.0, 1.2)])        # hands resting the whole time
    runner = build_runner(frames)
    res = runner.run_source(FakeSource(frames), name="fake")
    assert res.segments == [] and res.words == []
    assert res.sentences == []


def test_run_result_defaults():
    res = RunResult(source="x", n_frames=0, stream_s=0.0, wall_s=0.0)
    assert res.word_sequence() == []
