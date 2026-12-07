"""Unit tests for eval/segmenter_eval.py (plan §M3 step 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bdsl_app.eval import segmenter_eval as se
from bdsl_app.types import FrameLM


# ------------------------------------------------------------------- iou ----
def test_iou_basic_cases():
    assert se.iou(0.0, 1.0, 0.0, 1.0) == 1.0
    assert se.iou(0.0, 1.0, 2.0, 3.0) == 0.0
    assert abs(se.iou(0.0, 2.0, 1.0, 3.0) - 1 / 3) < 1e-9
    assert se.iou(0.0, 0.0, 0.0, 0.0) == 0.0          # degenerate union


# -------------------------------------------------------------- matching ----
def test_match_segments_greedy_unique():
    spans = [{"t0": 0.0, "t1": 10.0}, {"t0": 20.0, "t1": 30.0}]
    dets = [(0.0, 10.0),      # perfect vs span 0
            (5.0, 15.0)]      # 0.33 vs span 0 only
    matches, spurious, missed = se.match_segments(dets, spans)
    assert matches == [(0, 0, 1.0)]
    assert spurious == [1] and missed == [1]


def test_match_segments_one_to_one_by_best_iou():
    spans = [{"t0": 0.0, "t1": 10.0}]
    dets = [(0.0, 10.0),      # IoU 1.0 -> wins the span
            (0.0, 8.0),       # IoU 0.8 -> arrives second, span taken
            (50.0, 60.0)]     # no overlap
    matches, spurious, missed = se.match_segments(dets, spans)
    assert [(d, s) for d, s, _ in matches] == [(0, 0)]
    assert spurious == [1, 2] and missed == []


def test_match_segments_below_threshold_is_unmatched():
    spans = [{"t0": 0.0, "t1": 10.0}]
    dets = [(0.0, 2.0)]       # IoU 0.2 < 0.3
    matches, spurious, missed = se.match_segments(dets, spans)
    assert matches == [] and spurious == [0] and missed == [0]


# ---------------------------------------------------------------- counts ----
def test_counts_arithmetic():
    c = se.Counts()
    c.add(spans=4, dets=6, matched=3, spurious=3)
    c.add(spans=2, dets=2, matched=2, spurious=0)
    assert (c.spans, c.dets, c.matched, c.spurious) == (6, 8, 5, 3)
    assert abs(c.recall - 5 / 6) < 1e-9
    assert abs(c.spurious_rate - 3 / 8) < 1e-9
    assert abs(c.precision - 5 / 8) < 1e-9
    d = c.as_dict()
    assert d["recall"] == 0.8333 and d["spurious_rate"] == 0.375


def test_counts_empty_is_zero():
    c = se.Counts()
    assert c.recall == 0.0 and c.spurious_rate == 0.0 and c.precision == 1.0


# ------------------------------------------------------------ idle frames ---
def test_make_idle_absent():
    out = se.make_idle(1.5, start_t=2.0, prev_vec=None, kind="absent")
    assert len(out) == 45                       # 1.5 s at 30 fps
    assert all(f.vec is None for f in out)
    assert all(f.hands == (False, False) for f in out)
    assert abs(out[0].t - 2.0) < 1e-9
    assert abs(out[-1].t - (2.0 + 44 / 30)) < 1e-9


def test_make_idle_rest_ramps_to_rest_pose():
    prev = np.full(144, 0.4, dtype=np.float32)   # signing-height hands
    out = se.make_idle(2.0, start_t=0.0, prev_vec=prev, kind="rest")
    assert len(out) == 60
    assert all(f.hands == (True, True) for f in out)
    # eased from the clip's last frame to y = 1.2 (no one-frame step)
    ys = [float(f.vec[1]) for f in out]
    assert ys[0] < 0.55                          # first ramp frame barely moved
    assert all(b >= a - 1e-6 for a, b in zip(ys, ys[1:]))   # monotone down
    assert abs(ys[-1] - se.REST_Y) < 1e-6        # ends at the rest pose
    assert abs(out[-1].t - 59 / 30) < 1e-9
    import pytest
    with pytest.raises(ValueError):
        se.make_idle(1.0, 0.0, None, "bogus")


# ---------------------------------------------------------------- stream ----
def _clip(uid: str, dur: float, n: int = 10) -> se.StreamClip:
    frames = [FrameLM(t=i * dur / n, vec=np.zeros(144, dtype=np.float32),
                      hands=(True, True)) for i in range(n)]
    return se.StreamClip(uid=uid, dataset="BdSLW60", label=7, duration_s=dur,
                         frames=frames, gt0=0.1, gt1=dur - 0.1)


def test_make_stream_offsets_and_spans():
    clips = [_clip("a", 2.0), _clip("b", 3.0)]
    st = se.make_stream(clips, gaps=[1.5], kind="absent")
    # spans: clip video spans, shifted by duration + gap
    assert st.spans[0]["t0"] == 0.0 and st.spans[0]["t1"] == 2.0
    assert st.spans[1]["t0"] == 3.5 and st.spans[1]["t1"] == 6.5
    assert st.spans[1]["uid"] == "b"
    # trim GT travels with the span (used by calibration/word labelling)
    assert st.spans[1]["gt0"] == 3.6 and st.spans[1]["gt1"] == 6.4
    # frames are absolutely timestamped; gap frames sit inside [2.0, 3.5)
    ts = [f.t for f in st.frames]
    assert ts == sorted(ts)
    gap = [f for f in st.frames if 2.0 <= f.t < 3.5]
    assert len(gap) == 45 and all(f.vec is None for f in gap)
    clip2 = [f for f in st.frames if f.t >= 3.5]
    assert len(clip2) == 10
    assert abs(clip2[0].t - 3.5) < 1e-9


def test_make_stream_rejects_bad_gap_count():
    import pytest
    with pytest.raises(ValueError):
        se.make_stream([_clip("a", 1.0), _clip("b", 1.0)], gaps=[], kind="absent")


# ------------------------------------------------------------ partition -----
def test_partition_streams_sizes_and_coverage():
    clips = [_clip(f"c{i}", 1.0) for i in range(11)]
    parts = se.partition_streams(clips, seed=5, idle="absent")
    assert parts, "need at least one stream"
    total = 0
    for st, mean_gap in parts:
        n_spans = len(st.spans)
        assert se.STREAM_CLIPS[0] <= n_spans <= se.STREAM_CLIPS[1]
        total += n_spans
        if n_spans > 1:
            assert se.GAP_S[0] <= mean_gap <= se.GAP_S[1]
    assert total >= 9           # at most 1 leftover clip (< 2 cannot stream)
    assert total <= 11


def test_partition_streams_deterministic_and_kind_independent():
    clips = [_clip(f"c{i}", 1.0) for i in range(10)]
    a = se.partition_streams(clips, seed=11, idle="absent")
    b = se.partition_streams(clips, seed=11, idle="absent")
    c = se.partition_streams(clips, seed=11, idle="rest")
    spans_a = [[(s["uid"], s["t0"], s["t1"]) for s in st.spans] for st, _ in a]
    spans_b = [[(s["uid"], s["t0"], s["t1"]) for s in st.spans] for st, _ in b]
    spans_c = [[(s["uid"], s["t0"], s["t1"]) for s in st.spans] for st, _ in c]
    assert spans_a == spans_b == spans_c      # same seed -> same layout+gaps
    assert [g for _, g in a] == [g for _, g in c]


# --------------------------------------------------------- frame cache ------
def test_frame_from_arrays_none_and_back():
    vec = np.full(144, np.nan, dtype=np.float32)
    f = se._frame_from_arrays(1.5, vec, np.array([False, False]))
    assert f.vec is None and f.t == 1.5 and f.hands == (False, False)
    vec2 = np.zeros(144, dtype=np.float32)
    f2 = se._frame_from_arrays(0.0, vec2, np.array([True, False]))
    assert f2.vec is not None and f2.vec.dtype == np.float32
    assert f2.hands == (True, False)


def test_trim_span_reads_saved_ground_truth(tmp_path):
    # 30 frames, motion rule (08_harmonize verbatim): static 0..9, a linear
    # ramp 10..24 (0.1/frame), static 25..29.  motion >= thr hits frames
    # 10..25 -> window [10-2, 25+1+2) = [8, 28).
    arr = np.zeros((30, 144), dtype=np.float32)
    for i in range(10, 25):
        arr[i] = 0.1 * (i - 9)
    npy = tmp_path / "clip.npy"
    np.save(npy, arr)
    row = {"npy_path": str(npy), "fps": 30.0}
    t0, t1 = se.trim_span(row)
    assert abs(t0 - 8 / 30) < 1e-9 and abs(t1 - 28 / 30) < 1e-9


# ------------------------------------------------------------- pools -------
def test_sample_pools_are_disjoint_and_complete():
    calib, gate = se.sample_pools(240, 160, 7)
    assert len(calib) + len(gate) == 400            # per-stratum split preserves n
    assert set(calib["uid"]).isdisjoint(set(gate["uid"]))
    assert len(calib) > 150 and len(gate) > 100
    # both keep the val split and all four datasets present overall
    assert set(calib["split"]) == {"val"} and set(gate["split"]) == {"val"}
    assert set(calib["dataset"]) | set(gate["dataset"]) == set(se.ALL_DATASETS)


def test_segment_stream_fresh_state_each_call():
    cfg = {"segmenter": {"mode": "gated"}, "tensor": {}}
    frames = []
    t = 0.0
    for _ in range(90):
        vec = np.zeros(144, dtype=np.float32)
        vec[1] = vec[64] = 0.4                 # hands raised -> active
        frames.append(FrameLM(t=t, vec=vec, hands=(True, True)))
        t += 1 / 30
    st = se.Stream(frames=frames, spans=[])
    d1 = se.segment_stream(cfg, st)
    d2 = se.segment_stream(cfg, st)            # second call: no leftover state
    assert len(d1) == len(d2) == 1
    assert d1[0].t_start == d2[0].t_start and d1[0].t_end == d2[0].t_end
