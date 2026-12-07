"""Unit tests for segment/sliding.py (plan §7.2 sliding mode, M3)."""

from __future__ import annotations

import numpy as np

from bdsl_app.config import load_config
from bdsl_app.segment.sliding import SlidingSegmenter
from bdsl_app.types import FrameLM

DT = 1.0 / 30.0


def frames_for(seconds: float, dt: float = DT) -> list[FrameLM]:
    out = []
    t = 0.0
    n = int(round(seconds / dt))
    for _ in range(n):
        vec = np.zeros(144, dtype=np.float32)
        vec[1] = vec[64] = 0.4
        out.append(FrameLM(t=t, vec=vec, hands=(True, True)))
        t += dt
    return out


def test_first_window_fills_then_strides():
    seg = SlidingSegmenter(window_s=1.0, stride_s=0.3)
    out = []
    for f in frames_for(4.0):
        out.extend(seg.push(f))
    out.extend(seg.flush())
    assert len(out) >= 9
    # first window: [0, window]
    assert abs(out[0].t_end - 1.0) <= DT + 1e-6
    assert abs(out[0].t_start - 0.0) <= DT + 1e-6
    # every window is window_s long and starts stride_s after the previous
    for prev, cur in zip(out, out[1:]):
        assert abs((cur.t_end - cur.t_start) - 1.0) <= 2 * DT + 1e-6
        assert abs((cur.t_start - prev.t_start) - 0.3) <= DT + 1e-6
    # windows are contiguous in coverage (stride < window -> overlap, no gap)
    for prev, cur in zip(out, out[1:]):
        assert cur.t_start <= prev.t_end + 1e-6


def test_segment_is_tensorised():
    seg = SlidingSegmenter(window_s=1.0, stride_s=0.3)
    out = []
    for f in frames_for(1.5):
        out.extend(seg.push(f))
    assert out
    s = out[0]
    assert s.x.shape == (128, 144) and np.isfinite(s.x).all()
    assert 0 < s.n_valid <= 128


def test_flush_only_after_full_stride():
    seg = SlidingSegmenter(window_s=1.8, stride_s=0.3)
    out = []
    for f in frames_for(2.0):          # window filled at 1.8, stride not elapsed
        out.extend(seg.push(f))
    assert len(out) == 1
    assert seg.flush() == []           # only 0.2 s since the last emit

    seg2 = SlidingSegmenter(window_s=1.8, stride_s=0.3)
    out2 = []
    for f in frames_for(2.2):
        out2.extend(seg2.push(f))
    flushed = seg2.flush()
    assert flushed == []               # 2.1 emit was due; 0.1 s tail < stride


def test_memory_is_bounded_by_window():
    seg = SlidingSegmenter(window_s=1.0, stride_s=0.3)
    for f in frames_for(5.0):
        seg.push(f)
    span = seg._buf[-1].t - seg._buf[0].t
    assert span <= 1.0 + DT + 1e-6     # only the last window is kept


def test_rejects_bad_params():
    import pytest
    with pytest.raises(ValueError):
        SlidingSegmenter(window_s=0.0, stride_s=0.3)


def test_from_config_reads_sliding_block():
    cfg = load_config()
    seg = SlidingSegmenter.from_config(cfg)
    assert seg.window_s == float(cfg["segmenter"]["sliding"]["window_s"])
    assert seg.stride_s == float(cfg["segmenter"]["sliding"]["stride_s"])
    assert seg.resample_to_fps == 30
