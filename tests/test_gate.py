"""Unit tests for segment/gate.py (plan §7.2, M3)."""

from __future__ import annotations

import numpy as np

from bdsl_app.config import load_config
from bdsl_app.segment.gate import ActivityFeatures, GatedSegmenter
from bdsl_app.types import FrameLM

DT = 1.0 / 30.0
Y_IDLE = 1.2     # hands resting: below the image bottom, y > y_rest (0.80)
Y_SIGN = 0.4     # hands raised: y < y_rest


def make_frames(schedule: list[tuple], dt: float = DT) -> list[FrameLM]:
    """[(duration_s, wrist_y or None, moving[, hands_present])] -> timeline.

    A 4th element overrides hand presence for that block (default True).
    Blocks with ``hands=False`` model hands out of detection at rest: no
    wrist is reported, so no phantom velocity arises when the hand enters or
    leaves the frame (a step change in y over one frame would otherwise read
    as an unrealistically large instantaneous speed).
    """
    frames: list[FrameLM] = []
    t = 0.0
    for entry in schedule:
        dur, y, moving = entry[0], entry[1], entry[2]
        hands = bool(entry[3]) if len(entry) > 3 else True
        n = max(1, int(round(dur / dt)))
        for i in range(n):
            vec = np.zeros(144, dtype=np.float32)
            if y is not None:
                vec[1] = y
                vec[64] = y
            if moving:
                vec[0] = i * dt * 3.0      # 3 shoulder-widths/s -> speed > v_move
            frames.append(FrameLM(t=t, vec=vec, hands=(hands, hands)))
            t += dt
    return frames


def run(segmenter: GatedSegmenter, frames: list[FrameLM]):
    out = []
    for f in frames:
        out.extend(segmenter.push(f))
    out.extend(segmenter.flush())
    return out


def test_idle_frames_emit_nothing():
    seg = GatedSegmenter()
    frames = make_frames([(2.0, Y_IDLE, False)])
    assert run(seg, frames) == []


def test_signing_emits_one_segment_with_pads():
    seg = GatedSegmenter()
    # idle blocks: hands absent at rest -> no phantom speed at the transitions
    frames = make_frames([(0.5, Y_IDLE, False, False), (1.0, Y_SIGN, False),
                          (1.0, Y_IDLE, False, False)])
    out = run(seg, frames)
    assert len(out) == 1
    s = out[0]
    t_a = 0.5                      # signing block starts here
    t_b = 1.5                      # last signing frame
    assert t_a - 0.30 <= s.t_start <= t_a - 0.15   # on_hold + pre_pad applied
    assert t_b + 0.15 <= s.t_end <= t_b + 0.25     # off_hold + post_pad applied
    assert s.x.shape == (128, 144) and np.isfinite(s.x).all()
    assert 0 < s.n_valid <= 128
    assert s.t_end - s.t_start >= seg.min_len_s


def test_blip_shorter_than_on_hold_is_ignored():
    seg = GatedSegmenter()
    # hands absent at rest: activity is exactly the 0.10 s blip (y path),
    # which is below on_hold_s -> never confirmed -> nothing emitted
    frames = make_frames([(0.5, Y_IDLE, False, False), (0.10, Y_SIGN, False),
                          (1.0, Y_IDLE, False, False)])
    assert run(seg, frames) == []


def test_forced_cut_splits_long_sign():
    seg = GatedSegmenter(max_len_s=1.0)
    frames = make_frames([(0.4, Y_IDLE, False), (2.5, Y_SIGN, False),
                          (1.0, Y_IDLE, False)])
    out = run(seg, frames)
    assert len(out) >= 3                      # 2 forced cuts + off-hold emit
    assert 1.0 <= (out[0].t_end - out[0].t_start) < 1.5
    # forced cuts keep SIGNING, so boundaries are contiguous
    assert out[1].t_start >= out[0].t_start


def test_flush_emits_pending_sign():
    seg = GatedSegmenter()
    frames = make_frames([(0.5, Y_IDLE, False), (1.0, Y_SIGN, False)])
    out = run(seg, frames)                    # stream ends while SIGNING
    assert len(out) == 1
    assert out[0].t_end >= frames[-1].t       # post_pad past the last frame


def test_min_len_drops_everything():
    seg = GatedSegmenter(min_len_s=60.0)
    frames = make_frames([(0.5, Y_IDLE, False), (2.0, Y_SIGN, False),
                          (1.0, Y_IDLE, False)])
    assert run(seg, frames) == []


def test_speed_opens_segment_when_wrists_below_rest():
    # y stays above y_rest; only wrist motion can open the segment
    seg = GatedSegmenter()
    frames = make_frames([(0.5, Y_IDLE, False), (1.0, Y_IDLE, True),
                          (1.0, Y_IDLE, False)])
    out = run(seg, frames)
    assert len(out) == 1
    assert out[0].t_end - out[0].t_start >= seg.min_len_s


def test_pose_unusable_frames_cannot_open_segment():
    seg = GatedSegmenter()
    frames = [FrameLM(t=i * DT, vec=None, hands=(True, True)) for i in range(60)]
    assert run(seg, frames) == []


def test_boundaries_are_fps_independent():
    # hands absent at rest so the activity signal is purely the y path
    # (a step y-change over one frame would make the *input's* instantaneous
    # velocity scale as 1/dt — an artifact of the synthetic step, not of the
    # algorithm; continuous motion is covered by the time-corrected EMA).
    schedule = [(0.5, Y_IDLE, False, False), (1.0, Y_SIGN, False),
                (1.0, Y_IDLE, False, False)]
    a = run(GatedSegmenter(), make_frames(schedule, dt=1 / 30))
    b = run(GatedSegmenter(), make_frames(schedule, dt=1 / 60))
    assert len(a) == len(b) == 1
    assert abs(a[0].t_start - b[0].t_start) <= 1 / 30 + 1e-6
    assert abs(a[0].t_end - b[0].t_end) <= 1 / 30 + 1e-6


def test_activity_features_ema_decays_without_hands():
    feat = ActivityFeatures(speed_ema=0.5)
    up = make_frames([(0.2, Y_SIGN, True)])[0]
    feat.update(up, DT)
    for _ in range(20):
        act = feat.update(FrameLM(t=0.0, vec=None, hands=(False, False)), DT)
    assert act.speed < 0.05          # EMA decayed, no stale speed held


def test_from_config_reads_app_yaml():
    seg = GatedSegmenter.from_config(load_config())
    assert seg.on_hold_s > 0 and seg.off_hold_s > 0
    assert seg.length == 128
    assert seg.resample_to_fps == 30 # M2 chose 30 (DEMO-009)
