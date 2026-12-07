"""Unit tests for scripts/calibrate_segmenter.py (plan §7.2/§7.4, M3).

The script is not a package, so it is loaded by path.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "calibrate_segmenter.py"


def _load():
    spec = importlib.util.spec_from_file_location("calibrate_segmenter", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rounding_helpers():
    m = _load()
    assert m._floor05(0.83) == 0.80
    assert m._floor05(0.80) == 0.80
    assert m._ceil05(0.031) == 0.05
    assert m._ceil05(0.05) == 0.05
    assert m._pct([1.0, 2.0, 3.0], 50) == 2.0
    assert m._pct([], 50) != m._pct([], 50)       # NaN for an empty sample


def test_choose_thresholds_rules_and_fallback():
    m = _load()
    stats = {"idle_y_p05": 0.93, "idle_speed_p95": 0.42,
             "n_idle_y": 500, "n_idle_frames": 500}
    ch = m.choose_thresholds(stats)
    assert ch["y_rest"] == 0.90                    # floor05 of idle-y p05
    assert ch["v_move"] == 0.45                    # ceil05 of idle-speed p95
    assert not ch["y_rest_fallback"] and not ch["v_move_fallback"]
    # too few idle frames -> plan defaults, flagged
    ch2 = m.choose_thresholds({"idle_y_p05": 0.93, "idle_speed_p95": 0.42,
                               "n_idle_y": 10, "n_idle_frames": 10})
    assert ch2["y_rest"] == 0.80 and ch2["v_move"] == 0.50
    assert ch2["y_rest_fallback"] and ch2["v_move_fallback"]


def test_feasibility_margin_signed_correctly():
    m = _load()
    passing = {"absent": {"recall": 0.90, "spurious_rate": 0.10},
               "rest": {"recall": 0.86, "spurious_rate": 0.14}}
    assert m.feasibility_margin(passing) > 0
    failing = {"absent": {"recall": 0.90, "spurious_rate": 0.10},
               "rest": {"recall": 0.80, "spurious_rate": 0.14}}
    assert m.feasibility_margin(failing) < 0        # recall below 0.85
    failing2 = {"absent": {"recall": 0.99, "spurious_rate": 0.20},
                "rest": {"recall": 0.99, "spurious_rate": 0.05}}
    assert m.feasibility_margin(failing2) < 0       # spurious above 0.15


def test_histogram_bins_account_for_every_clip():
    m = _load()
    res = [{"covered": True, "start_err": e, "end_err": None}
           for e in (0.0, 0.05, -0.05, 0.9, -3.0, 1.7, None)]
    res += [{"covered": False, "start_err": None, "end_err": None}]
    lines = m.histogram(res, "start_err")
    counts = [int(line.split("|")[2]) for line in lines]
    assert sum(counts) == 6                        # only covered rows are binned
    assert lines[0].split("|")[2].strip() == "1"   # -3.0 lands in "< -1.0"
    assert lines[-1].split("|")[2].strip() == "1"  # +1.7 lands in "> +1.0"


def test_score_params_prefers_coverage_then_error():
    m = _load()
    # one clip whose true span is [0, 2]
    from bdsl_app.eval import segmenter_eval as se
    from bdsl_app.types import FrameLM
    import numpy as np
    frames = [FrameLM(t=i * 0.1, vec=np.zeros(144, dtype=np.float32),
                      hands=(True, True)) for i in range(20)]
    clip = se.StreamClip(uid="x", dataset="BdSLW60", label=0, duration_s=2.0,
                         frames=frames, gt0=0.0, gt1=2.0)
    base = {"on_hold_s": 0.15, "off_hold_s": 0.50, "min_len_s": 0.40,
            "max_len_s": 4.00, "pre_pad_s": 0.20, "post_pad_s": 0.20,
            "y_rest": 0.80, "v_move": 0.50, "speed_ema": 0.5}
    good = m.score_params(base, [clip])
    assert good["coverage"] == 1.0
    assert good["n_missed"] == 0
    # absurd min_len -> nothing emitted -> coverage 0 (score must not "win")
    bad = m.score_params({**base, "min_len_s": 60.0}, [clip])
    assert bad["coverage"] == 0.0 and bad["n_missed"] == 1
