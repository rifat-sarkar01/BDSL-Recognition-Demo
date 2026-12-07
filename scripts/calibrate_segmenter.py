"""M3 calibration — plan §7.2 "Calibration" + §7.4 tau/margin.

Stages (all measured on the disjoint **calibration** pool of
``eval.segmenter_eval.sample_pools``; the gate pool is never touched):

1. **Idle vs signing statistics** (plan §7.2): per-frame wrist y and EMA speed
   from the cached live frames; signing = inside the idle-trim span
   (``trim_bounds``, the rule that built the training tensors), idle = outside.
   ``y_rest`` = floor of idle-y p05 (keeps >= 95% of idle frames inactive by
   position while staying as high as possible), ``v_move`` = ceil of idle-speed
   p95 (same rule for speed).  Reported with the coverage they give on
   signing frames.
2. **Boundary-error grid** (plan §7.2): on each calibration clip alone, grid
   ``on_hold x off_hold x pre_pad x post_pad`` around the stage-1 thresholds;
   score = emit coverage vs the trim span first, then mean |boundary error|,
   then fewer extra segments.  The text error histogram goes to
   ``thesis_docs/demo/tables/segmenter_calibration.md``.
3. **Stream check + refinement**: calibration streams (seed 101, 2-5 clips,
   1.5-3 s gaps, both idle kinds) measure recall/spurious with the stage-2
   params; if either idle kind misses the plan §M3 numbers (recall >= 0.85,
   spurious <= 0.15), coordinate-refine on_hold/v_move to maximise the worst
   feasibility margin across the two idle kinds.
4. **tau / margin** (plan §7.4): ensemble top-1 vs label on matched
   detections from the stage-3 streams; grid, maximise segment-level F1.

Writes ``thesis_docs/demo/tables/segmenter_calibration.md`` + a full JSON of
every search to ``runs/calibrate_segmenter_<ts>.json``.  The chosen values are
copied into ``configs/app.yaml`` by hand (with provenance comments).
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from bdsl_app.config import REPO_ROOT, load_config
from bdsl_app.eval import segmenter_eval as se
from bdsl_app.segment.gate import ActivityFeatures

THESIS_TABLES = se.THESIS_TABLES
CAL_STREAM_SEED = 101          # gate streams use 202 (disjoint seeds)
TAUS = tuple(round(0.20 + 0.05 * i, 2) for i in range(9))      # 0.20 .. 0.60
MARGINS = tuple(round(0.05 + 0.05 * i, 2) for i in range(6))   # 0.05 .. 0.30

ON_HOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
OFF_HOLDS = (0.30, 0.40, 0.50, 0.70, 1.00)
PADS = (0.10, 0.20, 0.30)


def _pct(values: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else float("nan")


def _floor05(v: float) -> float:
    return float(np.floor(v * 20.0) / 20.0)


def _ceil05(v: float) -> float:
    return float(np.ceil(v * 20.0) / 20.0)


# ------------------------------------------------------- stage 1: statistics --
def frame_stats(clips: Sequence[se.StreamClip]) -> dict[str, Any]:
    """Idle vs signing wrist y / EMA speed over all calibration clips."""
    y_idle: list[float] = []
    y_sign: list[float] = []
    s_idle: list[float] = []
    s_sign: list[float] = []
    n_idle_frames = 0
    n_sign_frames = 0
    gt_lens: list[float] = []
    for c in clips:
        gt_lens.append(c.gt1 - c.gt0)
        feat = ActivityFeatures(speed_ema=0.5)
        prev_t: float | None = None
        for f in c.frames:
            dt = 0.0 if prev_t is None else max(0.0, f.t - prev_t)
            prev_t = f.t
            act = feat.update(f, dt)
            in_sign = c.gt0 <= f.t < c.gt1
            if in_sign:
                n_sign_frames += 1
                if act.wrist_y is not None:
                    y_sign.append(act.wrist_y)
                s_sign.append(act.speed)
            else:
                n_idle_frames += 1
                if act.wrist_y is not None:
                    y_idle.append(act.wrist_y)
                s_idle.append(act.speed)
    return {
        "n_clips": len(clips),
        "n_idle_frames": n_idle_frames, "n_sign_frames": n_sign_frames,
        "n_idle_y": len(y_idle), "n_sign_y": len(y_sign),
        "idle_y_p05": _pct(y_idle, 5), "idle_y_p50": _pct(y_idle, 50),
        "sign_y_p50": _pct(y_sign, 50),
        "idle_speed_p95": _pct(s_idle, 95), "idle_speed_p50": _pct(s_idle, 50),
        "sign_speed_p50": _pct(s_sign, 50), "sign_speed_p95": _pct(s_sign, 95),
        "gt_len_p01": _pct(gt_lens, 1), "gt_len_p05": _pct(gt_lens, 5),
        "gt_len_p50": _pct(gt_lens, 50), "gt_len_max": max(gt_lens) if gt_lens else float("nan"),
        "_y_idle": y_idle, "_y_sign": y_sign, "_s_idle": s_idle, "_s_sign": s_sign,
        "_gt_lens": gt_lens,
    }


def choose_thresholds(stats: dict[str, Any]) -> dict[str, float]:
    """y_rest = floor05(idle y p05), v_move = ceil05(idle speed p95).

    Both rules keep >= 95% of measured idle frames inactive by that channel
    while staying as permissive as possible for signing frames.  Falls back to
    the plan defaults when the idle sample is too small (< 50 frames).
    """
    y_rest = _floor05(stats["idle_y_p05"]) if stats["n_idle_y"] >= 50 else 0.80
    v_move = _ceil05(stats["idle_speed_p95"]) if stats["n_idle_frames"] >= 50 else 0.50
    y_rest = min(max(y_rest, 0.30), 1.50)
    v_move = max(v_move, 0.05)
    return {"y_rest": float(y_rest), "v_move": float(v_move),
            "y_rest_fallback": stats["n_idle_y"] < 50,
            "v_move_fallback": stats["n_idle_frames"] < 50}


def activity_coverage(clips: Sequence[se.StreamClip], y_rest: float,
                      v_move: float) -> dict[str, float]:
    """Fraction of signing/idle frames that the chosen thresholds mark active."""
    out = {"sign_active": 0.0, "sign_n": 0, "idle_active": 0.0, "idle_n": 0}
    for c in clips:
        feat = ActivityFeatures(speed_ema=0.5)
        prev_t: float | None = None
        for f in c.frames:
            dt = 0.0 if prev_t is None else max(0.0, f.t - prev_t)
            prev_t = f.t
            act = feat.update(f, dt)
            active = act.hands_any and (
                (act.wrist_y is not None and act.wrist_y < y_rest)
                or act.speed > v_move)
            key = "sign" if c.gt0 <= f.t < c.gt1 else "idle"
            out[f"{key}_n"] += 1
            out[f"{key}_active"] += int(active)
    for k in ("sign", "idle"):
        n = out[f"{k}_n"]
        out[f"{k}_active"] = out[f"{k}_active"] / n if n else float("nan")
        out[f"{k}_n"] = n
    return out


# --------------------------------------------- stage 2: boundary-error grid --
def clip_boundary(cfg_params: dict[str, Any], clip: se.StreamClip) -> dict[str, Any]:
    """Run the gated segmenter on one clip; score vs its trim span."""
    from bdsl_app.segment.gate import GatedSegmenter
    seg = GatedSegmenter(**cfg_params)
    dets = []
    for f in clip.frames:
        dets.extend(seg.push(f))
    dets.extend(seg.flush())
    gt = (clip.gt0, clip.gt1)
    matches, _sp, _ms = se.match_segments([(d.t_start, d.t_end) for d in dets],
                                           [{"t0": gt[0], "t1": gt[1]}])
    extras = len(dets) - len(matches)
    if not matches:
        return {"covered": False, "start_err": None, "end_err": None,
                "extras": len(dets), "n_dets": len(dets)}
    di, _si, _iou = matches[0]
    d = dets[di]
    return {"covered": True, "start_err": d.t_start - gt[0],
            "end_err": d.t_end - gt[1], "extras": extras, "n_dets": len(dets)}


def score_params(params: dict[str, Any],
                 clips: Sequence[se.StreamClip]) -> dict[str, Any]:
    res = [clip_boundary(params, c) for c in clips]
    covered = [r for r in res if r["covered"]]
    coverage = len(covered) / len(res) if res else 0.0
    mean_abs = (float(np.mean([abs(r["start_err"]) + abs(r["end_err"])
                               for r in covered])) if covered else float("inf"))
    mean_extras = float(np.mean([r["extras"] for r in res])) if res else 0.0
    return {"params": params, "coverage": round(coverage, 4),
            "mean_abs_boundary_err_s": round(mean_abs, 4),
            "mean_extras": round(mean_extras, 4),
            "n": len(res), "n_missed": len(res) - len(covered),
            "_res": res}


def histogram(res: Sequence[dict[str, Any]], key: str) -> list[str]:
    """Text histogram of one boundary-error column (0.1 s bins, -1..+1 + tails)."""
    vals = [r[key] for r in res if r["covered"] and r[key] is not None]
    edges = [-np.inf] + [round(-1.0 + 0.2 * i, 1) for i in range(11)] + [np.inf]
    labels = ["< -1.0"] + [f"{-1.0 + 0.2 * i:+.1f}" for i in range(10)] + ["> +1.0"]
    # 12 bins from -inf..inf over 11 edges+/-inf -> use digitize on inner edges
    inner = edges[1:-1]
    idx = np.digitize(vals, inner)
    counts = np.bincount(idx, minlength=len(inner) + 1)
    lines = []
    for lab, c in zip(labels, counts):
        bar = "#" * int(c)
        lines.append(f"| {lab:>8} | {c:4d} | {bar}")
    return lines


# ------------------------------------------- stage 3: streams + refinement --
def stream_params(cfg: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    cfg = json.loads(json.dumps(cfg))          # deep copy, keep yaml untouched
    cfg.setdefault("segmenter", {}).update(params)
    return cfg


def evaluate_streams(cfg: dict[str, Any], clips: Sequence[se.StreamClip],
                     seed: int, kinds: Sequence[str] = se.IDLE_KINDS) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for kind in kinds:
        c = se.Counts()
        for stream, _gap in se.partition_streams(clips, seed, kind):
            dets = se.segment_stream(cfg, stream)
            matches, spurious, _missed = se.match_segments(
                [(d.t_start, d.t_end) for d in dets], stream.spans)
            c.add(len(stream.spans), len(dets), len(matches), len(spurious))
        out[kind] = c.as_dict()
    return out


def feasibility_margin(per_kind: dict[str, Any]) -> float:
    """Worst-case slack against the plan §M3 gate (>= 0 means both kinds pass)."""
    return min(min(r["recall"] - se.GATE_MIN_RECALL,
                   se.GATE_MAX_SPURIOUS - r["spurious_rate"])
               for r in per_kind.values())


def refine_on_streams(base: dict[str, Any],
                      clips: Sequence[se.StreamClip]) -> tuple[dict[str, Any],
                                                               dict[str, Any]]:
    """Coordinate search over on_hold/v_move against the two-idle-kind gate."""
    on_hold = float(base["on_hold_s"])
    v = float(base["v_move"])
    best = dict(base)
    best_margin = feasibility_margin(evaluate_streams(
        stream_params({}, best), clips, CAL_STREAM_SEED))
    log: list[dict[str, Any]] = []
    for _pass in range(2):
        for cand in dict.fromkeys([on_hold, 0.20, 0.25, 0.30, 0.40, 0.50]):
            params = {**best, "on_hold_s": cand}
            m = feasibility_margin(evaluate_streams(
                stream_params({}, params), clips, CAL_STREAM_SEED))
            log.append({"param": "on_hold_s", "value": cand, "margin": round(m, 4)})
            if m > best_margin:
                best, best_margin, on_hold = params, m, cand
        for cand in dict.fromkeys([v, 2 * v, 3 * v, 1.0, 1.5, 2.0]):
            params = {**best, "v_move": round(float(cand), 2)}
            m = feasibility_margin(evaluate_streams(
                stream_params({}, params), clips, CAL_STREAM_SEED))
            log.append({"param": "v_move", "value": round(float(cand), 2),
                        "margin": round(m, 4)})
            if m > best_margin:
                best, best_margin, v = params, m, float(cand)
    return best, {"best_margin": round(best_margin, 4), "log": log}


# ------------------------------------------------- stage 4: tau / margin ----
def calibrate_words(cfg: dict[str, Any], clips: Sequence[se.StreamClip],
                    recognizer: Any) -> dict[str, Any]:
    """Segment-level precision/recall grid for tau/margin (plan §7.4)."""
    rows: list[dict[str, Any]] = []
    for kind in se.IDLE_KINDS:
        for stream, _gap in se.partition_streams(clips, CAL_STREAM_SEED, kind):
            dets = se.segment_stream(cfg, stream)
            matches, _sp, _ms = se.match_segments(
                [(d.t_start, d.t_end) for d in dets], stream.spans)
            for di, si, _v in matches:
                _a, _b, ens = recognizer.predict(dets[di])
                top1 = int(ens.topk[0][0])
                p1 = float(ens.topk[0][1])
                p2 = float(ens.topk[1][1]) if len(ens.topk) > 1 else 0.0
                rows.append({"idle": kind, "label": int(stream.spans[si]["label"]),
                             "top1": top1, "correct": top1 == int(stream.spans[si]["label"]),
                             "p1": p1, "margin": p1 - p2})
    grid = []
    n_correct = sum(1 for r in rows if r["correct"])
    for tau, mar in itertools.product(TAUS, MARGINS):
        acc = [r for r in rows if r["p1"] >= tau and r["margin"] >= mar]
        correct_acc = sum(1 for r in acc if r["correct"])
        prec = correct_acc / len(acc) if acc else float("nan")
        rec = correct_acc / n_correct if n_correct else float("nan")
        f1 = (2 * prec * rec / (prec + rec)
              if acc and n_correct and not (np.isnan(prec) or np.isnan(rec))
              and (prec + rec) > 0 else 0.0)
        grid.append({"tau": tau, "margin": mar, "n_accepted": len(acc),
                     "precision": round(prec, 4) if acc else None,
                     "recall": round(rec, 4) if n_correct else None,
                     "f1": round(float(f1), 4)})
    best = max(grid, key=lambda g: (g["f1"], g["tau"], g["margin"]))
    return {"n_detections": len(rows), "n_correct": n_correct,
            "best": best, "grid": grid}


# ------------------------------------------------------------------ report ---
def write_report(payload: dict[str, Any]) -> Path:
    THESIS_TABLES.mkdir(parents=True, exist_ok=True)
    path = THESIS_TABLES / "segmenter_calibration.md"
    st, ch = payload["stats"], payload["chosen"]
    L = [
        "# M3 segmenter calibration (plan §7.2 / §7.4)",
        "",
        f"Run `{payload['run_id']}`; calibration pool n={st['n_clips']} "
        f"(disjoint from the gate pool, seed {payload['pool_seed']}); "
        f"source JSON `runs/{payload['run_id']}.json` (git-ignored).",
        "",
        "## 1. Idle vs signing statistics (cached live frames; idle = outside the "
        "idle-trim span)",
        "",
        f"- frames: idle {st['n_idle_frames']} (wrist y on {st['n_idle_y']}), "
        f"signing {st['n_sign_frames']} (wrist y on {st['n_sign_y']})",
        f"- wrist y: idle p05 {st['idle_y_p05']:.3f} / p50 {st['idle_y_p50']:.3f}, "
        f"signing p50 {st['sign_y_p50']:.3f} (shoulder-width units, y down)",
        f"- EMA speed: idle p95 {st['idle_speed_p95']:.3f} / p50 "
        f"{st['idle_speed_p50']:.3f}, signing p50 {st['sign_speed_p50']:.3f} / "
        f"p95 {st['sign_speed_p95']:.3f} (sw/s)",
        f"- trim-GT span length: p01 {st['gt_len_p01']:.2f} s, p05 "
        f"{st['gt_len_p05']:.2f} s, p50 {st['gt_len_p50']:.2f} s, max "
        f"{st['gt_len_max']:.2f} s",
        f"- chosen: `y_rest = {ch['y_rest']}` (floor05 of idle-y p05"
        f"{', FALLBACK to 0.80' if ch['y_rest_fallback'] else ''}), "
        f"`v_move = {ch['v_move']}` (ceil05 of idle-speed p95"
        f"{', FALLBACK to 0.50' if ch['v_move_fallback'] else ''})",
        f"- activity coverage under those thresholds: signing "
        f"{payload['coverage']['sign_active']:.1%} of {payload['coverage']['sign_n']} "
        f"frames, idle {payload['coverage']['idle_active']:.1%} of "
        f"{payload['coverage']['idle_n']}",
        "",
        "## 2. Boundary-error grid (per clip vs idle-trim ground truth)",
        "",
        f"Selected `{json.dumps(payload['boundary']['params'], sort_keys=True)}` "
        f"-> coverage {payload['boundary']['coverage']:.3f} "
        f"({payload['boundary']['n_missed']} misses / {payload['boundary']['n']}), "
        f"mean |boundary error| {payload['boundary']['mean_abs_boundary_err_s']:.3f} s, "
        f"mean extra segments {payload['boundary']['mean_extras']:.3f}",
        "",
        f"Best {payload['boundary_top_n']} of {payload['boundary_grid_n']} grid points "
        "(coverage, then error, then extras):",
        "",
        "| coverage | mean |err| s | extras | params |",
        "|---|---|---|---|",
    ]
    for g in payload["boundary_top"]:
        L.append(f"| {g['coverage']:.3f} | {g['mean_abs_boundary_err_s']:.3f} | "
                 f"{g['mean_extras']:.3f} | `{json.dumps(g['params'], sort_keys=True)}` |")
    L += ["", "Error histogram of the selected params (start and end, seconds):",
          "", "| bin | n | |", "|---|---|---|"]
    L += payload["hist_start"]
    L += ["", "| bin | n | |", "|---|---|---|"]
    L += payload["hist_end"]
    L += ["", "## 3. Stream check (calibration streams, seed "
          f"{payload['stream_seed']}, both idle kinds)", "",
          "| idle kind | spans | detections | matched | spurious | recall | "
          "spurious rate | gate |", "|---|---|---|---|---|---|---|---|"]
    for kind, r in payload["streams"].items():
        L.append(f"| {kind} | {r['spans']} | {r['detections']} | {r['matched']} | "
                 f"{r['spurious']} | {r['recall']:.3f} | {r['spurious_rate']:.3f} | "
                 f"{'PASS' if r['recall'] >= se.GATE_MIN_RECALL and r['spurious_rate'] <= se.GATE_MAX_SPURIOUS else 'FAIL'} |")
    if payload.get("refine"):
        L += ["", f"Refinement log (worst-case feasibility margin, best "
                  f"{payload['refine']['best_margin']}):", "",
              "| pass | param | value | margin |", "|---|---|---|---|"]
        for i, e in enumerate(payload["refine"]["log"], 1):
            L.append(f"| {i} | {e['param']} | {e['value']} | {e['margin']} |")
    wm = payload["words"]
    L += ["", "## 4. tau / margin (plan §7.4, segment-level PR on matched detections)",
          "",
          f"- detections {wm['n_detections']}, of which correct {wm['n_correct']}",
          f"- chosen `tau = {wm['best']['tau']}`, `margin = {wm['best']['margin']}` "
          f"-> precision {wm['best']['precision']}, recall {wm['best']['recall']}, "
          f"F1 {wm['best']['f1']}",
          "",
          "| tau | margin | accepted | precision | recall | F1 |", "|---|---|---|---|---|---|"]
    for g in wm["grid"]:
        L.append(f"| {g['tau']:.2f} | {g['margin']:.2f} | {g['n_accepted']} | "
                 f"{g['precision']} | {g['recall']} | {g['f1']:.3f} |")
    L += ["", "Copy the chosen values into `configs/app.yaml` "
              "(`segmenter.*`, `words.tau`, `words.margin`) with a "
              "`# CAL <date>` provenance comment.", ""]
    path.write_text("\n".join(L), encoding="utf-8")
    return path


# -------------------------------------------------------------------- main ---
def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python scripts/calibrate_segmenter.py")
    p.add_argument("--pool-seed", type=int, default=7)
    p.add_argument("--calib-n", type=int, default=240)
    p.add_argument("--gate-n", type=int, default=160)
    p.add_argument("--skip-extract", action="store_true",
                   help="fail fast if the frame cache is incomplete")
    p.add_argument("--config", default=None)
    args = p.parse_args(argv)

    t_start = time.perf_counter()
    cfg = load_config(args.config)
    calib, _gate = se.sample_pools(args.calib_n, args.gate_n, args.pool_seed)
    print(f"calibration pool: {len(calib)} clips "
          f"{calib['dataset'].value_counts().to_dict()}", flush=True)
    if args.skip_extract:
        missing = [u for u in calib["uid"]
                   if not (se.FRAME_CACHE / f"{u}.npz").exists()]
        if missing:
            raise SystemExit(f"{len(missing)} clips not cached yet; run without --skip-extract")
    else:
        se.ensure_frames(calib.to_dict("records"))
    clips = se.pack_stream_clips(calib)
    print(f"packed {len(clips)} clips in {time.perf_counter() - t_start:.0f}s", flush=True)

    # stage 1
    stats = frame_stats(clips)
    ch = choose_thresholds(stats)
    cov = activity_coverage(clips, ch["y_rest"], ch["v_move"])
    print(f"stage1: y_rest={ch['y_rest']} v_move={ch['v_move']} "
          f"sign-active={cov['sign_active']:.3f} idle-active={cov['idle_active']:.3f}",
          flush=True)

    # stage 2
    min_len = float(min(0.40, max(0.15, _floor05(stats["gt_len_p05"]))))
    max_len = float(max(4.0, np.ceil(stats["gt_len_max"])))
    base = {"on_hold_s": 0.15, "off_hold_s": 0.50, "min_len_s": min_len,
            "max_len_s": max_len, "pre_pad_s": 0.20, "post_pad_s": 0.20,
            "y_rest": ch["y_rest"], "v_move": ch["v_move"], "speed_ema": 0.5}
    grid = []
    for on_h, off_h, pre, post in itertools.product(ON_HOLDS, OFF_HOLDS, PADS, PADS):
        params = {**base, "on_hold_s": on_h, "off_hold_s": off_h,
                  "pre_pad_s": pre, "post_pad_s": post}
        grid.append(score_params(params, clips))
    grid_sorted = sorted(grid, key=lambda g: (-g["coverage"],
                                              g["mean_abs_boundary_err_s"],
                                              g["mean_extras"]))
    best_boundary = grid_sorted[0]
    print(f"stage2: {len(grid)} grid points; best coverage "
          f"{best_boundary['coverage']} err "
          f"{best_boundary['mean_abs_boundary_err_s']}s", flush=True)

    # stage 3
    params = dict(best_boundary["params"])
    streams_now = evaluate_streams(stream_params({}, params), clips, CAL_STREAM_SEED)
    refine = None
    if feasibility_margin(streams_now) < 0:
        params, refine = refine_on_streams(params, clips)
        streams_now = evaluate_streams(stream_params({}, params), clips, CAL_STREAM_SEED)
    print(f"stage3: {json.dumps(streams_now, sort_keys=True)}", flush=True)

    # stage 4
    final_cfg = stream_params(cfg, params)
    from bdsl_app.models.ensemble import build_recognizer
    recognizer = build_recognizer(final_cfg)
    words = calibrate_words(final_cfg, clips, recognizer)
    print(f"stage4: tau={words['best']['tau']} margin={words['best']['margin']} "
          f"P={words['best']['precision']} R={words['best']['recall']}", flush=True)

    run_id = time.strftime("calibrate_segmenter_%Y%m%d_%H%M%S")
    boundary_res = best_boundary.pop("_res")
    payload = {
        "run_id": run_id, "pool_seed": args.pool_seed,
        "calib_n": args.calib_n, "gate_n": args.gate_n,
        "stream_seed": CAL_STREAM_SEED,
        "stats": {k: (round(v, 4) if isinstance(v, float) else v)
                  for k, v in stats.items() if not k.startswith("_")},
        "chosen": ch, "coverage": {k: (round(v, 4) if isinstance(v, float) else v)
                                   for k, v in cov.items()},
        "boundary": best_boundary,
        "boundary_grid_n": len(grid),
        "boundary_top": [{k: v for k, v in g.items() if k != "_res"}
                         for g in grid_sorted[:10]],
        "boundary_top_n": 10,
        "hist_start": histogram(boundary_res, "start_err"),
        "hist_end": histogram(boundary_res, "end_err"),
        "streams": streams_now, "refine": refine, "words": words,
        "min_len_s": min_len, "max_len_s": max_len,
        "wall_s": round(time.perf_counter() - t_start, 1),
    }
    out_json = REPO_ROOT / "runs" / f"{run_id}.json"
    out_json.parent.mkdir(exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    table = write_report(payload)
    print(f"wrote {out_json} and {table}")
    print("chosen params:", json.dumps(params, sort_keys=True))
    print(f"total {payload['wall_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
