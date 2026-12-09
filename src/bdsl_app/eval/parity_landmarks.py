"""M1 gate: landmark parity (app extractor vs stored .npy) + live FPS bench.

Plan §M1 steps 3-4 and the gate:
    "mean abs diff < 1e-3 on >= 95% of clips; >= 20 FPS live
     (or documented fallback with parity re-run)"
    "for >= 50 raw clips with stored .npy, align (if the stored array is
     idle-trimmed, align by best offset or apply the same trim) and report
     mean/max abs diff per clip."

Parity path uses ``landmarks.extractor.extract_clip``, which is the original
``scripts/03_extract_landmarks.py`` ``process_clip`` logic (same model, same
options, same ``int(frame_idx*1000/fps)`` timestamps, same NaN interpolation
and shoulder normalisation).

Gate scope: the stored arrays of BdSLW60 / BDSLW200 / BDSLVW16 were produced by
that same pipeline (measured: exact match).  BDSLW401's stored arrays come from
``04_bdslw401_to_144.py`` (legacy 553-d extraction, 0.0 sentinels for missing
hands) — reported with ``--with-legacy`` but never counted in the gate.

Run:
    python -m bdsl_app.eval.parity_landmarks --n 60            # parity + bench
    python -m bdsl_app.eval.parity_landmarks --mode bench      # FPS only

Writes runs/parity_landmarks_<stamp>.json and
thesis_docs/demo/tables/parity_landmarks.md.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

# Same quieting as the original extraction script, before mediapipe is imported.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from ..config import REPO_ROOT
from ..landmarks.normalize import NUM_TOTAL

BDSL_ROOT = Path(r"F:\BDSL")
MANIFESTS = BDSL_ROOT / "manifests" / "_v1_final"
THESIS_TABLES = REPO_ROOT.parent / "thesis_docs" / "demo" / "tables"
ALL_DATASETS = ("BdSLW60", "BDSLW200", "BDSLW401", "BDSLVW16")

# Datasets whose stored .npy was produced by scripts/03_extract_landmarks.py
# (or its identical BdSLW60 predecessor) — the D6 reference for this gate.
GATE_DATASETS = ("BdSLW60", "BDSLW200", "BDSLVW16")
# BDSLW401 stored arrays come from scripts/04_bdslw401_to_144.py, which subsets
# a LEGACY 553-d extraction (raw/BDSLW401/landmarks/*.npy): missing hands are
# stored as 0.0 sentinels (never NaN -> never interpolated by 04) and z differs
# (measured pose z mad 0.08 vs a fresh run).  They were never produced by 03,
# so bit-exact parity is impossible by construction; reported separately and
# excluded from the gate denominator (measured 2026-12-06, runs/ parity JSON).
LEGACY_DATASETS = ("BDSLW401",)

GATE_MIN_CLIPS = 50
GATE_THRESHOLD = 1e-3
GATE_MIN_PASS = 0.95
GATE_FPS = 20.0


# ---------------------------------------------------------------- sampling ---

def load_candidates(dataset: str) -> list[dict[str, str]]:
    """Manifest rows of one dataset with both video and stored .npy present."""
    import csv

    rows: list[dict[str, str]] = []
    with (MANIFESTS / f"{dataset}.csv").open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("is_aug", "0") not in ("0", "", "False", "false"):
                continue  # augmented clips are not stored in landmarks/ (D-aug)
            rows.append({"uid": row["uid"], "dataset": dataset,
                         "video_path": row["video_path"], "npy_path": row["npy_path"]})
    return rows


def allocate(counts: dict[str, int], n: int) -> dict[str, int]:
    """Largest-remainder allocation of n across datasets (deterministic)."""
    total = sum(counts.values())
    raw = {d: n * c / total for d, c in counts.items()}
    out = {d: int(np.floor(v)) for d, v in raw.items()}
    for d in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[: n - sum(out.values())]:
        out[d] += 1
    return out


def sample_clips(n: int, seed: int,
                 datasets: tuple[str, ...] = GATE_DATASETS) -> list[dict[str, str]]:
    """Proportional-by-dataset sample of clips whose files exist on disk."""
    rng = np.random.default_rng(seed)
    all_rows = {d: load_candidates(d) for d in datasets}
    counts = {d: len(r) for d, r in all_rows.items() if r}
    alloc = allocate(counts, n)
    picked: list[dict[str, str]] = []
    for d, k in alloc.items():
        idx = rng.permutation(len(all_rows[d]))
        taken = 0
        for i in idx:
            if taken >= k:
                break
            row = all_rows[d][int(i)]
            if Path(row["video_path"]).exists() and Path(row["npy_path"]).exists():
                picked.append(row)
                taken += 1
        if taken < k:
            raise SystemExit(f"{d}: only {taken} usable clips (wanted {k})")
    rng.shuffle(picked)
    if len(picked) != n:
        raise SystemExit(f"sample size {len(picked)} != {n}")
    return picked


# --------------------------------------------------------------- comparison ---

def best_offset_mad(ref: np.ndarray, got: np.ndarray) -> tuple[float, int, str]:
    """Mean abs diff of the best sliding alignment when the lengths differ.

    Returns (mad, offset, which) where offset indexes the longer array and
    ``which`` says which array was slid ("ref" when ref is longer).
    """
    if ref.shape[0] >= got.shape[0]:
        longer, shorter, which = ref, got, "ref"
    else:
        longer, shorter, which = got, ref, "got"
    best = float("inf")
    best_off = 0
    span = longer.shape[0] - shorter.shape[0]
    for off in range(span + 1):
        mad = float(np.mean(np.abs(longer[off : off + shorter.shape[0]] - shorter)))
        if mad < best:
            best, best_off = mad, off
    return best, best_off, which


def compare(ref: np.ndarray, got: np.ndarray, threshold: float) -> dict[str, Any]:
    """Diff one extracted array against the stored reference."""
    if got.shape[1] != ref.shape[1] or ref.shape[1] != NUM_TOTAL:
        return {"status": "bad_shape", "mad": None, "passed": False,
                "detail": f"ref {ref.shape} vs got {got.shape}"}
    if np.isnan(ref).any() or np.isnan(got).any() or not np.isfinite(got).all():
        return {"status": "non_finite", "mad": None, "passed": False,
                "detail": f"nan_ref={int(np.isnan(ref).sum())} "
                          f"nan_got={int(np.isnan(got).sum())}"}
    if got.shape == ref.shape:
        mad = float(np.mean(np.abs(got - ref)))
        return {"status": "aligned", "mad": mad, "passed": bool(mad < threshold),
                "offset": 0, "detail": ""}
    mad, off, which = best_offset_mad(ref, got)
    return {"status": "aligned_offset", "mad": mad, "passed": bool(mad < threshold),
            "offset": off, "slid": which,
            "detail": f"len_ref={ref.shape[0]} len_got={got.shape[0]}"}


def evaluate_clip(row: dict[str, str], threshold: float,
                  extract_fn: Callable[[str], np.ndarray]) -> dict[str, Any]:
    """Re-extract one clip and compare with its stored .npy."""
    rec: dict[str, Any] = dict(row)
    t0 = time.perf_counter()
    try:
        ref = np.load(row["npy_path"]).astype(np.float32)
        got = extract_fn(row["video_path"])
    except Exception as exc:  # noqa: BLE001 - one bad clip must not kill the run
        rec.update(status="error", mad=None, passed=False,
                   error=f"{type(exc).__name__}: {exc}",
                   seconds=round(time.perf_counter() - t0, 2))
        return rec
    rec["seconds"] = round(time.perf_counter() - t0, 2)
    rec["n_frames_ref"] = int(ref.shape[0])
    rec["n_frames_got"] = int(got.shape[0])
    cmp_res = compare(ref, got, threshold)
    rec.update(cmp_res)
    if got.shape[0]:
        rec["extract_fps"] = round(got.shape[0] / max(rec["seconds"], 1e-6), 1)
    return rec


def summarize(records: list[dict[str, Any]], threshold: float,
              min_pass: float, min_clips: int,
              legacy_datasets: tuple[str, ...] = LEGACY_DATASETS) -> dict[str, Any]:
    """Gate summary over per-clip records (errors/shape mismatches count as fail).

    The gate denominator is the 03-lineage datasets; legacy-provenance records
    (BDSLW401) are reported per dataset and in the totals but never counted in
    or against the gate.
    """
    gate_records = [r for r in records if r["dataset"] not in legacy_datasets]
    n = len(gate_records)
    passes = [r for r in gate_records if r.get("passed")]
    mads = [r["mad"] for r in gate_records if r.get("mad") is not None]
    pass_rate = len(passes) / n if n else 0.0
    by_ds: dict[str, dict[str, Any]] = {}
    for ds in sorted({r["dataset"] for r in records}):
        sub = [r for r in records if r["dataset"] == ds]
        sub_mads = [r["mad"] for r in sub if r.get("mad") is not None]
        by_ds[ds] = {
            "clips": len(sub),
            "pass": sum(1 for r in sub if r.get("passed")),
            "mean_mad": float(np.mean(sub_mads)) if sub_mads else None,
            "max_mad": float(np.max(sub_mads)) if sub_mads else None,
            "statuses": sorted({r["status"] for r in sub}),
            "in_gate": ds not in legacy_datasets,
        }
    all_mads = [r["mad"] for r in records if r.get("mad") is not None]
    return {
        "n_clips": n,
        "n_pass": len(passes),
        "pass_rate": round(pass_rate, 4),
        "n_clips_all": len(records),
        "pass_rate_all": round(len([r for r in records if r.get("passed")])
                               / len(records), 4) if records else 0.0,
        "mean_mad_all": float(np.mean(all_mads)) if all_mads else None,
        "threshold": threshold,
        "mean_mad": float(np.mean(mads)) if mads else None,
        "median_mad": float(np.median(mads)) if mads else None,
        "max_mad": float(np.max(mads)) if mads else None,
        "n_comparable": len(mads),
        "statuses": {s: sum(1 for r in gate_records if r["status"] == s)
                     for s in sorted({r["status"] for r in gate_records})},
        "legacy_datasets": list(legacy_datasets),
        "by_dataset": by_ds,
        "gate_min_clips": min_clips,
        "gate_min_pass": min_pass,
        "gate_pass": bool(n >= min_clips and pass_rate >= min_pass),
    }


# -------------------------------------------------------------------- bench ---

def bench_live(cfg: dict[str, Any], video_path: str | Path | None,
               n_frames: int) -> dict[str, Any]:
    """Capture + landmark FPS: webcam first, stored video as fallback (§M1)."""
    from ..io.source import VideoFileSource, WebcamSource, bench
    from ..landmarks.extractor import HolisticExtractor

    out: dict[str, Any] = {"frames_target": n_frames}
    extractor = HolisticExtractor()
    try:
        try:
            source_cfg = cfg.get("source", {})
            cam = WebcamSource(
                index=source_cfg.get("webcam_index", "auto"),
                width=int(source_cfg.get("width", 640)),
                height=int(source_cfg.get("height", 480)),
                mirror_preview=bool(source_cfg.get("mirror_preview", True)),
                backend=str(source_cfg.get("backend", "auto") or "auto"),
                prefer=str(source_cfg.get("prefer", "") or ""),
            )
        except RuntimeError as exc:
            out["webcam"] = {"error": str(exc)}
        else:
            with cam:
                out["webcam"] = {"source_fps": cam.fps, "size": list(cam.size),
                                 **bench(cam, extractor.process, n_frames)}

        if video_path is None:
            video_path = _default_bench_video()
        if video_path is not None:
            src = VideoFileSource(video_path)
            with src:
                out["video_fallback"] = {
                    "video": str(video_path), "source_fps": src.fps,
                    **bench(src, extractor.process, n_frames),
                }
    finally:
        extractor.close()

    cam_fps = out.get("webcam", {}).get("fps")
    vid_fps = out.get("video_fallback", {}).get("fps")
    out["webcam_gate_pass"] = bool(cam_fps is not None and cam_fps >= GATE_FPS)
    out["fallback_fps_ge_20"] = bool(vid_fps is not None and vid_fps >= GATE_FPS)
    return out


def _default_bench_video() -> Path | None:
    first = next(iter(load_candidates(GATE_DATASETS[0])), None)
    if first and Path(first["video_path"]).exists():
        return Path(first["video_path"])
    return None


# ------------------------------------------------------------------- output ---

def write_table(parity: dict[str, Any] | None, bench_res: dict[str, Any] | None,
                meta: dict[str, Any]) -> Path:
    lines = [
        "# M1 — landmark parity (app extractor vs stored .npy)",
        "",
        f"Generated by `python -m bdsl_app.eval.parity_landmarks` ({meta['timestamp']}); "
        f"n={meta['n']} sampled clips (proportional by dataset), seed={meta['seed']}, "
        f"threshold={meta['threshold']:g}, "
        f"mediapipe {meta['mediapipe']}, opencv {meta['opencv']}, python {meta['python']}.",
        "",
        "Parity path = `bdsl_app.landmarks.extractor.extract_clip` (verbatim "
        "`scripts/03_extract_landmarks.py` `process_clip`: same model file, options, "
        "`int(frame_idx*1000/fps)` timestamps, NaN interpolation, shoulder normalisation). "
        "Stored arrays are **not** idle-trimmed, so a direct diff is valid; when frame "
        "counts still differ, the shorter array is slid over the longer (best offset).",
        "",
    ]
    if parity is not None:
        lines += [
            "| dataset | in gate | clips | pass (<1e-3) | mean abs diff | max abs diff | statuses |",
            "|---|---|---|---|---|---|---|",
        ]
        for ds, d in parity["by_dataset"].items():
            mean = "-" if d["mean_mad"] is None else f"{d['mean_mad']:.3e}"
            mx = "-" if d["max_mad"] is None else f"{d['max_mad']:.3e}"
            gate = "yes" if d["in_gate"] else "no (legacy 553 provenance)"
            lines.append(f"| {ds} | {gate} | {d['clips']} | {d['pass']}/{d['clips']} "
                         f"| {mean} | {mx} | {', '.join(d['statuses'])} |")
        mean = "-" if parity["mean_mad"] is None else f"{parity['mean_mad']:.3e}"
        mx = "-" if parity["max_mad"] is None else f"{parity['max_mad']:.3e}"
        lines += [
            f"| **gate total** | yes | {parity['n_clips']} | "
            f"{parity['n_pass']}/{parity['n_clips']} "
            f"| {mean} | {mx} | "
            f"{', '.join(f'{k}={v}' for k, v in parity['statuses'].items())} |",
            "",
            f"**Gate** (mean abs diff < {parity['threshold']:g} on ≥ "
            f"{parity['gate_min_pass']:.0%} of ≥ {parity['gate_min_clips']} clips): "
            f"{'PASS' if parity['gate_pass'] else 'FAIL'} — "
            f"pass rate {parity['pass_rate']:.1%} on n={parity['n_clips']} "
            f"(median mad {parity['median_mad']:.3e}, max {parity['max_mad']:.3e}).",
            "",
        ]
        if parity["n_clips_all"] > parity["n_clips"]:
            lines += [
                f"All sampled clips (including legacy): n={parity['n_clips_all']}, "
                f"pass rate {parity['pass_rate_all']:.1%}, "
                f"mean mad {parity['mean_mad_all']:.3e} — reported for information "
                f"only, not part of the gate.",
                "",
            ]
        lines += [
            "Provenance note: `BDSLW401` stored arrays are produced by "
            "`scripts/04_bdslw401_to_144.py` from a **legacy 553-d extraction** "
            "(`raw/BDSLW401/landmarks/*.npy`): missing hands are 0.0 sentinels "
            "(never interpolated by 04) and pose z differs (measured z mad 0.08 "
            "vs a fresh run). They were never produced by `03`, so bit-exact "
            "parity against them is impossible by construction; the gate covers "
            "the `03`-lineage datasets only.",
            "",
        ]
    bench_start = len(lines)
    if bench_res is not None:
        lines += ["## Live FPS bench (capture + landmark)", ""]
        cam = bench_res.get("webcam", {})
        if "error" in cam:
            lines.append(f"- webcam: **unavailable** — {cam['error']}")
        elif cam:
            lines.append(f"- webcam: **{cam['fps']} FPS** processing "
                         f"({cam['frames']} frames, {cam['size'][0]}x{cam['size'][1]}, "
                         f"{bench_res['frames_target']} target)")
        vid = bench_res.get("video_fallback")
        if vid:
            lines.append(f"- video fallback (`{vid['video']}`, source {vid['source_fps']} fps): "
                         f"**{vid['fps']} FPS** processing "
                         f"({vid['frames']} frames)")
        verdict = ("PASS" if bench_res["webcam_gate_pass"]
                   else ("documented fallback: video-file path ≥ 20 FPS; "
                         "webcam unavailable or below gate"
                         if bench_res["fallback_fps_ge_20"] else "FAIL"))
        lines += ["", f"**Gate** (≥ {GATE_FPS:.0f} FPS live): {verdict}.", ""]
    lines += ["Notes:", "- Numbers measured on this machine; see runs JSON for per-clip records.", ""]
    THESIS_TABLES.mkdir(parents=True, exist_ok=True)
    out = THESIS_TABLES / "parity_landmarks.md"
    if parity is None and out.exists():
        # Bench-only rerun: keep the existing parity section, refresh the bench tail.
        old = out.read_text(encoding="utf-8").splitlines()
        cut = next((i for i, ln in enumerate(old)
                    if ln.startswith("## Live FPS bench") or ln.startswith("Notes:")),
                   len(old))
        lines = old[:cut] + lines[bench_start:]
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _versions() -> dict[str, str]:
    import cv2
    import mediapipe

    import sys

    return {"mediapipe": mediapipe.__version__, "opencv": cv2.__version__,
            "python": sys.version.split()[0]}


def main() -> int:
    ap = argparse.ArgumentParser(description="M1 landmark parity + FPS bench")
    ap.add_argument("--n", type=int, default=60, help="clips to sample (gate needs >= 50)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threshold", type=float, default=GATE_THRESHOLD)
    ap.add_argument("--min-pass", type=float, default=GATE_MIN_PASS)
    ap.add_argument("--mode", choices=("both", "parity", "bench"), default="both")
    ap.add_argument("--datasets", default=None,
                    help=f"comma list for the gate sample (default {','.join(GATE_DATASETS)})")
    ap.add_argument("--with-legacy", action="store_true",
                    help="also sample BDSLW401 clips (reported, never in the gate)")
    ap.add_argument("--legacy-n", type=int, default=15,
                    help="number of BDSLW401 clips when --with-legacy")
    ap.add_argument("--bench-frames", type=int, default=150)
    ap.add_argument("--video", default=None, help="video for the FPS fallback bench")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    if args.mode in ("both", "parity") and args.n < GATE_MIN_CLIPS:
        raise SystemExit(f"gate requires >= {GATE_MIN_CLIPS} clips; got --n {args.n}")

    from ..config import load_config

    cfg = load_config(args.config)
    if args.datasets:
        datasets = tuple(d.strip() for d in args.datasets.split(",") if d.strip())
        unknown = [d for d in datasets if d not in ALL_DATASETS]
        if unknown:
            raise SystemExit(f"unknown datasets: {unknown} (choose from {ALL_DATASETS})")
    else:
        datasets = GATE_DATASETS
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed, "n": args.n, "threshold": args.threshold,
        "datasets": list(datasets), "versions": _versions(),
    }

    parity: dict[str, Any] | None = None
    if args.mode in ("both", "parity"):
        from ..landmarks.extractor import extract_clip

        clips = sample_clips(args.n, args.seed, datasets)
        if args.with_legacy and LEGACY_DATASETS[0] not in datasets:
            clips += sample_clips(args.legacy_n, args.seed + 1, LEGACY_DATASETS)
        sampled = sorted({c["dataset"] for c in clips})
        print(f"parity: {len(clips)} clips "
              f"({ {d: sum(1 for c in clips if c['dataset'] == d) for d in sampled} })")
        records: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        for i, row in enumerate(clips, 1):
            rec = evaluate_clip(row, args.threshold, extract_clip)
            records.append(rec)
            mad = "-" if rec.get("mad") is None else f"{rec['mad']:.3e}"
            print(f"  [{i}/{len(clips)}] {row['dataset']}/{row['uid']} "
                  f"{rec['status']} mad={mad} ({rec.get('seconds', '?')}s)")
        parity = summarize(records, args.threshold, args.min_pass, GATE_MIN_CLIPS)
        parity["wall_seconds"] = round(time.perf_counter() - t0, 1)
        result["parity"] = parity
        result["records"] = records
        print(f"parity gate: {'PASS' if parity['gate_pass'] else 'FAIL'} "
              f"(pass {parity['pass_rate']:.1%}, n={parity['n_clips']}, "
              f"mean mad {parity['mean_mad']}, max {parity['max_mad']})")

    bench_res: dict[str, Any] | None = None
    if args.mode in ("both", "bench"):
        bench_res = bench_live(cfg, args.video, args.bench_frames)
        result["bench"] = bench_res
        print(f"bench: {json.dumps(bench_res, indent=1)}")

    runs_dir = REPO_ROOT / "runs"
    runs_dir.mkdir(exist_ok=True)
    json_path = runs_dir / f"parity_landmarks_{stamp}.json"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=1,
                                    default=str), encoding="utf-8")
    print(f"wrote {json_path}")

    table = write_table(parity, bench_res, {
        "timestamp": result["timestamp"], "n": args.n, "seed": args.seed,
        "threshold": args.threshold, **result["versions"],
    })
    print(f"wrote {table}")
    return 0 if (parity is None or parity["gate_pass"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
