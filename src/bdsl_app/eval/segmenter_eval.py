"""Segmenter gate on concatenated val streams — plan §M3 step 3.

Streams are built by concatenating 2–5 val-split clips with 1.5–3 s artificial
idle gaps (plan §M3).  Each clip's **true span** is its video span in the
stream (plan wording: "true clip span"); the idle-trim span
(``segment.tensorize.trim_bounds``, the rule that produced the training data)
is carried alongside as ``gt0/gt1`` for boundary-error calibration
(plan §7.2) and word labelling.

Ground truth labels come from ``phase4/master_index.csv`` (``split == "val"``,
``label_index_global``).  Frames are extracted once per clip with the app's
own live extractor (plan §5 ``Extractor``) and cached under ``runs/m3_frames/``
so calibration and the gate see the identical frames without re-running
MediaPipe.

Two synthetic idle kinds (the val clips contain almost no real idle — measured
mean 0.01–0.28 s/clip, see thesis_docs/demo/progress.md M3):

* ``absent`` — ``vec=None``, no hands detected (hands left the frame).
* ``rest``  — hands present, eased over 0.3 s from the clip's last frame to a
  fixed resting pose (y = 1.2 shoulder-widths, below the signing region).
  The ease-in avoids a one-frame step, which would read as an unrealistically
  large instantaneous wrist speed.

Matching (plan §M3): a detection matches a true span at IoU >= 0.3, greedily
by highest IoU, one-to-one.  ``recall = matched spans / spans``;
``spurious = unmatched detections / detections``.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ..config import REPO_ROOT, load_config
from ..io.source import VideoFileSource
from ..segment import build_segmenter
from ..segment.tensorize import trim_bounds
from ..types import FrameLM, Recognizer, Segment
from .parity_landmarks import load_candidates
from .sample_eval import stratified_sample

BDSL_ROOT = Path(r"F:\BDSL")
BDSL_MASTER = BDSL_ROOT / "phase4" / "master_index.csv"
THESIS_TABLES = REPO_ROOT.parent / "thesis_docs" / "demo" / "tables"
FRAME_CACHE = REPO_ROOT / "runs" / "m3_frames"

ALL_DATASETS = ("BdSLW60", "BDSLW200", "BDSLVW16", "BDSLW401")

IOU_THR = 0.30              # plan §M3: match at IoU >= 0.3
GATE_MIN_RECALL = 0.85      # plan §M3 gate
GATE_MAX_SPURIOUS = 0.15    # plan §M3 gate
GAP_S = (1.5, 3.0)          # plan §M3: 1.5–3 s artificial idle gaps
STREAM_CLIPS = (2, 5)       # plan §M3: 2–5 clips per stream
IDLE_KINDS = ("absent", "rest")

IDLE_FPS = 30.0             # synthetic gap frames are emitted at 30 fps
REST_Y = 1.2                # synthetic rest-pose wrist y (y down, sw units)
REST_RAMP_S = 0.30          # ease-in to rest so no step (phantom speed) arises


# ------------------------------------------------------------------ sampling --
def val_pool() -> pd.DataFrame:
    """Val-split rows with ``video_path``/``npy_path`` attached (all datasets)."""
    if not BDSL_MASTER.exists():
        raise SystemExit(f"missing {BDSL_MASTER}")
    master = pd.read_csv(BDSL_MASTER)
    df = master[master["split"] == "val"].copy()
    paths: dict[str, tuple[str, str]] = {}
    for ds in ALL_DATASETS:
        for row in load_candidates(ds):
            paths[row["uid"]] = (row["video_path"], row["npy_path"])
    keep = df["uid"].isin(paths)
    df = df[keep].reset_index(drop=True)
    df["video_path"] = [paths[u][0] for u in df["uid"]]
    df["npy_path"] = [paths[u][1] for u in df["uid"]]
    return df


def sample_pools(calib_n: int, gate_n: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two disjoint, per-dataset-proportional val samples: (calibration, gate).

    The gate pool is never touched while calibrating, so the M3 gate numbers
    are held out from parameter selection.
    """
    df = val_pool()
    combined = stratified_sample(df, calib_n + gate_n, seed)
    rng = np.random.default_rng(seed + 1)
    share = calib_n / (calib_n + gate_n)
    calib_parts: list[pd.DataFrame] = []
    gate_parts: list[pd.DataFrame] = []
    for _ds, sub in combined.groupby("dataset", sort=False):
        idx = rng.permutation(sub.index.to_numpy())
        k = int(np.floor(len(sub) * share))
        k = min(max(k, 0), len(sub) - 1) if len(sub) > 1 else 0
        calib_parts.append(sub.loc[idx[:k]])
        gate_parts.append(sub.loc[idx[k:]])
    calib = pd.concat(calib_parts).sample(frac=1.0, random_state=seed)
    gate = pd.concat(gate_parts).sample(frac=1.0, random_state=seed + 2)
    return calib.reset_index(drop=True), gate.reset_index(drop=True)


# ---------------------------------------------------------------- extraction --
def _frame_from_arrays(t: float, vec: np.ndarray, hands: np.ndarray) -> FrameLM:
    hand = (bool(hands[0]), bool(hands[1]))
    if np.isnan(vec).all():
        return FrameLM(t=t, vec=None, hands=hand)
    return FrameLM(t=t, vec=vec.astype(np.float32), hands=hand)


def load_frames(row: Any, extractor: Any = None,
                cache_dir: Path = FRAME_CACHE) -> list[FrameLM]:
    """Cached live-extracted frames for one clip (row needs uid/video_path)."""
    uid = str(row["uid"])
    cache = Path(cache_dir) / f"{uid}.npz"
    if cache.exists():
        data = np.load(cache)
        t, vec, hands = data["t"], data["vec"], data["hands"]
        return [_frame_from_arrays(float(t[i]), vec[i], hands[i]) for i in range(len(t))]
    if extractor is None:
        # One landmarker per clip, exactly like extract_clip (M1/M2): a shared
        # instance crashes at a resolution change between videos
        # (measured: SegmentationSmoothingCalculator RET_CHECK 720 vs 480).
        from ..landmarks.extractor import HolisticExtractor
        extractor = HolisticExtractor()
        own = True
    else:
        own = False
    frames: list[FrameLM] = []
    try:
        with VideoFileSource(str(row["video_path"])) as src:
            while True:
                ok, frame, t = src.read()
                if not ok:
                    break
                frames.append(extractor.process(frame, t))
    finally:
        if own:
            extractor.close()
    if not frames:
        raise ValueError(f"decoded zero frames: {row['video_path']}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        t=np.asarray([f.t for f in frames], dtype=np.float64),
        vec=np.stack([np.full(144, np.nan, dtype=np.float32) if f.vec is None
                      else f.vec for f in frames]),
        hands=np.asarray([f.hands for f in frames], dtype=bool),
    )
    return frames


def trim_span(row: Any) -> tuple[float, float]:
    """Idle-trim ground-truth span (seconds, clip-relative) from the stored npy.

    This is the exact rule that produced the training tensors
    (``scripts/08_harmonize.py`` / ``segment.tensorize.trim_bounds``).
    """
    arr = np.load(str(row["npy_path"]))
    b0, b1 = trim_bounds(arr)
    fps = float(row["fps"])
    return b0 / fps, b1 / fps


# ------------------------------------------------------------------- streams --
@dataclass
class StreamClip:
    uid: str
    dataset: str
    label: int
    duration_s: float
    frames: list[FrameLM]       # clip-relative timestamps
    gt0: float                  # trim span, clip-relative
    gt1: float


@dataclass
class Stream:
    frames: list[FrameLM] = field(default_factory=list)
    spans: list[dict[str, Any]] = field(default_factory=list)  # absolute t0/t1


def make_idle(gap_s: float, start_t: float, prev_vec: np.ndarray | None,
              kind: str, fps: float = IDLE_FPS) -> list[FrameLM]:
    """Synthetic gap frames (see module docstring for the two kinds)."""
    n = max(1, int(round(gap_s * fps)))
    if kind == "absent":
        return [FrameLM(t=start_t + i / fps, vec=None, hands=(False, False))
                for i in range(n)]
    if kind != "rest":
        raise ValueError(f"unknown idle kind: {kind!r}")
    rest = np.zeros(144, dtype=np.float32)
    rest[1] = rest[64] = REST_Y
    start = rest if prev_vec is None else np.asarray(prev_vec, dtype=np.float32)
    ramp_n = max(1, int(round(REST_RAMP_S * fps)))
    out: list[FrameLM] = []
    for i in range(n):
        a = min(1.0, (i + 1) / ramp_n)
        vec = ((1.0 - a) * start + a * rest).astype(np.float32)
        out.append(FrameLM(t=start_t + i / fps, vec=vec, hands=(True, True)))
    return out


def make_stream(clips: Sequence[StreamClip], gaps: Sequence[float],
                kind: str) -> Stream:
    """Concatenate clips with the given gaps; spans use the full clip video span."""
    if len(gaps) != max(0, len(clips) - 1):
        raise ValueError("need len(clips)-1 gaps")
    st = Stream()
    offset = 0.0
    for i, c in enumerate(clips):
        st.frames.extend(FrameLM(f.t + offset, f.vec, f.hands) for f in c.frames)
        st.spans.append({"t0": offset, "t1": offset + c.duration_s,
                         "uid": c.uid, "dataset": c.dataset, "label": c.label,
                         "gt0": offset + c.gt0, "gt1": offset + c.gt1})
        offset += c.duration_s
        if i < len(clips) - 1:
            prev = c.frames[-1].vec if c.frames else None
            st.frames.extend(make_idle(gaps[i], offset, prev, kind))
            offset += gaps[i]
    return st


def pack_stream_clips(rows: pd.DataFrame) -> list[StreamClip]:
    """Extract (cached) frames + trim GT for each sampled row."""
    out: list[StreamClip] = []
    for r in rows.to_dict("records"):
        frames = load_frames(r)
        gt0, gt1 = trim_span(r)
        out.append(StreamClip(uid=str(r["uid"]), dataset=str(r["dataset"]),
                              label=int(r["label_index_global"]),
                              duration_s=float(r["duration_s"]),
                              frames=frames, gt0=gt0, gt1=gt1))
    return out


def partition_streams(clips: Sequence[StreamClip], seed: int,
                      idle: str) -> list[tuple[Stream, float]]:
    """Shuffle clips into streams of 2–5 with 1.5–3 s gaps (plan §M3).

    Returns ``(stream, mean_gap)`` pairs; ``mean_gap`` is recorded so the run
    JSON shows the actual gaps used (drawn from ``GAP_S``).
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(clips))
    out: list[tuple[Stream, float]] = []
    pos = 0
    n = len(clips)
    while n - pos >= STREAM_CLIPS[0]:
        max_k = min(STREAM_CLIPS[1], n - pos)
        k = int(rng.integers(STREAM_CLIPS[0], max_k + 1))
        group = [clips[int(j)] for j in order[pos:pos + k]]
        pos += k
        gaps = [float(rng.uniform(*GAP_S)) for _ in range(k - 1)]
        out.append((make_stream(group, gaps, idle),
                    float(np.mean(gaps)) if gaps else 0.0))
    return out


# ------------------------------------------------------------------ matching --
def iou(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = (a1 - a0) + (b1 - b0) - inter
    return inter / union if union > 0.0 else 0.0


def match_segments(dets: Sequence[tuple[float, float]],
                   spans: Sequence[dict[str, Any]],
                   thr: float = IOU_THR) -> tuple[list[tuple[int, int, float]],
                                                  list[int], list[int]]:
    """Greedy one-to-one matching by descending IoU (plan §M3 IoU >= 0.3).

    Returns ``(matches: [(det_idx, span_idx, iou)], spurious_det_idx,
    missed_span_idx)``.
    """
    pairs = []
    for di, (d0, d1) in enumerate(dets):
        for si, sp in enumerate(spans):
            v = iou(d0, d1, float(sp["t0"]), float(sp["t1"]))
            if v >= thr:
                pairs.append((v, di, si))
    pairs.sort(reverse=True)
    used_d: set[int] = set()
    used_s: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for v, di, si in pairs:
        if di in used_d or si in used_s:
            continue
        used_d.add(di)
        used_s.add(si)
        matches.append((di, si, v))
    spurious = [i for i in range(len(dets)) if i not in used_d]
    missed = [i for i in range(len(spans)) if i not in used_s]
    return matches, spurious, missed


@dataclass
class Counts:
    spans: int = 0
    dets: int = 0
    matched: int = 0
    spurious: int = 0

    @property
    def recall(self) -> float:
        return self.matched / self.spans if self.spans else 0.0

    @property
    def spurious_rate(self) -> float:
        return self.spurious / self.dets if self.dets else 0.0

    @property
    def precision(self) -> float:
        return 1.0 - self.spurious_rate

    def add(self, spans: int, dets: int, matched: int, spurious: int) -> None:
        self.spans += spans
        self.dets += dets
        self.matched += matched
        self.spurious += spurious

    def as_dict(self) -> dict[str, Any]:
        return {"spans": self.spans, "detections": self.dets,
                "matched": self.matched, "spurious": self.spurious,
                "recall": round(self.recall, 4),
                "spurious_rate": round(self.spurious_rate, 4),
                "precision": round(self.precision, 4)}


def segment_stream(cfg: dict[str, Any], stream: Stream) -> list[Segment]:
    """Run the configured segmenter over one stream's frames (fresh state)."""
    seg = build_segmenter(cfg)
    out: list[Segment] = []
    for f in stream.frames:
        out.extend(seg.push(f))
    out.extend(seg.flush())
    return out


def ensure_frames(rows: Any) -> None:
    """Fill the frame cache for every row that does not have it yet.

    Each clip gets its own landmarker (see ``load_frames``).
    """
    for r in rows:
        uid = r["uid"] if isinstance(r, dict) else r.uid
        if not (FRAME_CACHE / f"{uid}.npz").exists():
            load_frames(r)


# --------------------------------------------------------------------- gate --
def run_gate(cfg: dict[str, Any], gate_rows: pd.DataFrame, seed: int,
             idle_kinds: Sequence[str] = IDLE_KINDS,
             recognizer: Recognizer | None = None) -> dict[str, Any]:
    """Segment + match every gate stream; optionally score word correctness.

    Both idle kinds reuse the same ``seed``, so stream membership and gaps are
    identical and the two runs differ only in gap content.
    """
    clips = pack_stream_clips(gate_rows)
    per_kind: dict[str, Any] = {}
    word_rows: list[dict[str, Any]] = []
    t_wall = time.perf_counter()
    for kind in idle_kinds:
        counts = Counts()
        n_streams = 0
        gaps: list[float] = []
        for stream, mean_gap in partition_streams(clips, seed, kind):
            n_streams += 1
            gaps.append(mean_gap)
            dets = segment_stream(cfg, stream)
            matches, spurious, _missed = match_segments(
                [(d.t_start, d.t_end) for d in dets], stream.spans)
            counts.add(len(stream.spans), len(dets), len(matches), len(spurious))
            if recognizer is not None:
                for di, si, v in matches:
                    det, sp = dets[di], stream.spans[si]
                    _a, _b, ens = recognizer.predict(det)
                    top1 = int(ens.topk[0][0])
                    word_rows.append(
                        {"idle": kind, "dataset": sp["dataset"], "uid": sp["uid"],
                         "label": int(sp["label"]), "top1": top1,
                         "correct": bool(top1 == int(sp["label"])),
                         "iou": round(float(v), 4),
                         "p1": round(float(ens.topk[0][1]), 4)})
        per_kind[kind] = {**counts.as_dict(), "streams": n_streams,
                          "mean_gap_s": round(float(np.mean(gaps)), 3) if gaps else 0.0,
                          "gate_pass": bool(counts.recall >= GATE_MIN_RECALL
                                            and counts.spurious_rate <= GATE_MAX_SPURIOUS)}

    words: dict[str, Any] = {}
    if word_rows:
        dfw = pd.DataFrame(word_rows)
        for kind, sub in dfw.groupby("idle"):
            per_ds = {ds: {"n": int(len(g)), "acc": round(float(g["correct"].mean()), 4)}
                      for ds, g in sub.groupby("dataset")}
            words[str(kind)] = {
                "n_matched": int(len(sub)),
                "top1_acc": round(float(sub["correct"].mean()), 4),
                "per_dataset": per_ds}
    return {"per_idle": per_kind, "words": words,
            "wall_s": round(time.perf_counter() - t_wall, 1)}


def write_gate_table(res: dict[str, Any], meta: dict[str, Any]) -> Path:
    """Markdown gate table -> thesis_docs/demo/tables/segmenter_gate.md."""
    THESIS_TABLES.mkdir(parents=True, exist_ok=True)
    path = THESIS_TABLES / "segmenter_gate.md"
    lines = [
        "# M3 segmenter gate — concatenated val streams",
        "",
        f"- pools seed {meta['pool_seed']}: calibration n={meta['calib_n']}, "
        f"gate n={meta['gate_n']} (disjoint); stream seed {meta['stream_seed']}",
        f"- streams: 2–5 clips, gaps 1.5–3 s (plan §M3); frame cache "
        f"`{FRAME_CACHE}`; run `{meta['run_id']}`",
        f"- match: IoU ≥ {IOU_THR:.2f}, greedy one-to-one; "
        f"gate: recall ≥ {GATE_MIN_RECALL:.0%}, spurious ≤ {GATE_MAX_SPURIOUS:.0%}",
        f"- segmenter config: `{json.dumps(meta['segmenter'], sort_keys=True)}`",
        "",
        "| idle kind | streams | spans | detections | matched | spurious | "
        "recall | spurious rate | gate |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for kind, r in res["per_idle"].items():
        verdict = "PASS" if r["gate_pass"] else "FAIL"
        lines.append(f"| {kind} | {r['streams']} | {r['spans']} | {r['detections']} | "
                     f"{r['matched']} | {r['spurious']} | {r['recall']:.3f} | "
                     f"{r['spurious_rate']:.3f} | {verdict} |")
    lines += ["", "## Word correctness (ensemble top-1 on matched segments)", ""]
    if res["words"]:
        lines += ["| idle kind | matched | top-1 acc | per dataset (n / acc) |",
                  "|---|---|---|---|"]
        for kind, w in res["words"].items():
            per = ", ".join(f"{ds} {v['n']}/{v['acc']:.3f}"
                            for ds, v in sorted(w["per_dataset"].items()))
            lines.append(f"| {kind} | {w['n_matched']} | {w['top1_acc']:.3f} | {per} |")
    else:
        lines.append("not measured (recognizer not run).")
    lines += ["", f"Measured {meta['run_id']}; source JSON `runs/{meta['run_id']}.json` "
                  "(git-ignored).", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m bdsl_app.eval.segmenter_eval",
        description="M3 gate: segmenter recall/spurious on concatenated val streams.")
    p.add_argument("--pool-seed", type=int, default=7)
    p.add_argument("--calib-n", type=int, default=240)
    p.add_argument("--gate-n", type=int, default=160)
    p.add_argument("--stream-seed", type=int, default=202)
    p.add_argument("--idle", choices=(*IDLE_KINDS, "both"), default="both")
    p.add_argument("--no-words", action="store_true",
                   help="skip model inference (segmentation only)")
    p.add_argument("--config", default=None)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    _calib, gate = sample_pools(args.calib_n, args.gate_n, args.pool_seed)
    print(f"gate pool: {len(gate)} clips "
          f"({gate['dataset'].value_counts().to_dict()})")
    ensure_frames(gate.to_dict("records"))

    recognizer: Recognizer | None = None
    if not args.no_words:
        from ..models.ensemble import build_recognizer
        recognizer = build_recognizer(cfg)

    kinds = IDLE_KINDS if args.idle == "both" else (args.idle,)
    res = run_gate(cfg, gate, args.stream_seed, kinds, recognizer)

    run_id = time.strftime("segmenter_gate_%Y%m%d_%H%M%S")
    seg_cfg = {k: cfg["segmenter"][k] for k in sorted(cfg["segmenter"])
               if k != "sliding"}
    meta = {"run_id": run_id, "pool_seed": args.pool_seed,
            "calib_n": len(_calib), "gate_n": len(gate),
            "stream_seed": args.stream_seed, "segmenter": seg_cfg}
    out_json = REPO_ROOT / "runs" / f"{run_id}.json"
    out_json.parent.mkdir(exist_ok=True)
    out_json.write_text(json.dumps({"meta": meta, "result": res}, indent=2),
                        encoding="utf-8")
    table = write_gate_table(res, meta)
    print(json.dumps(res["per_idle"], indent=2))
    print(f"wrote {out_json} and {table}")
    ok = all(r["gate_pass"] for r in res["per_idle"].values())
    print("GATE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
