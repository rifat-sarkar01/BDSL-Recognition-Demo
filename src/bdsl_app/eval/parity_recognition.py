"""M2 gate: recognition parity (app pipeline vs offline) on raw test videos.

Plan §M2:
    "≥ 500 stratified raw test-split videos → app extractor → tensorize →
     A, B, ensemble → top-1/top-5.  Compare ``resample_to_fps: null`` vs ``30``
     and keep the better one."
    Gate: "app top-1 within ~2 pts of offline (A 72.6, B 71.3, ensemble 74.0,
     using the same sampling basis).  If not, fix preprocessing before anything
     else."

"Same sampling basis" is taken literally (decision DEMO-009, recorded before
the run):

* **sample** — stratified proportional-by-dataset over ``split == test`` in
  ``phase4/master_index.csv`` (seed 42, the same ``stratified_sample`` the M0
  gate used, so the sample basis matches M0/§3);
* **offline baseline** — the *same* clips through the stored
  ``phase4/tensors/<ds>/<uid>.npy`` (float16 → float32) front-aligned with
  ``sample_eval.realign`` / ``clamp_len``.  Δ(app − offline) therefore isolates
  the app's extraction + tensorize from sampling noise;
* **frozen full-set reference** (72.60 / 71.26 / 74.01 TTA) is reported for
  context from the tuned runs' ``metrics.json`` and ``results_tuned.json``.

Per clip: ``extract_clip`` (the bit-exact ``03`` path proven in M1) →
``segment.tensorize`` (08_harmonize trim → resample → front-align → ±6) →
``gcn_joint`` / ``gcn_fused`` softmax (+ flip-TTA basis) → ensemble = mean.

BDSLW401 is sampled and scored like every other dataset, but its results are
also broken out: its stored tensors come from the legacy 553-d extraction
(DEMO-007), so the app re-extracts those clips on a different basis than the
model was trained on.  The gate verdict is stated for the whole sample
(plan-literal) **and** for the 03-lineage subset (BdSLW60/BDSLW200/BDSLVW16).

Run:
    python -m bdsl_app.eval.parity_recognition --n 500

Writes ``runs/parity_recognition_<stamp>.json`` and
``thesis_docs/demo/tables/parity.md``.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..config import REPO_ROOT, get_cfg, load_config
from ..landmarks.normalize import NUM_TOTAL
from ..models.defs.flip import flip_144
from ..models.ensemble import mean_probs
from ..models.registry import load_models, predict_probs
from ..segment.tensorize import tensorize
from .parity_landmarks import load_candidates
from .sample_eval import (
    clamp_len,
    reference_metrics,
    realign,
    score,
    stratified_sample,
)

BDSL_ROOT = Path(r"F:\BDSL")
BDSL_MASTER = BDSL_ROOT / "phase4" / "master_index.csv"
BDSL_TENSORS = BDSL_ROOT / "phase4" / "tensors"
TUNED_RESULTS = BDSL_ROOT / "kaggle_outputs" / "tuned_outputs" / "results_tuned.json"
THESIS_TABLES = REPO_ROOT.parent / "thesis_docs" / "demo" / "tables"

ALL_DATASETS = ("BdSLW60", "BDSLW200", "BDSLVW16", "BDSLW401")
# 03-lineage datasets (DEMO-007): stored tensors built by 03 + 08_harmonize.
LINEAGE_DATASETS = ("BdSLW60", "BDSLW200", "BDSLVW16")

# resample mode name -> tensor.resample_to_fps value (config: null | 30)
MODES_AVAILABLE = {"null": None, "30": 30.0}
MODE_ORDER = ("null", "30")
MODEL_NAMES = ("gcn_joint", "gcn_fused", "ensemble")
BASES = ("tta", "no_tta")          # TTA first: it is the headline basis (DEMO-005)

GATE_MIN_N = 500                   # plan §M2: ≥ 500 raw test videos
GATE_MAX_DELTA_PTS = 2.0           # plan §M2: "within ~2 pts of offline"
PRIMARY_BASIS = "tta"              # 72.6 / 71.3 / 74.0 are *_tta sets


# ---------------------------------------------------------------- sampling ---

def load_video_paths(datasets: tuple[str, ...]) -> dict[tuple[str, str], str]:
    """``(dataset, uid) -> video_path`` from the accepted manifests (no aug clips)."""
    out: dict[tuple[str, str], str] = {}
    for ds in datasets:
        for row in load_candidates(ds):
            out[(ds, row["uid"])] = row["video_path"]
    return out


def sample_rows(n: int, seed: int, datasets: tuple[str, ...],
                video_paths: dict[tuple[str, str], str]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Stratified test-split sample whose video **and** stored tensor exist.

    Returns the sample (with ``video_path``/``tensor_path`` attached) and the
    number of rows dropped per reason.
    """
    if not BDSL_MASTER.exists():
        raise SystemExit(f"missing {BDSL_MASTER} (see data/README.md)")
    master = pd.read_csv(BDSL_MASTER)
    df = master[(master["split"] == "test") & master["dataset"].isin(list(datasets))]
    dropped_no_video = 0
    dropped_no_tensor = 0
    keep_mask: list[bool] = []
    for r in df.itertuples(index=False):
        if (r.dataset, r.uid) not in video_paths:
            dropped_no_video += 1
            keep_mask.append(False)
        elif not (BDSL_TENSORS / r.dataset / f"{r.uid}.npy").exists():
            dropped_no_tensor += 1
            keep_mask.append(False)
        else:
            keep_mask.append(True)
    df = df[np.asarray(keep_mask, dtype=bool)].reset_index(drop=True)
    if len(df) < n:
        raise SystemExit(f"only {len(df)} usable test clips in {datasets}, cannot sample {n}")
    rows = stratified_sample(df, n, seed)
    rows = rows.copy()
    rows["video_path"] = [video_paths[(d, u)] for d, u in zip(rows["dataset"], rows["uid"])]
    rows["tensor_path"] = [str(BDSL_TENSORS / d / f"{u}.npy")
                           for d, u in zip(rows["dataset"], rows["uid"])]
    return rows, {"no_video": dropped_no_video, "no_tensor": dropped_no_tensor}


def video_fps(path: str | Path) -> float:
    """Native fps with the same fallback as scripts/03 (``or 30.0``)."""
    from ..io.source import VideoFileSource

    with VideoFileSource(path) as src:
        return src.fps


# --------------------------------------------------------------- extraction ---

def extract_all(rows: pd.DataFrame, modes: tuple[str, ...], t_len: int,
                progress_every: int = 10) -> dict[str, Any]:
    """App path (extract_clip → tensorize per mode) + offline stored tensors.

    One MediaPipe pass per clip; both resample modes and the offline baseline
    are derived from it.  A failed clip is recorded and dropped from every
    source so the comparisons stay aligned.
    """
    from ..landmarks.extractor import extract_clip

    n = len(rows)
    app_x: dict[str, list[np.ndarray]] = {m: [] for m in modes}
    app_len: dict[str, list[int]] = {m: [] for m in modes}
    off_x: list[np.ndarray] = []
    off_len: list[int] = []
    y: list[int] = []
    datasets: list[str] = []
    uids: list[str] = []
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for i, r in enumerate(rows.itertuples(index=False), 1):
        rec: dict[str, Any] = {"uid": r.uid, "dataset": r.dataset}
        t0 = time.perf_counter()
        try:
            arr = extract_clip(r.video_path)
            fps = video_fps(r.video_path)
            stored = np.load(r.tensor_path).astype(np.float32)
            if stored.shape != (t_len, NUM_TOTAL):
                raise ValueError(f"stored tensor shape {stored.shape}")
            for m in modes:
                x, n_valid = tensorize(arr, fps, length=t_len,
                                       resample_to_fps=MODES_AVAILABLE[m])
                app_x[m].append(x)
                app_len[m].append(n_valid)
            off_x.append(realign(stored, r.trimmed_len))
            off_len.append(clamp_len(r.trimmed_len, t_len))
            y.append(int(r.label_index_global))
            datasets.append(r.dataset)
            uids.append(r.uid)
        except Exception as exc:  # noqa: BLE001 - one bad clip must not kill the run
            err = {**rec, "status": "error",
                   "error": f"{type(exc).__name__}: {exc}",
                   "seconds": round(time.perf_counter() - t0, 2)}
            records.append(err)
            errors.append(err)
            print(f"  [{i}/{n}] {r.dataset}/{r.uid} ERROR {err['error']}", flush=True)
            continue
        rec.update(status="ok", fps=round(float(fps), 3),
                   n_frames=int(arr.shape[0]),
                   trimmed_len=int(r.trimmed_len),
                   seconds=round(time.perf_counter() - t0, 2))
        for m in modes:
            rec[f"n_valid_{m}"] = int(app_len[m][-1])
        records.append(rec)
        if i % progress_every == 0 or i == n:
            elapsed = time.perf_counter() - t_start
            rate = i / elapsed if elapsed else 0.0
            eta = (n - i) / rate if rate else 0.0
            print(f"  [{i}/{n}] ok={len(y)} err={len(errors)} "
                  f"{rate:.2f} clip/s eta={eta/60:.1f} min", flush=True)

    wall = time.perf_counter() - t_start
    ok_secs = [r["seconds"] for r in records if r.get("status") == "ok"]
    return {
        "app_x": {m: np.stack(app_x[m]) for m in modes},
        "app_len": {m: np.asarray(app_len[m], dtype=np.int64) for m in modes},
        "offline_x": np.stack(off_x),
        "offline_len": np.asarray(off_len, dtype=np.int64),
        "y": np.asarray(y, dtype=np.int64),
        "datasets": np.asarray(datasets),
        "uids": uids,
        "records": records,
        "extraction": {
            "wall_seconds": round(wall, 1),
            "n_ok": len(y),
            "n_error": len(errors),
            "errors": errors,
            "mean_clip_seconds": round(float(np.mean(ok_secs)), 3) if ok_secs else None,
            "mean_extract_fps": round(float(np.mean([r["n_frames"] / r["seconds"]
                                                     for r in records
                                                     if r.get("status") == "ok"
                                                     and r.get("seconds")])), 2)
            if ok_secs else None,
        },
    }


# ----------------------------------------------------------------- scoring ---

def predict_sources(models: dict[str, Any], xs: dict[str, np.ndarray],
                    lens: dict[str, np.ndarray], batch_size: int,
                    flip_tta: bool) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """``source -> model -> basis -> (N, 550) probs`` (+ the ensemble member)."""
    out: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for src, x in xs.items():
        by_model: dict[str, dict[str, np.ndarray]] = {}
        for name, model in models.items():
            probs = predict_probs(model, x, lens[src], batch_size=batch_size)
            entry = {"no_tta": probs}
            if flip_tta:
                x_flip = np.stack([flip_144(row) for row in x])
                probs_f = predict_probs(model, x_flip, lens[src], batch_size=batch_size)
                entry["tta"] = (probs + probs_f) / np.float32(2.0)
            by_model[name] = entry
        out[src] = by_model
    return out


def add_ensemble(pred: dict[str, dict[str, dict[str, np.ndarray]]]) -> None:
    """D3: ensemble = mean of the two members' probabilities, per basis."""
    for src, by_model in pred.items():
        for basis in list(by_model.get("gcn_joint", {})):
            by_model.setdefault("ensemble", {})[basis] = mean_probs(
                by_model["gcn_joint"][basis], by_model["gcn_fused"][basis])


def collect_scores(pred: dict[str, dict[str, dict[str, np.ndarray]]],
                   y: np.ndarray, datasets: np.ndarray,
                   lineage: tuple[str, ...] = LINEAGE_DATASETS) -> dict[str, Any]:
    """Score every source overall, on the 03-lineage subset and per dataset."""
    lineage_mask = np.isin(datasets, list(lineage))
    out: dict[str, Any] = {}
    for src, by_model in pred.items():
        available = tuple(b for b in BASES
                          if b in next(iter(by_model.values())))
        src_scores: dict[str, Any] = {"all": {}, "lineage": {}, "by_dataset": {}}
        for basis in available:
            src_scores["all"][basis] = {
                m: score(by_model[m][basis], y) for m in MODEL_NAMES}
            if lineage_mask.any():
                src_scores["lineage"][basis] = {
                    m: score(by_model[m][basis][lineage_mask], y[lineage_mask])
                    for m in MODEL_NAMES}
        for ds in sorted(set(datasets.tolist())):
            mask = datasets == ds
            src_scores["by_dataset"][ds] = {
                basis: {m: score(by_model[m][basis][mask], y[mask])
                        for m in MODEL_NAMES}
                for basis in available}
        out[src] = src_scores
    return out


def frozen_references() -> dict[str, Any]:
    """Offline full-set numbers, by model and TTA basis (INPUTS §1, facts §4)."""
    frozen: dict[str, Any] = {}
    for name in ("gcn_joint", "gcn_fused"):
        try:
            ref = reference_metrics(name)
        except OSError:                      # foreign clone without the corpus
            frozen[name] = {"source": f"metrics.json for {name} [MISSING]",
                            "tta": None, "no_tta": None}
            continue
        frozen[name] = {
            "source": ref["source"],
            "tta": ref["sets"]["test_tta"],
            "no_tta": ref["sets"]["test"],
        }
    if TUNED_RESULTS.exists():
        data = json.loads(TUNED_RESULTS.read_text(encoding="utf-8"))
        ens = data["ensembles"]["gcn_fused+gcn_joint"]["test"]
        frozen["ensemble"] = {
            "source": str(TUNED_RESULTS),
            # results_tuned.json stores the probability-averaged flip-TTA
            # ensemble only (facts §4 note (ii)); no non-TTA ensemble was published.
            "tta": {k: ens[k] for k in ("n", "top1", "top5", "macro_f1")
                    if k in ens} | {"per_dataset": ens.get("per_dataset")},
            "no_tta": None,
        }
    else:
        frozen["ensemble"] = {"source": f"{TUNED_RESULTS} [MISSING]",
                              "tta": None, "no_tta": None}
    return frozen


# -------------------------------------------------------------------- gate ---

def scope_gate(app: dict[str, Any], offline: dict[str, Any],
               max_delta_pts: float = GATE_MAX_DELTA_PTS,
               primary_basis: str = PRIMARY_BASIS) -> dict[str, Any]:
    """Per-model Δ(app − offline) in points for one scope and both bases.

    ``app``/``offline`` are ``score()`` dicts keyed by model inside
    ``scores[...]["all" | "lineage"][basis]``.  ``primary_basis`` is the basis
    the gate verdict is stated on (``tta`` normally, ``no_tta`` with ``--no-tta``).
    """
    out: dict[str, Any] = {"max_delta_pts": max_delta_pts, "bases": {}}
    for basis in BASES:
        if basis not in app or basis not in offline:
            continue
        models: dict[str, Any] = {}
        for m in MODEL_NAMES:
            a = float(app[basis][m]["top1"])
            o = float(offline[basis][m]["top1"])
            delta = round(100.0 * (a - o), 2)      # decide on the reported number
            models[m] = {"app_top1": round(a, 6), "offline_top1": round(o, 6),
                         "delta_pts": delta,
                         "within_max_delta": bool(abs(delta) <= max_delta_pts)}
        out["bases"][basis] = {
            "models": models,
            "pass": all(v["within_max_delta"] for v in models.values()),
        }
    primary = out["bases"].get(primary_basis, {})
    out["primary_basis"] = primary_basis
    out["pass"] = bool(primary.get("pass"))
    return out


def choose_mode(scores: dict[str, Any], bases: tuple[str, ...] = BASES) -> str:
    """Mode with the best ensemble top-1 (tie → the training basis, 30 fps)."""
    basis = PRIMARY_BASIS if PRIMARY_BASIS in bases else bases[0]
    best, best_key = None, (-1.0, False)
    for mode in MODE_ORDER:
        if mode not in scores:
            continue
        top1 = scores[mode]["all"][basis]["ensemble"]["top1"]
        key = (float(top1), mode == "30")
        if key > best_key:
            best, best_key = mode, key
    if best is None:
        raise ValueError("no scored resample mode")
    return best


# ------------------------------------------------------------------ output ---

def _fmt(v: float | None, spec: str = ".4f") -> str:
    return "-" if v is None else format(v, spec)


def write_table(res: dict[str, Any]) -> Path:
    """Write thesis_docs/demo/tables/parity.md from the run's results dict."""
    gate = res["gate"]
    chosen = res["chosen_mode"]
    modes: list[str] = res["modes"]
    primary = gate["primary_basis"]
    scores = res["scores"]
    offline = scores["offline"]["all"]
    frozen = res["frozen"]
    basis_label = {"tta": "TTA", "no_tta": "no TTA"}

    mode_hdr = " | ".join(f"app `{m}`" for m in modes)
    delta_hdr = " | ".join(f"Δ `{m}` − offline" for m in modes)
    n_cols = 5 + 2 * len(modes)
    lines = [
        "# M2 — recognition parity (app pipeline vs offline, raw test videos)",
        "",
        f"Generated by `python -m bdsl_app.eval.parity_recognition` "
        f"({res['timestamp']}); n={res['n_ok']} usable clips of {res['n_target']} sampled "
        f"(stratified proportional by dataset, seed={res['seed']}), "
        f"datasets={', '.join(res['datasets'])}, resample modes "
        f"{', '.join(f'`{m}`' for m in modes)}, flip-TTA "
        f"{'reported on both bases' if res['flip_tta'] else 'off (no TTA only)'}, "
        f"torch_threads={res['torch_threads']}, python {res['versions']['python']}, "
        f"mediapipe {res['versions']['mediapipe']}, opencv {res['versions']['opencv']}.",
        "",
        "Pipeline = `landmarks.extractor.extract_clip` (the bit-exact `03` path, M1) → "
        "`segment.tensorize` (`08_harmonize` idle-trim → optional resample → front-align "
        "to 128 → clamp ±6) → `gcn_joint` / `gcn_fused` softmax → ensemble = mean of the two "
        "(decision D3). **Offline baseline = the same clips through the stored "
        "`phase4/tensors`** (float16 → float32, front-aligned with `sample_eval.realign` / "
        "`clamp_len`), so Δ isolates the app's extraction + tensorize from sampling noise. "
        "Frozen full-set values are context only (computed on other clips).",
        "",
        "## Top-1",
        "",
        f"| model | basis | offline (same sample) | {mode_hdr} | {delta_hdr} | "
        f"frozen full set | Δ `{chosen}` − frozen |",
        "|" + "|".join(["---"] * n_cols) + "|",
    ]
    for m in MODEL_NAMES:
        for basis in BASES:
            if basis not in offline or any(basis not in scores[mo]["all"] for mo in modes):
                continue
            o = float(offline[basis][m]["top1"])
            vals = [float(scores[mo]["all"][basis][m]["top1"]) for mo in modes]
            deltas = [100.0 * (v - o) for v in vals]
            fz = frozen[m].get(basis)
            fz_v = float(fz["top1"]) if fz else None
            fz_d = 100.0 * (vals[modes.index(chosen)] - fz_v) if fz_v is not None else None
            row = ([m, basis_label[basis], f"{o:.4f}"]
                   + [f"{v:.4f}" for v in vals]
                   + [f"{d:+.2f}" for d in deltas]
                   + [_fmt(fz_v), _fmt(fz_d, "+.2f")])
            lines.append("| " + " | ".join(row) + " |")

    lines += [
        "",
        "## Top-5",
        "",
        f"| model | basis | offline (same sample) | {mode_hdr} | Δ `{chosen}` − offline |",
        "|" + "|".join(["---"] * (4 + len(modes))) + "|",
    ]
    for m in MODEL_NAMES:
        for basis in BASES:
            if basis not in offline or any(basis not in scores[mo]["all"] for mo in modes):
                continue
            o = float(offline[basis][m]["top5"])
            vals = [float(scores[mo]["all"][basis][m]["top5"]) for mo in modes]
            d = 100.0 * (vals[modes.index(chosen)] - o)
            row = ([m, basis_label[basis], f"{o:.4f}"]
                   + [f"{v:.4f}" for v in vals] + [f"{d:+.2f}"])
            lines.append("| " + " | ".join(row) + " |")

    lines += [
        "",
        f"## Per dataset (mode `{chosen}`, TTA basis)",
        "",
        "| dataset | n | joint offline | joint app | Δ | fused offline | fused app | Δ | "
        "ensemble offline | ensemble app | Δ | ensemble offline full set |",
        "|" + "|".join(["---"] * 12) + "|",
    ]
    by_ds = scores["offline"]["by_dataset"]
    app_ds = scores[chosen]["by_dataset"]
    ens_frozen = frozen["ensemble"].get("tta") or {}
    per_ds_frozen = ens_frozen.get("per_dataset") or {}
    for ds in sorted(by_ds):
        if "tta" not in by_ds[ds]:
            continue
        n = int(by_ds[ds]["tta"]["gcn_joint"]["n"])
        cells: list[str] = []
        for m in MODEL_NAMES:
            o = float(by_ds[ds]["tta"][m]["top1"])
            a = float(app_ds[ds]["tta"][m]["top1"])
            cells += [f"{o:.4f}", f"{a:.4f}", f"{100.0 * (a - o):+.2f}"]
        full = per_ds_frozen.get(ds, {}).get("top1")
        lines.append(f"| {ds} | {n} | " + " | ".join(cells) + " | "
                     + _fmt(None if full is None else float(full)) + " |")

    primary_models = gate["scope_all"]["bases"][primary]["models"]
    lines += [
        "",
        "## Gate",
        "",
        f"**Gate** (app top-1 within {GATE_MAX_DELTA_PTS:g} pts of offline on the same "
        f"sample, basis `{primary}`, mode `{chosen}`): "
        f"{'**PASS**' if gate['pass'] else '**FAIL**'} — "
        + "; ".join(f"{m} Δ {primary_models[m]['delta_pts']:+.2f} pts"
                    for m in MODEL_NAMES)
        + f" (n={res['n_ok']}).",
        "",
    ]
    lin = gate.get("scope_lineage")
    if lin and primary in lin.get("bases", {}):
        lm = lin["bases"][primary]["models"]
        lines += [
            f"03-lineage subset ({', '.join(LINEAGE_DATASETS)}, n={lin['n']}): "
            + "; ".join(f"{m} Δ {lm[m]['delta_pts']:+.2f} pts" for m in MODEL_NAMES)
            + f" — {'PASS' if lin['pass'] else 'FAIL'} at the same "
            f"±{GATE_MAX_DELTA_PTS:g} pts.",
            "",
        ]
    if gate.get("reason"):
        lines += [f"Reason: {gate['reason']}", ""]

    lines += [
        "Notes:",
        "- Δ columns are percentage points (app minus offline / frozen).",
        "- The stored tensors are float16 (`08_harmonize.py` save); the app keeps float32, so "
        "the offline baseline differs from the app tensor by float16 rounding alone — only "
        "borderline clips can flip.",
        "- Frozen full set = tuned-run `metrics.json` `sets.test*` for the single models and "
        "`results_tuned.json` `ensembles['gcn_fused+gcn_joint'].test` for the ensemble "
        f"({frozen['ensemble']['source']}); those ensembles are TTA probability averages "
        "(facts §4) — no non-TTA ensemble was published, so that cell is `-`.",
        "- BDSLW401's stored tensors come from the legacy 553-d extraction (DEMO-007): its app "
        "column re-extracts the video with `03`, a different basis than the models trained on.",
        "- Per-clip records and every score above: `runs/parity_recognition_*.json`.",
        "",
    ]
    THESIS_TABLES.mkdir(parents=True, exist_ok=True)
    out = THESIS_TABLES / "parity.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _versions() -> dict[str, str]:
    import cv2
    import mediapipe
    import sys

    return {"mediapipe": mediapipe.__version__, "opencv": cv2.__version__,
            "python": sys.version.split()[0]}


# -------------------------------------------------------------------- main ---

def main() -> int:
    ap = argparse.ArgumentParser(description="M2 recognition parity gate")
    ap.add_argument("--n", type=int, default=GATE_MIN_N,
                    help="clips to sample (gate needs >= 500)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--datasets", default=",".join(ALL_DATASETS),
                    help="comma list of datasets to sample from")
    ap.add_argument("--resample", default="null,30",
                    help="comma list of resample modes to compare (null,30)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--no-tta", action="store_true",
                    help="skip the flip-TTA basis (faster; gate then uses no TTA)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    datasets = tuple(d.strip() for d in args.datasets.split(",") if d.strip())
    unknown = [d for d in datasets if d not in ALL_DATASETS]
    if unknown:
        raise SystemExit(f"unknown datasets: {unknown} (choose from {ALL_DATASETS})")
    modes = tuple(m.strip() for m in args.resample.split(",") if m.strip())
    bad = [m for m in modes if m not in MODES_AVAILABLE]
    if bad:
        raise SystemExit(f"unknown resample modes: {bad} (choose from {list(MODES_AVAILABLE)})")
    bases = ("no_tta",) if args.no_tta else BASES

    cfg = load_config(args.config)
    t_len = int(get_cfg(cfg, "tensor.length", 128))
    torch.set_num_threads(int(get_cfg(cfg, "models.torch_threads", 2)))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    res: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "n_target": args.n, "seed": args.seed,
        "sampling": "stratified proportional by dataset, split=test",
        "datasets": list(datasets), "modes": list(modes),
        "flip_tta": not args.no_tta, "bases": list(bases),
        "tensor": {"length": t_len, "align": "front",
                   "config_resample_to_fps": get_cfg(cfg, "tensor.resample_to_fps", None)},
        "torch_threads": torch.get_num_threads(),
        "versions": _versions(),
        "gate_spec": {"min_n": GATE_MIN_N, "max_delta_pts": GATE_MAX_DELTA_PTS,
                      "primary_basis": PRIMARY_BASIS if not args.no_tta else "no_tta"},
    }

    print(f"sample: n={args.n} seed={args.seed} datasets={datasets} modes={modes}")
    video_paths = load_video_paths(datasets)
    rows, dropped = sample_rows(args.n, args.seed, datasets, video_paths)
    counts = rows["dataset"].value_counts().to_dict()
    print(f"sampled {len(rows)} clips: {counts} (dropped {dropped})")
    res["sample_counts"] = {str(k): int(v) for k, v in counts.items()}
    res["dropped"] = dropped

    print("loading models …")
    models = load_models(cfg)
    print(f"loaded {list(models)} (torch threads = {torch.get_num_threads()})")

    print("extract + tensorize + offline tensors …")
    data = extract_all(rows, modes, t_len)
    res["extraction"] = data["extraction"]
    res["sample_uids"] = data["uids"]
    res["records"] = data["records"]
    n_ok = data["extraction"]["n_ok"]
    if n_ok == 0:
        raise SystemExit("no clip could be extracted — nothing to score")
    res["n_ok"] = n_ok
    res["n_error"] = data["extraction"]["n_error"]
    print(f"extracted {n_ok} clips in {data['extraction']['wall_seconds']} s "
          f"({data['extraction']['n_error']} errors)")

    xs = {**data["app_x"], "offline": data["offline_x"]}
    lens = {**data["app_len"], "offline": data["offline_len"]}
    print("predict …")
    pred = predict_sources(models, xs, lens, args.batch_size,
                           flip_tta=not args.no_tta)
    add_ensemble(pred)
    scores = collect_scores(pred, data["y"], data["datasets"])
    res["scores"] = scores
    res["frozen"] = frozen_references()

    chosen = choose_mode(scores, bases)
    res["chosen_mode"] = chosen
    print(f"chosen resample mode: {chosen}")

    primary = res["gate_spec"]["primary_basis"]
    scope_all = scope_gate(scores[chosen]["all"], scores["offline"]["all"],
                           primary_basis=primary)
    scope_lineage = None
    if "lineage" in scores[chosen]:
        scope_lineage = scope_gate(scores[chosen]["lineage"],
                                   scores["offline"]["lineage"],
                                   primary_basis=primary)
        scope_lineage["n"] = int(scores[chosen]["lineage"][primary]["gcn_joint"]["n"])
    gate: dict[str, Any] = {
        "primary_basis": primary, "chosen_mode": chosen,
        "scope_all": scope_all, "scope_lineage": scope_lineage,
        "pass": bool(scope_all["pass"] and n_ok >= GATE_MIN_N),
        "smoke": bool(args.n < GATE_MIN_N),
    }
    if n_ok < GATE_MIN_N:
        gate["reason"] = (f"n_ok={n_ok} < {GATE_MIN_N} usable clips "
                          f"({data['extraction']['n_error']} extraction errors)")
    res["gate"] = gate

    runs_dir = REPO_ROOT / "runs"
    runs_dir.mkdir(exist_ok=True)
    json_path = runs_dir / f"parity_recognition_{stamp}.json"
    json_path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str),
                         encoding="utf-8")
    print(f"wrote {json_path}")

    table = write_table(res)
    print(f"wrote {table}")

    for basis in bases:
        line = " ".join(
            f"{m}: app {scores[chosen]['all'][basis][m]['top1']:.4f} "
            f"vs offline {scores['offline']['all'][basis][m]['top1']:.4f} "
            f"({100 * (scores[chosen]['all'][basis][m]['top1'] - scores['offline']['all'][basis][m]['top1']):+.2f} pts)"
            for m in MODEL_NAMES)
        print(f"[{basis}] {line}")
    print(f"gate ({primary}, mode {chosen}): "
          f"{'PASS' if gate['pass'] else 'FAIL'}"
          + (f" — {gate['reason']}" if gate.get("reason") else ""))

    if gate["smoke"]:
        return 0
    return 0 if gate["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
