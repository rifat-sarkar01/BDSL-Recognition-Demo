"""M0 gate: evaluate gcn_joint and gcn_fused on a stratified sample of stored tensors.

Plan §M0 step 4: "Load both checkpoints; evaluate on a stratified sample of 500
stored val/test .npy clips."  Gate: both models load; sample accuracy within ±1 pt
of the Kaggle value on the same split basis (state the confidence interval).

Everything here mirrors the training eval path exactly:
  * tensors   F:\\BDSL\\phase4\\tensors\\<dataset>\\<uid>.npy   (128,144) float16
  * lengths   master_index.csv `trimmed_len` (clamped to [1,128])
  * realign   move the valid segment to the front, zero-pad the rest
              (verbatim logic of `realign_corpus` in the Optuna notebook —
              the stored tensors are centre-padded by 08_harmonize.py)
  * TTA       mean(softmax(x), softmax(flip_144(x)))  [reported for comparison
              with the Kaggle headline numbers, which are *_tta]

Run:
  python -m bdsl_app.eval.sample_eval --n 500 --splits val test
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from ..config import REPO_ROOT, get_cfg, load_config
from ..models.defs.flip import flip_144
from ..models.registry import EXPECTED_PARAMS, load_models, predict_probs, resolve_ckpt_path

DEFAULT_BDSL_ROOT = Path(r"F:\BDSL")
THESIS_DEMO = REPO_ROOT.parent / "thesis_docs" / "demo"


def realign(x: np.ndarray, trimmed_len: float) -> np.ndarray:
    """Move the valid segment to the front (notebook `realign_corpus`, verbatim logic)."""
    t = x.shape[0]
    n = int(float(trimmed_len))
    if n >= t:
        return x
    left = (t - n) // 2
    seg = x[left:left + n].copy()
    out = np.zeros_like(x)
    out[:n] = seg
    return out


def clamp_len(trimmed_len: float, t: int) -> int:
    """Notebook: lengths = min(max(1, int(trimmed_len)), T)."""
    return min(max(1, int(float(trimmed_len))), t)


def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Proportional-by-dataset sample (largest-remainder allocation), deterministic."""
    counts = df["dataset"].value_counts()
    total = len(df)
    raw = {d: n * c / total for d, c in counts.items()}
    alloc = {d: int(math.floor(v)) for d, v in raw.items()}
    remainder = n - sum(alloc.values())
    for d in sorted(raw, key=lambda k: raw[k] - alloc[k], reverse=True)[:remainder]:
        alloc[d] += 1
    rng = np.random.default_rng(seed)
    parts = []
    for d, k in alloc.items():
        sub = df[df["dataset"] == d]
        pick = rng.choice(sub.index.to_numpy(), size=min(k, len(sub)), replace=False)
        parts.append(df.loc[pick])
    out = pd.concat(parts).sample(frac=1.0, random_state=seed)
    if len(out) != n:
        raise SystemExit(f"sample size {len(out)} != {n}")
    return out


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((centre - half) / denom, (centre + half) / denom)


def score(probs: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    top1_idx = probs.argmax(axis=1)
    top5_idx = np.argsort(-probs, axis=1)[:, :5]
    correct = top1_idx == y
    present = np.unique(y)
    out: dict[str, Any] = {
        "n": int(len(y)),
        "top1": float(correct.mean()),
        "top5": float((top5_idx == y[:, None]).any(axis=1).mean()),
        # macro-F1 restricted to classes present in the sample (a full-550 macro
        # would be dominated by absent classes; full-set values are not comparable).
        "macro_f1_present": float(
            f1_score(y, top1_idx, labels=present, average="macro", zero_division=0)),
        "top1_ci95": [round(v, 4) for v in wilson_ci(int(correct.sum()), len(y))],
        "n_classes_present": int(len(present)),
    }
    return out


def tensor_path(dataset: str, uid: str) -> Path:
    return BDSL_TENSORS / dataset / f"{uid}.npy"


def load_split_tensors(rows: pd.DataFrame, t_len: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ls = [], []
    for r in rows.itertuples(index=False):
        path = tensor_path(r.dataset, r.uid)
        arr = np.load(path).astype(np.float32)
        if arr.shape != (t_len, 144):
            raise SystemExit(f"bad shape {arr.shape} for {path}")
        xs.append(realign(arr, r.trimmed_len))
        ls.append(clamp_len(r.trimmed_len, t_len))
    return np.stack(xs), np.asarray(ls, dtype=np.int64)


BDSL_TENSORS = DEFAULT_BDSL_ROOT / "phase4" / "tensors"
BDSL_MASTER = DEFAULT_BDSL_ROOT / "phase4" / "master_index.csv"
TUNED_RUNS = DEFAULT_BDSL_ROOT / "kaggle_outputs" / "tuned_outputs" / "runs"


def preflight(cfg: dict[str, Any]) -> None:
    """Fail early with the full list of missing private inputs (no tracebacks)."""
    missing: list[str] = []
    for key in ("models.a", "models.b"):
        p = resolve_ckpt_path(cfg, f"{key}.ckpt")
        if not p.exists():
            missing.append(f"checkpoint {p}  (weights not published - see models/README.md)")
    if not BDSL_MASTER.exists():
        missing.append(f"{BDSL_MASTER}  (Phase 4 corpus - see data/README.md)")
    if not BDSL_TENSORS.is_dir():
        missing.append(f"{BDSL_TENSORS}/  (Phase 4 tensors - see data/README.md)")
    for name in ("gcn_joint", "gcn_fused"):
        p = TUNED_RUNS / f"{name}_tuned_seed42" / "metrics.json"
        if not p.exists():
            missing.append(f"{p}  (full-set reference metrics, author's machine)")
    if missing:
        raise SystemExit(
            "sample_eval: missing prerequisites for the M0 gate:\n  - "
            + "\n  - ".join(missing))


def reference_metrics(name: str) -> dict[str, Any]:
    """Full-set numbers from the tuned run's metrics.json (Kaggle basis)."""
    path = TUNED_RUNS / f"{name}_tuned_seed42" / "metrics.json"
    m = json.loads(path.read_text(encoding="utf-8"))
    keep = ("n", "top1", "top5", "macro_f1")
    return {
        "source": str(path),
        "params": m["params"],
        "sets": {s: {k: m["sets"][s][k] for k in keep}
                 for s in ("val", "val_tta", "test", "test_tta")},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="M0 sample evaluation")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    preflight(cfg)
    torch.set_num_threads(int(get_cfg(cfg, "models.torch_threads", 2)))
    t_len = int(get_cfg(cfg, "tensor.length", 128))

    models = load_models(cfg)
    print(f"loaded models: {list(models)} (torch threads = {torch.get_num_threads()})")

    master = pd.read_csv(BDSL_MASTER)
    results: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "n_per_split": args.n,
        "seed": args.seed,
        "sampling": "proportional by dataset (largest remainder)",
        "torch_threads": torch.get_num_threads(),
        "tta": not args.no_tta,
        "tensor_root": str(BDSL_TENSORS),
        "splits": {},
        "reference_full_set": {},
    }

    for split in args.splits:
        df = master[master["split"] == split].reset_index()
        rows = stratified_sample(df, args.n, args.seed)
        print(f"[{split}] sample dataset counts: "
              f"{rows['dataset'].value_counts().to_dict()}")
        t0 = time.perf_counter()
        x, lengths = load_split_tensors(rows, t_len)
        y = rows["label_index_global"].to_numpy(dtype=np.int64)
        load_s = time.perf_counter() - t0
        results["splits"][split] = {"sample_uids": rows["uid"].tolist(),
                                    "load_seconds": round(load_s, 2), "models": {}}
        for name, model in models.items():
            entry: dict[str, Any] = {}
            t0 = time.perf_counter()
            probs = predict_probs(model, x, lengths, batch_size=args.batch_size)
            entry["infer_seconds"] = round(time.perf_counter() - t0, 2)
            entry["no_tta"] = score(probs, y)
            if not args.no_tta:
                x_flip = np.stack([flip_144(x[i]) for i in range(x.shape[0])])
                probs_f = predict_probs(model, x_flip, lengths, batch_size=args.batch_size)
                entry["tta"] = score((probs + probs_f) / 2.0, y)
            results["splits"][split]["models"][name] = entry
            print(f"[{split}] {name}: no_tta {entry['no_tta']}"
                  + (f" | tta {entry['tta']}" if "tta" in entry else ""))

    for name in models:
        results["reference_full_set"][name] = reference_metrics(name)

    # ---- gate deltas (sample vs full set, same split basis, same TTA basis) ----
    for split in args.splits:
        for name, entry in results["splits"][split]["models"].items():
            ref = results["reference_full_set"][name]["sets"]
            for basis in ("no_tta", "tta"):
                if basis not in entry:
                    continue
                key = "test" if split == "test" else "val"
                if basis == "tta":
                    key = f"{key}_tta"
                entry[basis]["full_set_top1"] = ref[key]["top1"]
                entry[basis]["delta_top1_pts"] = round(
                    100.0 * (entry[basis]["top1"] - ref[key]["top1"]), 2)
                entry[basis]["params_ok"] = (
                    results["reference_full_set"][name]["params"] == EXPECTED_PARAMS[name])

    out_dir = REPO_ROOT / "runs"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"m0_sample_eval_{stamp}.json"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {json_path}")

    write_table(results)
    return 0


def write_table(results: dict[str, Any]) -> None:
    lines = [
        "# M0 — checkpoint evaluation on a stratified sample",
        "",
        f"Generated by `python -m bdsl_app.eval.sample_eval` "
        f"({results['timestamp']}); n={results['n_per_split']} per split, "
        f"seed={results['seed']}, sampling={results['sampling']}, "
        f"torch_threads={results['torch_threads']}, tta={results['tta']}.",
        "",
        "Full-set reference = `kaggle_outputs/tuned_outputs/runs/<model>_tuned_seed42/metrics.json`.",
        "95% CIs are Wilson intervals on the sampled top-1. `Δ` is sample minus full set "
        "in percentage points (gate: within ±1 pt, or state the CI).",
        "",
        "| model | split | basis | n | sample top-1 [95% CI] | full-set top-1 | Δ (pts) | "
        "sample top-5 | full-set top-5 | sample macro-F1 (present classes) | full-set macro-F1 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for split, sdata in results["splits"].items():
        for name, entry in sdata["models"].items():
            ref = results["reference_full_set"][name]["sets"]
            for basis, ref_key in (("no_tta", split), ("tta", f"{split}_tta")):
                if basis not in entry:
                    continue
                m = entry[basis]
                ci = m["top1_ci95"]
                lines.append(
                    f"| {name} | {split} | {'TTA' if basis == 'tta' else 'no TTA'} | {m['n']} "
                    f"| {m['top1']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] "
                    f"| {ref[ref_key]['top1']:.4f} | {m['delta_top1_pts']:+.2f} "
                    f"| {m['top5']:.4f} | {ref[ref_key]['top5']:.4f} "
                    f"| {m['macro_f1_present']:.4f} | {ref[ref_key]['macro_f1']:.4f} |")
    lines += [
        "",
        "Notes:",
        "- Sample macro-F1 is computed only over classes present in the sample "
        "(a full-550 macro would be dominated by absent classes); the full-set macro-F1 "
        "covers all 550 classes — not directly comparable.",
        "- Parameter counts asserted against `metrics.json` `params` "
        f"(gcn_joint {EXPECTED_PARAMS['gcn_joint']:,}, gcn_fused {EXPECTED_PARAMS['gcn_fused']:,}).",
        "- Stored tensors are centre-padded by `08_harmonize.py`; this script front-aligns "
        "them exactly like the training-time `realign_corpus` fix (tuned runs `realign: true`).",
        "",
    ]
    # The thesis demo table lives outside this repo; only write it when that
    # documentation tree exists (never create thesis_docs/ inside a fresh clone).
    if not THESIS_DEMO.exists():
        print(f"note: {THESIS_DEMO} not found - markdown table skipped (JSON kept above)")
        return
    out = THESIS_DEMO / "tables" / "m0_checkpoint_eval.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    raise SystemExit(main())
