# DECISIONS — demo repo (docs/PLAN.md §5: record any interface/layout deviation here)

## DEMO-001 — Environment (M0, 2026-12-02)
The demo venv is created with `--system-site-packages` on the base interpreter
`C:\Users\rifat\AppData\Local\Python\pythoncore-3.14-64` (Python 3.14.4) instead of a clean
isolated venv, because torch/mediapipe/opencv already live there and re-downloading them is
unnecessary. Exact versions pinned in `requirements.txt`. No frozen interface affected.

## DEMO-002 — Model architecture inferred from checkpoint (M0, 2026-12-02)
`models/registry.py` derives `(in_ch, w1, w2, w3, num_classes)` from state-dict tensor shapes
rather than reading `tuned_params.json` (which sits outside the copied checkpoint). Dropout
values are not reconstructed because they are inert under `model.eval()`. Parameter counts are
asserted against `metrics.json` `params` (joint 3,309,558 · fused 2,165,734).

## DEMO-003 — Added file `src/bdsl_app/eval/sample_eval.py` (M0, 2026-12-02)
The frozen layout (§4.1) does not list an M0 evaluation script. Added one (extra file only; no
frozen signature changed) to implement the M0 gate. Results: `runs/m0_sample_eval_*.json` +
`thesis_docs/demo/tables/m0_checkpoint_eval.md`.

## DEMO-004 — Dataset paths live in scripts, not in `configs/app.yaml` (M0, 2026-12-02)
Plan §6 config is frozen and contains no paths to the `F:\BDSL` corpora. Evaluation scripts take
`--bdsl-root` (default `F:\BDSL`); report tables go to
`REPO_ROOT.parent/thesis_docs/demo/` (i.e. `F:\BDSL\thesis_docs\demo`).

## DEMO-005 — TTA basis for parity comparisons (M0, 2026-12-02)
The Kaggle headline numbers (72.60 / 71.26) are the **`*_tta`** sets; the app default is
`flip_tta: false` (plan §6). `sample_eval` therefore reports both bases and compares each to the
matching full-set value (`sets.test` vs `sets.test_tta`), so "same split basis" in the M0 gate is
literal. Front-alignment of stored centre-padded tensors replicates the training-time
`realign_corpus` fix (tuned runs `realign: true`).

## DEMO-006 — Demo-38 vocabulary source (M0, 2026-12-02)
`vocab_health_domain.csv` (named in facts §8) does not exist on disk. `scripts/build_assets.py`
parses the §8 markdown table of `kaggle_outputs/BDSL_model_run_facts.md` instead and resolves
words to label indices via `gloss_map_v1.csv`, asserting 38 unique indices and n_test sum 1020.
The vocabulary is hand-picked (facts §8) — not thesis-approved; must be labelled as such in the
report.

## DEMO-007 — M1 parity gate scope excludes BDSLW401 (M1, 2026-12-06)
The gate ("mean abs diff < 1e-3 on ≥95% of ≥50 clips") is computed over the datasets whose
stored `.npy` was produced by `scripts/03_extract_landmarks.py` — BdSLW60, BDSLW200, BDSLVW16
(measured: 60/60 clips bit-exact, mad = 0.0). BDSLW401's stored arrays come from
`scripts/04_bdslw401_to_144.py`, which subsets a **legacy 553-d extraction**
(`raw/BDSLW401/landmarks/*.npy`, producer not in the repo): missing hands are stored as 0.0
sentinels (never NaN, so `04` never interpolates them) and pose z differs from a fresh run
(measured z mad 0.08; hand blocks mad 0.225–0.974 over 15 sampled clips). Bit-exact parity
against those arrays is impossible by construction — they were never produced by the reference
code. `--with-legacy` reports them per dataset, never in the gate denominator
(`eval/parity_landmarks.py`, table `thesis_docs/demo/tables/parity_landmarks.md`).
Risk carried into M2: the app extracts 401 clips differently from the basis the model was
trained on; recognition parity is measured per dataset there.

## DEMO-008 — Live missing-value encoding (M1, 2026-12-06)
Plan §5 `FrameLM.vec` is a single frame, so cross-frame NaN interpolation is impossible online.
A missing hand/joint in `HolisticExtractor.process` is filled with **0.0 before** shoulder
normalisation — exactly what `interpolate_nans` does for an all-NaN column in the clip pipeline,
so the normalised value matches the training-time convention `(0 - mid) / width`. The clip-level
parity path (`extract_clip`) keeps the original interpolation untouched and is bit-exact.
Pose-unusable frames (all 6 pose triplets NaN) still return `vec=None`.
