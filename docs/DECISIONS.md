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
