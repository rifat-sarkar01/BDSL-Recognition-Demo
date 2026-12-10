# INPUTS — facts located in the real code (milestone M0)

Compiled 2026-12-02 from files under `F:\BDSL`. Every answer quotes its source path.
`[VERIFY]` = could not be confirmed from files; `[NOT FOUND]` = searched, absent.

---

## 1. Checkpoints and format

| Model | Checkpoint used by the demo | Source run |
|---|---|---|
| gcn_joint (A) | `assets/checkpoints/gcn_joint.pt` (copy of `F:\BDSL\kaggle_outputs\tuned_outputs\runs\gcn_joint_tuned_seed42\best.pt`, 13,465,089 B) | tuned run, seed 42 |
| gcn_fused (B) | `assets/checkpoints/gcn_fused.pt` (copy of `...\gcn_fused_tuned_seed42\best.pt`, 8,887,617 B) | tuned run, seed 42 |

- Format: a **dict**, not a raw state_dict — keys `['model', 'epoch', 'val_metrics', 'config', 'in_dim']`
  (`model` = EMA state_dict, 124 tensors; `config` = the run's `cfg` block; `in_dim = 414` is a
  leftover global for the non-GCN models and is **not** the GCN input dim).
- Sibling files per run dir: `config.json`, `metrics.json`, `tuned_params.json`, `history.csv`,
  `logits_{val,val_tta,test,test_tta}.npy`, `cm_*.npy`.
- **Which checkpoints:** the tuned runs. The `stage_a_v3_outputs/..._main_seed42` checkpoints are the
  *untuned, non-realigned* runs and score only ≈49.9 % test top-1 (`metrics.json`) — not usable.
- Reported headline numbers come from `sets.test_tta` in each tuned `metrics.json`
  (`F:\BDSL\kaggle_outputs\tuned_outputs\runs\*\metrics.json`):
  gcn_joint 0.72597 / 0.86505 / 0.75322 → 72.60 / 86.51 / 75.32;
  gcn_fused 0.71261 / 0.85732 / 0.75022 → 71.26 / 85.73 / 75.02.
  Non-TTA (`sets.test`): joint 72.52 / 86.54 / 74.98 · fused 70.97 / 85.70 / 74.50.
  `params`: joint **3,309,558**, fused **2,165,734** (asserted by `tests/test_models.py`).

## 2. Model classes and Optuna hyperparameters

- **Class:** a single `SignGCN` (ST-GCN) for both models, differing only in stream channels.
  Source (copied verbatim into `src/bdsl_app/models/defs/stgcn.py`):
  `F:\BDSL\kaggle\bdsl_stage_a_v3_kaggle_fast_aligned.ipynb` cell `69fdf99d`; identical copies in
  `bdsl_stage_a_v3_optuna_full.ipynb`, `bdsl_stage_a_v3_kaggle_fast.ipynb`, `bdsl_stage_a_v3_kaggle.ipynb`.
- **Optuna best params** — `F:\BDSL\kaggle_outputs\tuned_outputs\runs\<model>_tuned_seed42\tuned_params.json`:

  | model | lr | weight_decay | label_smoothing | aug_strength | dropout | head_dropout | width_mult |
  |---|---|---|---|---|---|---|---|
  | gcn_joint | 0.0024053488037710105 | 0.0003087277864985137 | 0.17157616862613376 | 1.1360694785201595 | 0.015647447813687557 | 0.25599925267913753 | 1.25 |
  | gcn_fused | 0.0015333207663014257 | 0.012624772857524212 | 0.15913064145354183 | 1.3357352762602694 | 0.0654722763156952 | 0.12716515682793256 | 1.0 |

  Width rule (`applied_params`, optuna_full notebook L1439): `widths = tuple(int(round(c*width_mult/8)*8) for c in (64,128,256))`
  → joint **(80,160,320)**, fused **(64,128,256)** (confirmed from checkpoint tensor shapes:
  `blocks.0.gcn.weight` (240,6,1,1) / (192,12,1,1); `head.1.weight` (550,320) / (550,256)).
- **Inference-only note:** `lr/weight_decay/label_smoothing/aug_strength` affect training only;
  `dropout/head_dropout` are inert under `model.eval()`. Architecture = (in_ch, widths, num_classes)
  is inferred from the state_dict in `models/registry.py` (decision DEMO-002).
- Strides `[2,1,2,1,2,1]` (temporal ÷8), graph K=3 adjacency `A` (3,48,48) + learnable `B`.
- Checkpoint = **EMA weights** (`ema_decay 0.999`), best epoch joint 29 (0-based) / fused 22.

## 3. Exact feature layout consumed by the GCNs + the 6 pose keypoints

- Training tensor: **`(B,128,144)` float32** (stored float16), loaded by `PreloadedCorpus` /
  `make_batch` in `bdsl_stage_a_v3_kaggle_fast_aligned.ipynb`:
  - `0:63` left hand (21 × xyz), `63:126` right hand (21 × xyz),
    `126:144` **6 pose keypoints × xyz** = MediaPipe pose indices
    `[11 L-shoulder, 12 R-shoulder, 13 L-elbow, 14 R-elbow, 15 L-wrist, 16 R-wrist]`
    (`POSE_INDICES` in `F:\BDSL\scripts\03_extract_landmarks.py` L47–50; comment in
    `F:\BDSL\raw\BdSLW60\extract_landmarks.py` L15–17).
- The GCNs do **not** consume the raw 144-d directly: `stream_feats()` expands per frame to the
  48-node skeleton (`to_nodes`: 0–20 LH, 21–41 RH, 42–47 pose) and builds:
  - `gcn_joint` → 48×**6** = 288-d: absolute `P` + wrist-relative hand shape (`rel/size`, size =
    ‖wrist→middle-MCP‖ `r[:,:,9]`, clamp ±5, absent hand → zeros);
  - `gcn_fused` → 48×**12** = 576-d: joint(6) + bone(3, `P − P_parent` masked by presence) +
    motion(3, ΔP × `VEL_SCALE = 10.0`).
  Missing hand = all-zero node (post-normalization zeros), detected as `P.abs().sum(-1) > 0`.
- All temporal masking uses `lengths` (frames beyond `lengths` zeroed before/after each stride-2
  block: `lens = (lens + s - 1) // s`); final pool `sum(t,v)/(lens × 48)`.

## 4. Extraction script, MediaPipe params, hand ordering, mirror handling

- **Script:** `F:\BDSL\scripts\03_extract_landmarks.py` (BDSLW60/BDSLW200/BDSLVW16) and
  `F:\BDSL\scripts\04_bdslw401_to_144.py` (BDSLW401 553-d → 144-d subset).
  The legacy `F:\BDSL\raw\BdSLW60\extract_landmarks.py` has a **buggy** hand-flattening loop
  (offset never advanced; those arrays were discarded and re-extracted) — do **not** copy it.
- **API:** MediaPipe **Tasks** `HolisticLandmarker`, `RunningMode.VIDEO`
  (`03_extract_landmarks.py` L44–65), model asset
  `F:\BDSL\raw\BdSLW60\holistic_landmarker.task`, all four confidences **0.5**
  (`min_face/pose_detection/pose_landmarks/hand… = 0.5`). No legacy `mp.solutions.*` params exist.
  Fresh landmarker per clip; timestamp `int(frame_idx * 1000 / fps)`; every decoded frame,
  no resize/ROI/rotation/frame-skip; BGR→RGB only.
- **MediaPipe version:** installed **1.0.0** (measured). Version behind the stored arrays:
  **[VERIFY]** (`thesis_docs/PROGRESS_LOG.md` L111 records the same).
- **Hand ordering:** row = `[LH 21×3 | RH 21×3 | pose[11,12,13,14,15,16] ×3]` = 144, float32,
  missing landmark → NaN. Left/right taken verbatim from `result.left_hand_landmarks` /
  `right_hand_landmarks` — **no handedness logic, no swap** anywhere (scripts 15/15b/14 verified
  block-0 = anatomical left in selfie framing).
- **Mirror handling:** frames are **never flipped** before detection (no `cv2.flip` in any
  extractor); the horizontal flip exists only as training augmentation / TTA
  (`flip_144` in `F:\BDSL\scripts\07_quality_checks.py` L75–85, copied to
  `models/defs/flip.py`).
- **Worker default:** `--workers 6` in `03_extract_landmarks.py` L239 — docs claim 8
  (`method_card.md` L86, `decisions.md` L150) **[VERIFY — code says 6]**.

## 5. Idle-trim logic

- Rule (documented in `F:\BDSL\scripts\08_harmonize.py` L21–26, code L73–85; audit twin
  `05_audit_lengths.py` L28–47):
  `motion = mean|Δhand cols 0:126|` per frame (prepend first value),
  `thr = max(1e-4, 0.15 × p90(motion))`, `active = motion ≥ thr`,
  keep `[first_active − 2, last_active + 1 + 2)`; < 5 active frames → keep whole clip.
- **Stored 144-d arrays (`F:\BDSL\landmarks\...`) are NOT trimmed** — full untrimmed native-fps
  clips. Trim happens only in `08_harmonize.py` → new files `phase4/tensors/<dataset>/<uid>.npy`.
- The demo must reproduce the trim **only** when rebuilding tensors from raw clips; the M0/M2
  evaluations use the already-harmonized `phase4/tensors`.

## 6. FPS handling and padding value/mask

- Extraction: native fps, no resampling (`fps = cap.get(CAP_PROP_FPS) or 30.0`).
- Harmonization (`08_harmonize.py`, per clip): **trim → resample_30fps (linear `np.interp`,
  `t=i/30`) → fit_length(T=128) → clamp ±6.0 (winsor, 107 clips logged in
  `phase4/winsorised_clips.csv`) → save float16**.
- `fit_length` (L105–116): n > 128 → **centre-crop** `(n-128)//2`; n < 128 → **symmetric
  edge-replication** (`np.repeat(seg[:1], left)` / `np.repeat(seg[-1:], right)`).
- Because of the centre-pad, the tuned training runs apply `realign_corpus` at load time
  (`"realign": true` in `tuned_outputs/*/config.json`): move the valid `trimmed_len` frames to the
  **front**, zero-pad the rest; `lengths = min(max(1, trimmed_len), 128)`; everything after
  `lengths` is masked. **The demo reproduces this exactly** (`realign()` in
  `eval/sample_eval.py`; decision DEMO-005).
- Pad value after realign = **0.0**; before realign (stored file) = edge-replicated frames.
  Mask = `arange(T) < lengths`.

## 7. Normalization stats

- **No z-score anywhere.** Two per-frame normalizations only:
  1. `interpolate_nans()` — per-column `np.interp` over time on the float32 array; all-NaN column
     → 0.0; leading/trailing NaNs edge-held (`03_extract_landmarks.py` L87–99).
  2. `normalize_by_shoulders()` (L102–112) — subtract per-axis shoulder midpoint
     (`cols 126:129`/`129:132`), divide by 3-D shoulder distance; `width < 1e-6` → replaced by
     **1.0** (note: `method_card.md` L118 documents `max(width, 1e-6)` — **code is authoritative**
     **[VERIFY doc discrepancy]**). Applied to all 48 triplets including the shoulders themselves.
- Inside the model: hand-size normalization of relative features (`rel/size`), `VEL_SCALE = 10.0`
  for motion, `BatchNorm1d` (`data_bn`) with checkpoint running stats.
- Order everywhere: **interpolate → normalize**; downstream `trim → resample → fit_length → clamp`.

## 8. Label map

- `F:\BDSL\manifests\phase3_v1\label_index_v1.csv` — 550 rows: `label_index_global,canonical_id`
  (0…549).
- `F:\BDSL\manifests\phase3_v1\gloss_map_v1.csv` — 550 rows, identical row order:
  `canonical_id,canonical_romanised,canonical_bangla,canonical_english,anchor_dataset,anchor_key,mapping_status`.
- Demo copy: **`assets/labels.json`** built by `scripts/build_assets.py` (idx → canonical_id,
  romanised, bangla, english). Caveat: 11 number-word classes have digits instead of Bangla script
  (`BDSLW200:ek`=1 … `dos`=10).
- Per-class test recall for sampling sentence words (M6): from each tuned run's `metrics.json`
  `top_confusions`/per-class data — **[VERIFY]** exact per-class recall file at M6 (cm_test.npy
  gives the full confusion matrix: `cm_test.npy` 550×550 per run — diagonal = per-class correct).

## 9. Demo-38 vocabulary

- **Only full list on disk:** `F:\BDSL\kaggle_outputs\BDSL_model_run_facts.md` §8
  (markdown table, 38 rows, romanised/Bangla/English/role/datasets/n_test/recall).
  `vocab_health_domain.csv` named there is **[NOT FOUND]** anywhere under `F:\BDSL`.
- Closed-set numbers (facts §8): test clips of those classes n=1020 → ensemble top-1 **94.4 %**,
  top-5 **99.0 %**; same clips under open 550-way → 87.3 %; 13 of 38 words have <10 test clips.
  The list was hand-picked (facts §8 note: not thesis-approved) — recorded in `docs/DECISIONS.md`.
- Demo copy: **`assets/demo_vocab.json`** built by `scripts/build_assets.py`, which parses the §8
  table and resolves each word to its label index via `gloss_map_v1.csv` (tie-break: bangla match,
  then `anchor_dataset ∈ table datasets`; asserts 38 unique indices and n_test sum = 1020).

## 10. Python and package versions (measured 2026-12-02)

Interpreter: `C:\Users\rifat\AppData\Local\Python\pythoncore-3.14-64\python.exe` — **Python 3.14.4**
(base for `F:\BDSL\.venv`, which was created with `--system-site-packages`).

| package | version (base interpreter) |
|---|---|
| torch | 2.13.0 (torchvision 0.28.0) |
| numpy | 2.5.0 |
| mediapipe | 1.0.0 |
| opencv-python / -headless / -contrib | 5.0.0.93 |
| pandas | 3.0.3 |
| PyYAML | 6.0.3 |
| scikit-learn | 1.9.0 |
| scipy | 1.18.0 |
| pytest | 9.1.1 |

- Kaggle training environment (different): Python 3.13, torch 2.11.0+cu130, Optuna 5.1.0
  (`kaggle_outputs/BDSL_model_run_facts.md` §9).
- Pinned for the demo in `requirements.txt` (decision DEMO-001: demo venv uses
  `--system-site-packages` on the same interpreter).

---

## Open [VERIFY] list (carry into later milestones)

1. MediaPipe version behind the stored arrays. **Partly resolved by M1 (2026-12-06):**
   current mediapipe 1.0.0 + the stored `raw/BdSLW60/holistic_landmarker.task` reproduce the
   stored BdSLW60 / BDSLW200 / BDSLVW16 arrays **bit-exactly** (60/60 sampled clips, mad 0.0 —
   `thesis_docs/demo/tables/parity_landmarks.md`), so those arrays were made with an equivalent
   model+version. **Still [VERIFY]:** the BDSLW401 553-d producer (not in the repo) — its output
   differs measurably (0.0 sentinels for missing hands, pose z mad 0.08 vs a fresh run);
   see DEMO-007.
2. `method_card.md` says `max(width, 1e-6)`; code replaces with `1.0` — doc fix needed.
3. Extraction worker default: code 6 vs docs 8.
4. `vocab_health_domain.csv` missing; §8 markdown table is the only source.
5. Gemini exact model id (`gemini-flash-latest` placeholder) — **resolved 2026-12-10**:
   HTTP 200 with the `.env` key through the project's own `GeminiAdapter` (reply `Hello.`);
   `configs/app.yaml` comment updated. Model latency is a separate open item — see DEMO-019 §6.
6. `Segment` pad value/mask in plan §5 — resolved here as 0.0 + `lengths` mask (§6 above);
   keep as resolved unless M2 parity says otherwise.
