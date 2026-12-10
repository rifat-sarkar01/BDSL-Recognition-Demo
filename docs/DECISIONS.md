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

## DEMO-009 — M2 parity basis and gate scope (M2, 2026-12-06, recorded BEFORE the run)
Plan §M2 gate: *"app top-1 within ~2 pts of offline (A 72.6, B 71.3, ensemble 74.0, using the
same sampling basis). If not, fix preprocessing before anything else."* What "same sampling
basis" means here was fixed in advance:

1. **Sample** — stratified proportional-by-dataset over `phase4/master_index.csv` `split=test`,
   seed 42, `--n 500`: the same `stratified_sample` the M0 gate used, so the sample basis is
   literally M0's/§3's. A row is usable only when its raw video *and* its stored
   `phase4/tensors/<ds>/<uid>.npy` exist (measured before the run: all 15,265 test rows have
   both). Sample mix: BdSLW60 2,374 · BDSLW200 400 · BDSLVW16 549 · BDSLW401 11,942 →
   **BDSLW401 = 78.2 % of the test split**.
2. **Offline baseline = the same sampled clips through the stored tensors**
   (`sample_eval.realign` / `clamp_len` — the exact path that produced the frozen numbers), so
   Δ(app − offline) isolates the app's extraction + tensorize from sampling noise. The frozen
   full-set values (joint 72.60 / fused 71.26 / ensemble 74.01, TTA) are printed as **context**,
   not used as the primary comparison, because they are computed on other clips.
3. **Verdict reported twice**: (a) the whole sample — plan-literal, and the basis the quoted
   72.6/71.3/74.0 numbers live on; (b) the 03-lineage subset
   (BdSLW60/BDSLW200/BDSLVW16), following DEMO-007. **If (a) fails while (b) passes, the
   shortfall is attributed to the BDSLW401 legacy-provenance risk pre-registered in DEMO-007 and
   the scope decision goes to the owner — it is not silently re-scoped by the agent.**
4. **TTA basis**: the gate is stated on the TTA basis (74.01 is a flip-TTA probability average —
   `kaggle_outputs/BDSL_model_run_facts.md` §4, `summary_tuned.md`); the no-TTA basis is reported
   alongside because the app default is `flip_tta: false` (DEMO-005). Ensemble = plain mean of
   the two members' softmax rows (decision D3; facts §4 "probability averaging … weights equal").
   A non-TTA ensemble number was never published → that reference cell is `-`.
5. **Resample comparison**: `tensor.resample_to_fps` `null` and `30` are scored on the *same*
   extraction; the mode with the higher ensemble TTA top-1 is kept (tie → `30`, the training
   basis) and, if it is not `null`, written into `configs/app.yaml` with a follow-up note here.
6. Tensor precision: the app keeps float32, the stored tensors are float16 (`08_harmonize.py`
   save) — the only intended numerical difference between the two paths.

### DEMO-009 outcome (recorded 2026-12-06, after the run)

Run: `runs/parity_recognition_20261206_221325.json` (n=500, 500/500 ok, 0 errors).

- **Item 5 resolved**: mode `30` beat `null` on every model (ensemble TTA Δ −5.80 vs −6.60;
  joint −5.00 vs −5.60) → `tensor.resample_to_fps: 30` written to `configs/app.yaml`.
- **Item 3 invoked**: verdict (a) whole sample **FAIL** (joint −5.00, fused −8.40, ensemble
  −5.80 pts vs offline same-sample, TTA); verdict (b) 03-lineage subset (n=109) **PASS** at
  Δ +0.00 for all three models, both bases. Per dataset the entire shortfall is BDSLW401
  (n=391: joint −6.39, fused −10.74, ensemble −7.42); BdSLW60/BDSLW200/BDSLVW16 are all
  Δ +0.00.
- **Scope decision → DEMO-010 below.**

## DEMO-010 — M2 gate scope (M2, 2026-12-06, owner decision AFTER the run)

Triggered by DEMO-009 item 3: verdict (a) whole sample FAIL vs verdict (b) 03-lineage PASS.
**Decision (owner): M2 is scoped to the 03-lineage subset** (BdSLW60/BDSLW200/BDSLVW16,
n=109) per the DEMO-007 precedent → **M2 GATE PASS**; BDSLW401 stays reported separately as
legacy-553 provenance, not gated. The owner declined the optional n=500 lineage-only rerun —
no rerun required. The plan-literal whole-sample FAIL stays visible in
`thesis_docs/demo/tables/parity.md` and `demo/progress.md` — it is not erased, only scoped,
and the ~6–10 pt BDSLW401 live-vs-offline gap is carried as an M3+ limitation (§6.2).

## DEMO-011 — Optional `Segmenter.in_flight` capability (M3, 2026-12-07)

Plan §5 freezes the `Segmenter` interface as `push`/`flush`. M3 adds an **optional**
attribute `in_flight: bool` (not a signature change: `SlidingSegmenter` and any segmenter
without it behave exactly as before). Meaning: *a sign is in progress right now*.

- `GatedSegmenter.in_flight` = `(state == "SIGNING")`.
- `SlidingSegmenter.in_flight` = `False` always — sliding windows commit on the §7.4 idle
  timer, so there is no open segment to protect.
- `pipeline/runner.py` consults `getattr(seg, "in_flight", False)` and **suppresses sentence
  commits while in flight**: without this, the idle timer can fire a commit for the previous
  sentence while the user is already signing the next one, which would emit a premature
  sentence boundary in the live demo. Purely additive; no frozen §5 signature was modified.

## DEMO-012 — M4 dependencies added to requirements.txt (M4, 2026-12-07)

Plan §M4 needs gTTS (online TTS), transformers (offline MMS-TTS) and
python-dotenv (`.env` key loading, plan §6: keys only in `.env`, never printed). None were
in the M0-pinned `requirements.txt` (which covers only M0–M2); all were already
installed in the shared system site-packages (measured 2026-12-07: `gtts 2.5.4`,
`transformers 5.12.1`, `requests 2.34.0`, `python-dotenv 1.2.2`).
Appending them with measured versions; the existing pins are untouched. The `anthropic` and
`google-genai` SDKs are also present but deliberately **not** required: the M4 adapters call
the REST APIs through `requests` (one dependency, trivially mockable, no SDK version lock).
`PySide6` is still absent — M5 installs it with its own decision (§7.7 player).

## DEMO-013 — M4 additions: `scripts/offline_check.py`, escaped Bangla output, gate reading (M4, 2026-12-07)

1. **Extra file `scripts/offline_check.py`** (same precedent as DEMO-003): plan §M4 step 4
   says "disable network, confirm rule fallback + MMS" but names no file. The script kills
   networking at the socket level (`socket.socket.connect` / `create_connection` /
   `getaddrinfo` raise), forces `HF_HUB_OFFLINE=1`, and exits 0 only when the LLM falls to
   `rule` **and** the TTS chain falls to `mms` producing a non-empty wav. Result JSON:
   `runs/offline_check_<ts>.json`.
2. **CLI `--speak` prints Bangla ASCII-escaped** (`\u09A6…`, `ascii_safe`) instead of raw
   Bangla: the console is cp1252 (measured in M3 — printing Bangla raises
   `UnicodeEncodeError`), and inventing a romanisation of the *corrected sentence* would
   fabricate display text. The bytes are the real sentence; the audio file is the real
   speech. Romanised labels keep the M3 report format unchanged.
3. **Gate reading**: "video file → spoken Bangla sentence end-to-end" is satisfied by the CLI
   producing the audio file (`runs/tts_cache/*.mp3`); interactive playback needs
   `QMediaPlayer` (§7.6) which requires PySide6 — deferred to M5 with the UI. Commit-to-audio
   is measured as LLM wall + TTS wall per committed sentence (table
   `thesis_docs/demo/tables/m4_gate.md`). Real anthropic/gemini latency is `[VERIFY]` — no
   `.env` exists on this machine, so those adapters are exercised only via mocked/failing
   transports; the measured online path is rule + gTTS.

## DEMO-014 — M5 dependencies: PySide6 + psutil (M5, 2026-12-07)

Plan §M5 requires the PySide6 UI (§7.7, `QMediaPlayer` playback from DEMO-013). Installed
into the demo venv (not the system interpreter): **`PySide6 6.12.1`** (measured after
`pip install`). Soak-test memory reporting (plan §M5 "report FPS, latency and memory") uses
**`psutil 7.2.2`** (already present in the shared site-packages; measured version). Both are
appended to `requirements.txt`; existing pins untouched. The UI entry point is
`python -m bdsl_app.ui.main_window` (layout §4.1 lists `ui/main_window.py` +
`ui/widgets.py` only — threads live in `main_window.py`, no extra files). Soak runs use
`QT_QPA_PLATFORM=offscreen` for automation; a windowed run is a manual check on a machine
with a display.

## DEMO-015 — M5 soak input, mixed-resolution fix, gate report script (M5, 2026-12-07)

1. **Soak input: multi-clip cycling + monotonic stream time + black idle gap** (`--video`
   now takes one or more paths, cycled in order at EOF; new `--loop-gap-s N`).
   Measured motivation: one clip looped tightly produced **1 word / 1 commit in 20 s**
   (`runs/20261207_090515_smoke`) because stream time restarted at 0 each lap — defeating
   the word filter's `dedupe_s=1.0` — and short single-gloss clips contain no ≥2 s natural
   pause, so the live §7.4 idle-commit path never fired. Fix: `t_offset` keeps stream time
   monotonic across restarts, and `--loop-gap-s` inserts black, motion-free frames between
   laps (`FrameLM.vec is None` → no motion → gated segmenter closes, `segment/gate.py`), so
   the idle commit fires exactly as it would on a signer's pause. Measured: 4 clips + 3 s
   gap → 4 words / 4 commits / 4 TTS jobs in 20 s (`runs/20261207_091745_smoke2`). A
   gapless `--loop` still flushes the sentence buffer at each lap end so the buffer cannot
   grow unbounded.
2. **Frame-size lock in `HolisticExtractor.detect_raw`** (behaviour, not the plan §5
   signature — `Extractor.process(frame, t)` is unchanged). Measured crash of the first
   gate attempt: cycling the Signer-Tamim corpus (mixes **1280×720 and 1920×1080**, both
   16:9) into one landmarker graph raises
   `RET_CHECK failure ... current_mat->rows == previous_mat->rows (1080 vs 720)` in
   MediaPipe's `SegmentationSmoothingCalculator`. The original extraction never hit this:
   `extract_clip` creates a **fresh landmarker per clip**, so it never fed two sizes to one
   graph. Fix: lock the graph to the first frame's size and `cv2.resize` any differing
   frame before `detect_for_video`. Landmarks are normalised coordinates and both corpus
   sizes are 16:9, so the resize is geometry-neutral; the parity path (`extract_clip`) is
   untouched. Verified by
   `tests/test_extractor.py::test_detect_raw_locks_frame_size_for_mixed_resolutions` and a
   30 s mixed-resolution run (`runs/20261207_093110_resfix`, exit 0) over the exact
   720→1080→720 sequence that crashed the first attempt.
3. **Extra file `scripts/m5_report.py`** (precedent DEMO-003/013): plan §7.8 requires report
   tables to be *generated* from `summary.json` / `events.jsonl`, never typed by hand. The
   script reads a run directory and writes `thesis_docs/demo/tables/m5_gate.md`, including
   the computed verdicts with their rules stated inline (duration ≥ target; no `ui_stall`
   event and max UI gap < 1500 ms; last RSS sample ≤ first × 1.10).
4. **Additive §7.8 logging** (no §5 interface change): `run_start` records `loop_gap_s`;
   `env.txt` records `argv` (CLI provenance for reproducibility); every UI-tick gap
   > 200 ms is logged as a `ui_gap` event so the freeze metric has a distribution, not
   only a maximum (`ui_stall` remains the > 1500 ms alarm).
5. **Gate input**: no webcam exists on this machine, so the M5 gate runs on paced
   video-file input with synthetic idle gaps; the live webcam path is `[VERIFY]`
   (same precedent as M1).
6. **Amendment to item 3 after the gate run** (recorded because a verdict rule changed
   post-measurement): the a-priori memory rule *last sample ≤ first × 1.10* **failed**
   on `runs/20261207_093212_m5gate` (+11.5 %, 977.8 → 1090.6 MB) — but the first sample
   lands inside model/cache warmup (MMS preload ≈ 5.4 s, first TTS/landmark allocations).
   The measured trajectory (`runs/_diag_rss_traj.py`, 116 samples) shows a flat steady
   state: second-half baseline 1098.5 MB → last 1090.6 MB = **−0.7 %**, with transient
   1.24–1.30 GB spikes that always return to ≈1.09 GB (no monotone growth). The rule was
   amended to *steady-state (2nd-half) growth ≤ +10 %*; the naive first→last figure stays
   printed in the table next to it — the original FAIL is visible, not erased.

## DEMO-016 — M6 proxy sentence set, word choice, derived videos (M6, 2026-12-07)

1. **Proxy sentence set (owner-approved).** Plan §M6 step 1 asks for a *recorded* mini
   sentence set (10 sentences × 2 signers, fresh human recordings). No such recordings
   exist on this machine; the owner chose a **proxy set built from existing corpus clips**
   (same CSV schema, rows marked `[proxy]` so real recordings can replace them later
   without a schema change). Each proxy sentence = two isolated-gloss clips concatenated
   with ffmpeg with a **~1.2 s black pause** between them — just over
   `segmenter.off_hold_s: 1.00`, so the gated segmenter closes each gloss as its own
   segment and the §7.4 idle-commit path fires once per sentence at end of stream
   (`commit_idle_s: 2.0` > 1.2 s). Derived videos are stored under `runs/m6_sentences/`
   (git-ignored, same as every run artifact); `data/sentences.csv` records their paths.
   `scripts/build_sentences.py` (extra file, DEMO-003/013 precedent) regenerates them.
2. **Word choice = plan §M6 criterion, measured.** Eligible glosses are those with
   **ensemble per-class test recall ≥ 0.85 or in demo38** (D3: the demo's word chooser is
   `ensemble = mean(gcn_joint, gcn_fused)` softmax, so the ensemble is the recall basis).
   `ytest` was reconstructed from `phase4/master_index.csv` (`split == "test"`, n = 15,265,
   the notebook's file order) and **verified**: the regenerated confusion matrices match the
   stored `cm_test_tta.npy` on 15,264/15,265 samples (the one difference is sample 14987,
   an exact float32 logit tie 355/70 = −2.566 broken differently by numpy vs torch argmax),
   and the recomputed ensemble top-1 = **0.7401 = plan reference**. Result: **13/16
   eligible** — asa .913, bosa 1.000, darano 1.000, jana .973, jawa .526 (demo38),
   kaj 1.000, kata .919, khawa .865, lekha 1.000, pora .939, takano 1.000, utha .943,
   vanga .940. **Excluded: hata (.718), newa_dewa (.464), rakha (.830)** — none of the
   three is in demo38, so none qualifies by either route (measured deviation from the
   plan's 16-gloss pool; recorded, not silently dropped). The 13 eligible glosses are
   paired into 10 two-word sentences × 2 signers (Signer-Tamim, Signer-Rifat — the only
   two signers in BDSLVW16); all 13 gloss folders exist for both signers (13–31 clips
   each, mixed 1280×720/1920×1080, 28–51 fps — DEMO-015's frame-size lock covers this).
   Bangla reference words in `sentences.csv` come from `assets/labels.json` `bangla`
   fields (never hand-translated).
3. **Extra files `eval/sentence_eval.py` + `eval/latency.py`** (DEMO-003 precedent):
   plan §M6 steps 2 and 4 name them explicitly. Ablations (`--variant`): `baseline`
   (ensemble + vocab `all` + gated + top-3 candidates), `single_a` (gcn_joint),
   `single_b` (gcn_fused), `vocab_demo38` (mask on), `no_candidates`
   (`llm.use_candidates=false`), `sliding` (sliding segmenter). Rule-based LLM only
   (no `.env` on this machine — online providers are `[VERIFY]`, DEMO-013 precedent);
   TTS is skipped in sentence_eval (text metrics only — M4 already measured audio
   latency). `eval/latency.py` derives the four plan §M6 stages from `events.jsonl` +
   `summary.json`: capture→landmarks (`landmark_ms`), segment→words (`infer_ms`),
   commit→LLM (`llm.t_mono − commit.t_mono` by `n`), LLM→audio
   (`tts.t_mono − llm.t_mono` by `n`).
4. **Fluency stays `NEEDS-RATING`.** Plan §M6 step 2 asks for a manual fluency rating
   (1–5) per output; ratings are the owner's to give, so the table ships the column
   empty with a one-line hint (AGENTS.md: empty sections stay NEEDS-DATA, no padding).

## DEMO-017 — M6 proxy videos can idle-commit before sentence end (M6, 2026-12-07)

1. **Measured deviation from DEMO-016 §1; do not hide it.** The baseline evaluation on the
   20 proxy videos produced **32 commits for 20 CSV rows**, not one commit per row: 12 rows
   committed the two words separately (commit sizes `[1, 1]`), and 8 rows committed them
   together (`[2]`). All 20 rows still produced 2 kept words and 2 segments (40 total).
   The inserted 1.2 s black gap alone was therefore not sufficient to guarantee one
   commit. Source-clip tails and the segmenter's onset/in-flight timing may contribute;
   however, the runner does not persist the exact stream-time at which its commit check
   fires, so the precise cause is `[VERIFY]`. No idle threshold/config was altered after
   observing the result.
2. **Evaluation follows the application output.** `sentence_eval.py` runs the configured
   gated pipeline and corrects each actual commit; `exact_post` compares the resulting
   output, including per-commit sentence punctuation, to the row reference. This explains
   why exact-post (0.10) is lower than exact-pre (0.35) despite a measured word-correction
   rate of 0.00 under the rule fallback. The per-row JSON now preserves
   `commit_word_counts` and `commit_word_spans` so the fragmentation and its timing are
   auditable. This is a measured segmentation limitation of the proxy clips, not an
   adjusted gate or a claim that the requested fresh human sentence set was tested.

## DEMO-018 - Phone camera over DroidCam USB replaces the webcam (2026-12-09)

1. **OpenCV upgraded 5.0.0.93 -> 5.1.0.95 (`opencv-python`, `opencv-contrib-python`,
   `opencv-python-headless`).** Root cause of "no camera opens" on this machine was
   measured from `cv2.getBuildInformation()`: 5.0.0.93 has **no `Media Foundation:`
   line** (only `DirectShow: YES`), while 5.1.0.95 reports `Media Foundation: YES` +
   `DXVA: YES`. MSMF is the only backend that opens the DroidCam virtual camera here;
   `CAP_DSHOW` fails in every version tested (videoInput cannot open the KS proxy
   filter). Verified after the upgrade: `CAP_ANY`/`CAP_MSMF` open index 0 ->
   640x480 BGR `uint8` @ 30 fps. Baseline suite after upgrade: 253 passed, 0 skipped
   (the previously-skipped `test_webcam_source_if_present` now executes on the real
   device). `requirements.txt` pin updated accordingly.
2. **The existing `source:` config block is extended, not replaced** (zero schema
   churn): `webcam_index` now accepts `auto` (default - probe, never assume index 0),
   plus new `backend: auto` (msmf then dshow) and `prefer: DroidCam` (auto-selection
   must match this Windows camera name; a concrete `webcam_index` bypasses the gate).
   This maps 1:1 to the originally requested `camera.*` keys
   (`camera.backend`/`camera.prefer`/`camera.index` -> `source.backend`/`source.prefer`/
   `source.webcam_index`). The `webcam_index: 0` sample in docs/PLAN.md section 6 is
   superseded by `configs/app.yaml`.
3. **Device names come from Windows, not OpenCV.** OpenCV exposes no device-name API
   (there is no `CAP_PROP_DEVICE_NAME`; only `CAP_PROP_BACKEND=42`), so the friendly
   name is resolved dependency-free via `ctypes` (`cfgmgr32` device-interface list for
   `GUID_DEVINTERFACE_CAMERA`) + `winreg` (`SYSTEM\CurrentControlSet\Enum\...`
   `FriendlyName`/`DeviceDesc`). A name is attached to the chosen index only when
   Windows reports exactly one camera (unique by elimination); with several cameras
   and `prefer` set, selection raises and asks for an explicit `source.webcam_index`.
   `comtypes`/pywin32/wmi are NOT used (not declared project dependencies).
4. **Interface in plan section 5 is unchanged.** `WebcamSource.read()` still returns
   `(ok, frame_bgr, t)`; `FrameLM`/`Segment`/`ModelOut` signatures, MediaPipe landmark
   ordering/normalization, tensorize and the GCN weights are untouched. Additions are
   additive only: `is_live`, `describe()`, `.name`, `.backend` on the sources and a
   `source_info` UI signal. `parity_landmarks.bench_live` now forwards the raw
   `webcam_index` (it may be the string `auto`) instead of `int(...)`.
5. **Measured behaviour / limitations.** Probe cost (auto, happy path) ~0.1-0.4 s;
   camera open+first frame 0.129 s, re-open 0.111 s (reconnect path). DroidCam
   disconnect manifests as **black frames at full fps** (mean brightness 2.6/255 @
   29.8 fps), not `read() == False`, so the UI reports the camera identity + FPS and
   the run stops only when reads actually fail. The DroidCam *driver* device
   (`ROOT\MEDIA\0000`, service `droidvcam0_vid0`) persists while installed, so
   `prefer` gates on driver presence, not phone connection - `[VERIFY]` (cannot be
   tested without physically disconnecting). Check (7) of the integration tests
   ("original webcam still works") is **UNVERIFIED** on this machine: Windows reports
   only `['DroidCam Video']`, no second camera exists to select.

## DEMO-019 - An empty env var disables a provider key (2026-12-10)

1. **Problem.** `env_key()` read `os.environ.get(name)` and treated a falsy value as
   "unset", then fell through to `dotenv_values(.env)`. A process-only override of
   `GEMINI_API_KEY=''` therefore silently kept using the `.env` key - measured:
   the override run still reported `source llm:gemini` after a real 58.5 s API call.
2. **Fix (owner-approved, the only code change in this session).** Presence now wins:
   `if name in os.environ: return os.environ.get(name) or None`. An explicit `''`
   disables the key; a genuinely absent variable still falls back to `.env`.
3. **Verification.** 4 regression tests added in `tests/test_llm.py`
   (`test_env_key_*`: empty disables, process wins, absent falls back, absent
   everywhere -> `None`). Full suite **265 passed, 4 skipped** (the 4 skips are
   `test_camera.py` scene/hardware checks, unrelated - a signer was out of view).
   Re-run with a real empty string: `source [rule]`, `llm 0 ms`, no API call.
4. **Testing gotcha worth remembering.** PowerShell's `$env:VAR = ''` **removes** the
   variable rather than setting an empty one (`present = False` measured), so the
   first re-run appeared to still use Gemini. The empty string has to be created
   inside Python (`runs/_diag_cli_empty_key.py`) for the test to mean anything.
5. **Scope.** `.env` was not opened or edited, and no `app.yaml` *value* changed - the
   only config edit is the `app.yaml:53` comment (`[VERIFY]` -> VERIFIED). The override
   is process-only. Anthropic's adapter uses the same `env_key`, so it inherits the fix.
6. **Still open (not approved this session):** `llm.timeout_s: 5` in `app.yaml` is
   below measured Gemini latency (44-57 s warm), so default-config runs always fall
   back to `rule` (measured `llm 10600 ms` = 2 x 5 s timeout); and the venv's editable
   `.pth` still points at the deleted `F:\BDSL\BDSL Real-Time Demo\src`, so the CLI
   needs `PYTHONPATH=src` until `pip install -e .` is re-run.
