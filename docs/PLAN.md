# BDSL Real-Time Demo — FINAL Implementation Plan (v2)

**Project:** Real-Time Sign Language Recognition and Text-Speech Generation Using Computer Vision and Deep Learning
**Owner:** Rifat Sarkar (solo) · **Date:** 2026-12-01 · **Supersedes:** `BDSL_DEMO_PLAN.md` (v1)
**Design goal of v2:** every decision is locked, every interface is frozen, every milestone has a numeric gate and a copy-paste prompt, so **any** coding agent (free or paid) or Claude-in-chat can implement it without guessing.

---

## 1. How to use this plan

1. Save this file as `docs/PLAN.md` in the repo. Save §14 as `AGENTS.md`.
2. Work **one milestone at a time** (§8). Paste the common preamble + that milestone's prompt (§9) into the agent.
3. The agent must **stop at the gate**, report **measured numbers**, and wait for your "go".
4. **Mode A — coding agent** (Antigravity / any model): it reads the repo and runs code itself.
5. **Mode B — Claude in chat** (when agent credits run out): paste the milestone prompt plus the previous milestone's output/logs; Claude writes the files; you run the commands and paste results back.
6. Anything unknown is marked `[VERIFY]`: the agent must find it in the real code/files, never invent it.

---

## 2. Locked decisions

| ID | Decision | Locked value |
|---|---|---|
| D1 | Pipeline | Webcam/video → MediaPipe landmarks → word segmenter → 2 models (side by side) → word sequence → LLM grammar fix → TTS |
| D2 | The two models | **gcn_joint** (Model A) and **gcn_fused** (Model B) |
| D3 | Word chosen for the sentence | **Ensemble** = mean of A and B probabilities (74.01% top-1 offline); A and B still shown separately |
| D4 | UI | PySide6 desktop app, built **last** (after a working headless CLI) |
| D5 | Inference | PyTorch CPU; ONNX Runtime only if the latency gate fails |
| D6 | Landmarks | Exactly the original extraction code/params (parity first); faster API only if FPS gate fails, then re-run parity |
| D7 | LLM | One interface, adapters for Anthropic and Gemini, provider order set in config; final fallback = rule-based join. Output must be strict JSON |
| D8 | TTS | `gTTS` (bn) primary; **MMS-TTS Bengali (`facebook/mms-tts-ben`)** offline fallback; playback with Qt `QMediaPlayer` |
| D9 | Live vocabulary | Full 550 classes by default; optional **demo-vocabulary mask** (the 38-word health set) |
| D10 | Segmenter | Motion-gated state machine (primary); sliding-window (fallback mode) |
| D11 | Privacy | Never save webcam frames; logs hold landmarks, text, timings only; only text goes to the LLM |
| D12 | Public release | None (decision D-28); checkpoints/tensors stay private, git-ignored |

---

## 3. Frozen facts

| Item | Value |
|---|---|
| Classes | 550 canonical glosses (Bangla script), `F:\BDSL\manifests\phase3_v1` |
| Features | 144-d per frame = left hand 63 + right hand 63 + upper-body pose 18 (48 landmark rows × 3); shoulder-midpoint subtraction, shoulder-width division, NaN gaps interpolated |
| Tensor | 128 frames, **front-aligned** (fixed from centre-padded on 2026-11-29; val F1 48.87 → 64.41) |
| Test results (top-1 / top-5 / macro-F1) | gcn_joint 72.60 / 86.51 / 75.32 · gcn_fused 71.26 / 85.73 / 75.02 · transformer 60.77 / 78.91 / 62.56 · ensemble gcn_fused+gcn_joint **74.01 / 87.71 / 77.09** |
| Per-signer top-1 | mean 79.7, SD 14.4, range 53.8–93.5 (9 test entries = 6 persons) |
| 38-word health vocabulary (closed set) | 94.4% top-1 / 99.0% top-5 |
| Source clips | 28–60 fps; dataset clips have 1–3 s idle before signing |
| Hardware | Ryzen 7 7700 (6 cores / 12 threads allocated), Windows; Kaggle 2× T4 used for training only |
| MediaPipe | 1.0.0 installed; version behind the old stored arrays **not recorded** |

---

## 4. Architecture

```
Source (webcam | video file)
  └─▶ Extractor  → FrameLM (144-d, normalized)
        └─▶ Segmenter (gated | sliding) → Segment (128×144, front-aligned)
              └─▶ Recognizer: Model A | Model B → ensemble
                    └─▶ WordFilter (accept / uncertain, dedupe, vocab mask)
                          └─▶ Sentence buffer ─(commit)─▶ LLMCorrector → sentence_bn
                                                           └─▶ TTS → audio
```

### 4.1 Repo layout

```
bdsl_app/
  AGENTS.md  README.md  pyproject.toml  .env.example  .gitignore
  configs/app.yaml
  assets/labels.json  assets/demo_vocab.json  assets/checkpoints/   # checkpoints git-ignored
  data/sentences.csv                                                # mini sentence test set
  docs/PLAN.md  docs/INPUTS.md  docs/DECISIONS.md
  src/bdsl_app/
    types.py  config.py  logging_utils.py
    io/source.py
    landmarks/extractor.py  landmarks/normalize.py
    segment/gate.py  segment/sliding.py  segment/tensorize.py
    models/registry.py  models/ensemble.py  models/defs/      # model classes copied from training code
    postproc/words.py
    llm/base.py  llm/anthropic_adapter.py  llm/gemini_adapter.py  llm/rule_fallback.py  llm/prompt.py  llm/validate.py
    tts/base.py  tts/gtts_backend.py  tts/mms_backend.py  tts/player.py
    pipeline/runner.py        # headless pipeline, used by CLI and UI
    ui/main_window.py  ui/widgets.py
    cli.py
    eval/parity_landmarks.py  eval/parity_recognition.py  eval/segmenter_eval.py  eval/latency.py  eval/sentence_eval.py
  scripts/calibrate_segmenter.py
  tests/
  runs/<timestamp>/{events.jsonl,config_snapshot.yaml,env.txt}     # git-ignored
thesis_docs/demo/{progress.md,tables/,figures/}
```

### 4.2 Threads (UI build only)

`Capture → q_frames(maxsize=2, drop-oldest) → Landmark+Segment thread → q_seg → Inference worker → q_words → Orchestrator → LLM+TTS worker → Qt signals → UI`. The UI thread only renders. Webcam preview may be mirrored for the user; **landmarks always come from the un-mirrored frame**.

---

## 5. Frozen interfaces (`types.py` and signatures)

```python
from dataclasses import dataclass
import numpy as np

@dataclass
class FrameLM:
    t: float                      # seconds since source start
    vec: np.ndarray | None        # (144,) float32 normalized; None if pose/hands unusable
    hands: tuple[bool, bool]      # (left_present, right_present)

@dataclass
class Segment:
    t_start: float
    t_end: float
    x: np.ndarray                 # (128,144) float32, front-aligned; pad value/mask = training code [VERIFY]
    n_valid: int                  # real frames before padding

@dataclass
class ModelOut:
    name: str                     # "gcn_joint" | "gcn_fused" | "ensemble"
    probs: np.ndarray             # (550,) softmax
    topk: list[tuple[int, float]] # k=5, sorted desc
    ms: float                     # inference latency

@dataclass
class WordEvent:
    t_start: float
    t_end: float
    a: ModelOut
    b: ModelOut
    ens: ModelOut
    status: str                   # "accepted" | "uncertain"
    idx: int                      # ensemble top-1 class

@dataclass
class SentenceResult:
    words: list[WordEvent]
    words_chosen: list[str]
    sentence_bn: str
    source: str                   # "llm:anthropic" | "llm:gemini" | "rule"
    audio_path: str | None
    timings_ms: dict[str, float]

class Extractor:   def process(self, frame_bgr: np.ndarray, t: float) -> FrameLM: ...
class Segmenter:   def push(self, f: FrameLM) -> list[Segment]: ...; def flush(self) -> list[Segment]: ...
class Recognizer:  def predict(self, seg: Segment) -> tuple[ModelOut, ModelOut, ModelOut]: ...   # A, B, ensemble
class WordFilter:  def decide(self, t0: float, t1: float, a, b, ens) -> WordEvent | None: ...
class LLMCorrector:def correct(self, words: list[WordEvent], labels: list[str]) -> tuple[list[str], str, str]: ...  # chosen, sentence, source
class TTSBackend:  def speak(self, text: str) -> str | None: ...                                       # returns audio path
```

Do not change these signatures without recording a decision in `docs/DECISIONS.md`.

---

## 6. Configuration (`configs/app.yaml`)

Values marked `# CAL` are placeholders; **M3 must replace them with measured values** and record how they were measured.

```yaml
source:
  webcam_index: 0
  target_fps: 30
  width: 640
  height: 480
  mirror_preview: true          # preview only; landmarks use the raw frame

landmarks:
  # copy the exact MediaPipe API/params from the original extraction script [VERIFY]
  api: "same_as_extraction"
  frame_skip: 1                 # raise only if FPS gate fails, then re-run parity

segmenter:
  mode: gated                   # gated | sliding
  on_hold_s: 0.15               # CAL
  off_hold_s: 0.50              # CAL
  min_len_s: 0.40               # CAL
  max_len_s: 4.00               # CAL
  pre_pad_s: 0.20               # CAL
  post_pad_s: 0.20              # CAL
  y_rest: 0.80                  # CAL: wrist y (shoulder-width units, y down) below which hands count as resting
  v_move: 0.50                  # CAL: smoothed wrist speed (shoulder-widths per second)
  speed_ema: 0.5                # CAL
  sliding: {window_s: 1.8, stride_s: 0.3, dedupe_s: 1.0}

tensor:
  length: 128
  align: front
  resample_to_fps: null         # null = native; M2 compares native vs 30 fps and picks one

models:
  a: {name: gcn_joint, ckpt: assets/checkpoints/gcn_joint.pt}
  b: {name: gcn_fused, ckpt: assets/checkpoints/gcn_fused.pt}
  torch_threads: 2
  flip_tta: false

words:
  tau: 0.35                     # CAL on val: min ensemble top-1 prob to be "accepted"
  margin: 0.10                  # CAL on val: min top1-top2 margin
  dedupe_s: 1.0
  commit_idle_s: 2.0
  vocab_preset: all             # all | demo38

llm:
  provider_order: [anthropic, gemini, rule]
  anthropic: {model: claude-haiku-5-5}
  gemini:    {model: gemini-flash-latest}   # [VERIFY] exact model id when keys are set up
  timeout_s: 5
  retries: 1
  temperature: 0
  use_candidates: true          # send top-3 per word

tts:
  backend_order: [gtts, mms]
  mms_model: facebook/mms-tts-ben
  cache_dir: runs/tts_cache

logging:
  runs_dir: runs
  save_frames: false            # must stay false (D11)
```

API keys only in `.env` (`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`); never printed or logged.

---

## 7. Component specifications

### 7.1 Landmarks (parity-critical)

- Import the **original** extraction and normalization code into `landmarks/` (refactor into `normalize.py` if it is a script). Prove the refactor is identical by re-running it on ≥ 50 clips and comparing to the stored `.npy`.
- Hand ordering, selfie-mirror handling, interpolation, and the 6 pose keypoints are whatever the original code does `[VERIFY]`.
- Live loop must hold ≥ 20 FPS. If not: lower resolution → `frame_skip: 2` with interpolation → Tasks API Hands+Pose. After **any** change, re-run `parity_landmarks` and `parity_recognition`.

### 7.2 Segmenter (gated)

Per frame, in seconds (fps-independent):

```
hands_any  = any hand present
wrist_y    = min y of wrist(s) present                 # smaller = higher (image y down)
speed      = EMA( max wrist displacement per second )  # shoulder-width units
active     = hands_any and (wrist_y < y_rest or speed > v_move)

IDLE:     on_t = on_t + dt if active else 0
          if on_t >= on_hold_s: state=SIGNING; t_start = t - on_t - pre_pad_s
SIGNING:  off_t = 0 if active else off_t + dt
          if off_t >= off_hold_s:  emit [t_start, t - off_t + post_pad_s]; state=IDLE
          elif t - t_start >= max_len_s: emit [t_start, t]; t_start = t   # forced cut, stay SIGNING
emit only if (t_end - t_start) >= min_len_s
```

`tensorize.py` turns a segment's frames into the exact training tensor: same trim rule as the stored data `[VERIFY idle-trim logic]`, NaN interpolation, optional fps resample, front-aligned to 128, same pad value/mask.

**Calibration (`scripts/calibrate_segmenter.py`):** run the extractor on ≥ 200 **val-split raw clips** (which include the 1–3 s idle lead-in), derive idle vs signing frame statistics (wrist y, speed), choose `y_rest, v_move, *_hold_s, pads` that minimize boundary error against the idle-trim ground truth, and write the numbers + the error histogram to `thesis_docs/demo/tables/segmenter_calibration.md`.

**Sliding mode:** every `stride_s`, take the last `window_s`, tensorize, run models; keep windows passing `tau`/`margin`; suppress repeats within `dedupe_s`.

### 7.3 Recognition

- Load `gcn_joint` and `gcn_fused` with their exact model definitions and Optuna hyperparameters from the training code `[VERIFY]` (copy the classes into `models/defs/`). `eval()`, `torch.no_grad()`, `torch.set_num_threads(models.torch_threads)`.
- `predict`: one call per segment, both models, softmax; ensemble = mean of probs; top-5 for each.
- Vocabulary mask: zero classes outside the preset, renormalize (applied to A, B and ensemble).
- Latency: A+B < 100 ms per segment on this CPU; if not, export ONNX/int8 and require top-1 agreement ≥ 99% with PyTorch on 500 val clips.

### 7.4 Word post-processing

- `accepted` if ensemble top-1 prob ≥ `tau` and (top1 − top2) ≥ `margin`; otherwise `uncertain` (kept, flagged).
- Drop an event if its top-1 equals the previous event's top-1 and starts within `dedupe_s` of it.
- Sentence commit when idle ≥ `commit_idle_s` or the user presses Commit.
- Calibrate `tau`, `margin` on the val split via segment-level precision/recall; record the chosen values.

### 7.5 LLM grammar correction

**Input JSON** (built from the sentence buffer):

```json
{"words": [
  {"top": [["আমি", 0.81], ["তুমি", 0.10], ["সে", 0.04]], "status": "accepted"},
  {"top": [["ভাত", 0.66], ["রুটি", 0.20], ["পানি", 0.05]], "status": "accepted"},
  {"top": [["খাওয়া", 0.58], ["যাওয়া", 0.21], ["আসা", 0.07]], "status": "uncertain"}
]}
```

**System prompt (use verbatim; keep in `llm/prompt.py`):**

```
You convert a sequence of recognized Bangla Sign Language (BDSL) glosses into ONE natural, grammatical Bangla sentence.

The user message is JSON: a list of positions, each with candidate words (most likely first) and a status.

Rules:
1. For each position choose exactly one word from THAT position's candidates. Prefer the first; choose another only when the sentence is clearly more coherent with it.
2. Write sentence_bn in natural Bangla word order using the chosen words. You may add or change ONLY grammatical elements: case markers, verb inflection and tense, auxiliary verbs, postpositions, conjunctions, punctuation (use "।" or "?").
3. Never add new content words (nouns, main verbs, adjectives, names). Never drop a chosen word except an obvious duplicate.
4. If the sequence cannot be made meaningful, output the chosen words in order with minimal fixes.
5. Output ONLY a JSON object, no prose, no code fences:
{"words_chosen": [<one string per position>], "sentence_bn": "<sentence>", "changed": true|false}

Examples:
Input words (top-1 only): আমি, ভাত, খাওয়া  → {"words_chosen":["আমি","ভাত","খাওয়া"],"sentence_bn":"আমি ভাত খাই।","changed":true}
Input words (top-1 only): আমি, স্কুল, যাওয়া → {"words_chosen":["আমি","স্কুল","যাওয়া"],"sentence_bn":"আমি স্কুলে যাই।","changed":true}
Input words (top-1 only): তুমি, নাম, কী      → {"words_chosen":["তুমি","নাম","কী"],"sentence_bn":"তোমার নাম কী?","changed":true}
```

**Validation (`llm/validate.py`), reject and fall through on any failure:**
- Parses as JSON; has the 3 keys.
- `len(words_chosen) == number of positions`, and each chosen word is in that position's candidate list.
- `sentence_bn` non-empty, ≥ 80% Bangla-script characters (ignoring spaces/punctuation), length ≤ 2.5 × the joined chosen words.

**Fallbacks:** retry once → next provider in `provider_order` → `rule_fallback`: join top-1 words with spaces and end with "।". Cache by hash of the input JSON. Timeout 5 s. The UI always shows the raw words next to the corrected sentence.

### 7.6 TTS

- `speak(text)` → audio file path; cache by text hash in `runs/tts_cache`.
- Order from config: `gtts` (needs internet) then `mms` (offline; load once at start-up in a worker thread).
- Playback via `QMediaPlayer`; a new sentence stops the old audio; a TTS failure shows a status message and never crashes the app.
- **Download and test the MMS model with the network off before the defense.**

### 7.7 UI (M5)

- **Left:** live video + skeleton overlay, FPS, state badge (IDLE / SIGNING / PROCESSING).
- **Centre, side by side:** Model A panel and Model B panel; each lists top-5 with probability bars for the latest segment; highlight when A and B agree/disagree.
- **Right:** word chips (click to delete or swap with a top-3 candidate), **Commit**, corrected sentence, **Speak**, auto-speak toggle, LLM/TTS status.
- **Top bar:** Webcam / Open video, Start/Stop, Clear, vocab preset, segmenter mode, LLM on/off, TTS backend.
- Gate: 10-minute run, no freeze, bounded memory.

### 7.8 Logging

`runs/<timestamp>/events.jsonl`: one JSON per event (segment, model outputs, word decision, LLM request/response text, TTS timing) with monotonic timestamps; plus `config_snapshot.yaml` and `env.txt` (`pip freeze`, OS, CPU). All report tables are generated from these files, never typed by hand.

---

## 8. Milestones and gates

Each milestone: do the steps → run the gate → write a note to `thesis_docs/demo/progress.md` (what was built, decisions, **measured numbers**) → commit → stop.

### M0 — Inputs and setup (≈ 0.5 day)
1. Create the repo layout (§4.1), `pyproject.toml`, venv, `.gitignore` (checkpoints, runs, `.env`).
2. Locate and copy into `docs/INPUTS.md` (with file paths) answers to: checkpoints and format; model classes and Optuna hyperparameters; exact feature layout the GCNs consumed (144-d or expanded) and the 6 pose keypoints; the extraction script and its MediaPipe params, hand ordering, mirror handling; idle-trim logic; fps handling and padding value/mask; normalization stats; label map; demo-38 vocabulary; Python and package versions.
3. Write `assets/labels.json` (idx → Bangla gloss + romanized) and `assets/demo_vocab.json`.
4. Load both checkpoints; evaluate on a **stratified sample of 500 stored val/test `.npy` clips**.
- **Gate:** both models load; accuracy on the sample is within ±1 pt of the Kaggle value on the same split basis (if the sample is small, state the confidence interval).

### M1 — Landmark parity and capture (≈ 0.5 day)
1. `io/source.py`: `WebcamSource`, `VideoFileSource` (yield `(frame_bgr, t)`).
2. `landmarks/extractor.py` + `normalize.py` wrapping the original code.
3. `eval/parity_landmarks.py`: for ≥ 50 raw clips with stored `.npy`, align (if the stored array is idle-trimmed, align by best offset or apply the same trim) and report mean/max abs diff per clip.
4. Overlay preview script (draw skeleton, print FPS).
- **Gate:** mean abs diff < 1e-3 on ≥ 95% of clips; ≥ 20 FPS live (or documented fallback with parity re-run).

### M2 — Recognition parity on raw video (≈ 0.5 day)
1. `models/registry.py`, `models/ensemble.py`, `segment/tensorize.py`.
2. `eval/parity_recognition.py`: ≥ 500 stratified raw test-split videos → app extractor → tensorize → A, B, ensemble → top-1/top-5. Compare `resample_to_fps: null` vs `30` and keep the better one.
3. Write `thesis_docs/demo/tables/parity.md` (offline vs app, per model).
- **Gate:** app top-1 within ~2 pts of offline (A 72.6, B 71.3, ensemble 74.0, using the same sampling basis). **If not, fix preprocessing before anything else.**

### M3 — Segmenter + headless pipeline (≈ 1 day)
1. `segment/gate.py`, `segment/sliding.py`, `scripts/calibrate_segmenter.py`; fill the `# CAL` values.
2. `postproc/words.py`; `pipeline/runner.py`; `cli.py` so `python -m bdsl_app.cli --video X.mp4` prints segments, per-model top-3, ensemble word and the word sequence.
3. `eval/segmenter_eval.py`: build streams by concatenating 2–5 val clips with 1.5–3 s artificial idle gaps; measure recall/precision of detected segments (IoU ≥ 0.3 with the true clip span) and word-level correctness.
- **Gate:** segment recall ≥ 85% and spurious segments ≤ 15% on concatenated streams (if missed, record the measured values and the best achievable, then decide with the owner).

### M4 — LLM + TTS, CLI end-to-end (≈ 1 day)  ⟵ first complete demo
1. `llm/*` (prompt, validate, two adapters, rule fallback, cache); unit tests with mocked responses.
2. `tts/*` (gTTS, MMS, cache, player); unit tests with mocks.
3. CLI: `python -m bdsl_app.cli --video X.mp4 --speak` → words → corrected sentence → audio file/playback.
4. Offline test: disable network, confirm rule fallback + MMS.
- **Gate:** video file → spoken Bangla sentence end-to-end; commit-to-audio ≤ 5 s online; invalid LLM output, timeout and no-network all fall through without a crash.

### M5 — UI and live webcam (≈ 1 day)
1. `ui/main_window.py` per §7.7; threads per §4.2.
2. Both webcam and video-file inputs.
- **Gate:** 10-minute live run without freezes; stage latencies visible in the log; side-by-side panels update per segment.

### M6 — Evaluation and report artifacts (≈ 1 day, only what time allows)
1. Record the **mini sentence set**: 10 sentences × 2 signers (you + one consenting volunteer), words chosen from classes with per-class test recall ≥ 0.85 (or the demo-38 set); fill `data/sentences.csv` (`id, video_path, ref_words, ref_sentence_bn, signer`). Store landmarks/derived text, not extra copies of video if avoidable.
2. `eval/sentence_eval.py` outputs: gloss error rate before LLM, word-correction rate by the LLM, exact-match rate of the sentence, manual fluency rating (1–5) for each output.
3. Ablations: single model vs ensemble; vocab mask on/off; top-3 candidates to LLM on/off; gated vs sliding.
4. `eval/latency.py`: per-stage latency (capture→landmarks, segment→words, commit→LLM, LLM→audio).
5. Export tables/figures to `thesis_docs/demo/`.
- **Gate:** every reported number is reproducible from files in `runs/`.

---

## 9. Agent prompts (copy-paste)

### 9.1 Common preamble (prepend every time)

> Read `docs/PLAN.md` and `AGENTS.md` fully. Work ONLY on the milestone named below. Follow the frozen interfaces (§5) and config (§6). Do not invent facts: if a value is unknown, search the real code/files, quote the file path, or mark `[VERIFY]` and ask me. Use the original extraction/normalization code; never reimplement preprocessing. When done, run the gate, write the numbers to `thesis_docs/demo/progress.md`, summarize what you measured (not what you hope), and STOP.

### 9.2 Per milestone

- **M0:** "Milestone M0. Create the repo layout, pinned environment, AGENTS.md (from plan §14) and configs/app.yaml. Fill docs/INPUTS.md by answering every item in M0 step 2 from the real code under F:\BDSL (quote paths). Write assets/labels.json and assets/demo_vocab.json. Load gcn_joint and gcn_fused and evaluate on a stratified 500-clip sample of stored .npy files. Report accuracy vs the Kaggle numbers."
- **M1:** "Milestone M1. Implement io/source.py, landmarks/extractor.py, normalize.py wrapping the ORIGINAL extraction code, eval/parity_landmarks.py and an overlay preview. Report mean/max abs diff over ≥50 clips and live FPS."
- **M2:** "Milestone M2. Implement models/registry.py, ensemble.py, segment/tensorize.py and eval/parity_recognition.py. Run on ≥500 stratified raw test videos, compare native vs 30 fps resampling, write thesis_docs/demo/tables/parity.md. If top-1 is more than ~2 pts below offline, find the preprocessing mismatch before continuing."
- **M3:** "Milestone M3. Implement segment/gate.py, sliding.py, scripts/calibrate_segmenter.py, postproc/words.py, pipeline/runner.py and cli.py. Replace every `# CAL` value in app.yaml with measured numbers and document how. Build concatenated streams and report segment recall/precision."
- **M4:** "Milestone M4. Implement llm/* (prompt verbatim from plan §7.5, validation, anthropic+gemini adapters, rule fallback, cache) and tts/* (gTTS, MMS offline, cache, player) with mocked unit tests. Extend the CLI to go video → words → corrected sentence → audio. Test with the network disabled and with malformed LLM output."
- **M5:** "Milestone M5. Implement the PySide6 UI per plan §7.7 using pipeline/runner.py and the thread layout in §4.2. Support webcam and video file. Never block the UI thread. Run a 10-minute soak test and report FPS, latency and memory."
- **M6:** "Milestone M6. Implement eval/sentence_eval.py and eval/latency.py, run the ablations in plan M6, and export tables and figures to thesis_docs/demo/. Every number must come from files in runs/."

---

## 10. Evaluation summary

| Metric | Method | Target |
|---|---|---|
| Landmark parity | app vs stored `.npy` | mean abs diff < 1e-3 on ≥ 95% of clips |
| Recognition parity | ≥ 500 raw test videos | within ~2 pts of offline |
| Segmentation | concatenated streams | recall ≥ 85%, spurious ≤ 15% |
| Live FPS | 30 fps webcam, Ryzen 7700 | ≥ 20 |
| Inference latency | A+B per segment | < 100 ms |
| Segment end → words on screen | log | < 300 ms |
| Commit → audio start | log, online | ≤ 5 s |
| Sentence quality | mini set | gloss error rate before/after LLM, exact match, fluency 1–5 |
| Robustness | network off, API error, no hands, bad lighting | no crash; fallback shown |

Report honestly: 74.01% is **open-set, signer-independent** top-1; per-signer range 53.8–93.5; the demo is isolated-word recognition chained by segmentation, **not** true continuous recognition (CTC is future work).

---

## 11. Schedule and cut line

If you start on 2 Dec (defense possibly 6–7 Dec; supervisor wants documentation first, so cap demo work and keep report writing in parallel):

| Day | Work | Output for the report |
|---|---|---|
| 2 Dec | M0, M1 | parity table (landmarks) |
| 3 Dec | M2, start M3 | recognition parity table |
| 4 Dec | finish M3, M4 | first end-to-end CLI demo |
| 5 Dec | M5 (basic UI) — **freeze at end of day** | screenshots, demo recording |
| after | M6 as time allows | sentence/latency/ablation tables |

**Cut line:** Must = M0–M4. Should = M5 basic UI, latency table. Could = M6 ablations, sliding mode, ONNX. Anything not passing its gate by the freeze goes into the report as **future work**, not as implemented.

---

## 12. Risks and fallbacks

| Risk | Mitigation |
|---|---|
| Preprocessing mismatch | M1/M2 hard gates; never skip |
| Segmenter errors | calibrate on val; sliding fallback; word chips editable in UI |
| Live accuracy below offline | demo-38 vocabulary mask; good light, plain background, ~2 m distance; rehearse with pre-chosen sentences |
| Low FPS | resolution ↓ → frame_skip → Tasks API (re-run parity) |
| LLM hallucination | candidate-constrained prompt + validation + raw words shown |
| No internet at venue | MMS offline TTS + rule fallback, tested with network off |
| Agent invents facts | `[VERIFY]` rule, milestone gates with measured numbers |
| Time pressure | cut line in §11; M0–M2 results are report-ready even if the UI isn't |
| Consent/licensing | record only consenting volunteers; no frames saved; no public release (D-28) |

---

## 13. Report artifact map (DIU template v2.1)

| Chapter | From the demo |
|---|---|
| 3 Design and Methodology | architecture diagram, preprocessing parity, segmenter design, LLM prompt design, TTS choice |
| 4 Implementation and Results | parity table, segmentation results, latency table, sentence-quality and ablation tables, UI screenshots |
| 5 Engineering Standards and Design Challenges | privacy (no frames stored), API-key handling, reproducibility (pinned env, logs), offline fallbacks, real-time constraints |
| 6 Conclusion | limits: isolated-word model, signer variance, no true continuous recognition; future work: CTC, sentence data, more signers, on-device deployment |

---

## 14. `AGENTS.md` (copy-paste)

```
# AGENTS.md — BDSL demo

## Working process
- Follow docs/PLAN.md. One milestone at a time. Stop at each gate and report measured numbers.
- Before coding a milestone, restate its gate in your own words and list the files you will touch.
- After each milestone: update thesis_docs/demo/progress.md, run tests, commit.

## Truthfulness
- Never invent checkpoint configs, feature layouts, MediaPipe parameters, file paths or results.
- Unknown = mark [VERIFY] in docs/INPUTS.md and ask the owner.
- Report measured numbers only; never write a target as if it were a result.

## Code rules
- Do not change the interfaces in plan §5 without recording a decision in docs/DECISIONS.md.
- Reuse the original extraction/normalization code; do not reimplement preprocessing.
- Python type hints; small modules; no global state; config from configs/app.yaml.
- UI thread must never block; heavy work in worker threads; bounded queues, drop-oldest.

## Testing
- Every stage has a pytest unit test. LLM and TTS tests use mocks; no network in tests.
- Parity and evaluation scripts write results to runs/ and thesis_docs/demo/tables/.

## Security and privacy
- Secrets only in .env (git-ignored); never print or log keys.
- Never save webcam frames; logs contain landmarks, text and timings only.
- Only text (never video or landmarks) is sent to the LLM.
- Checkpoints, tensors, runs/ and .env are git-ignored; no public release.
```

---

## 15. Definition of done

1. Webcam and video-file input both work.
2. Each segment shows Model A and Model B predictions side by side, plus the ensemble word.
3. A multi-word signed sequence produces a corrected Bangla sentence and spoken audio.
4. With the network disabled, rule-based text and MMS TTS still work.
5. Parity, segmentation, latency and sentence-quality tables are generated from logged runs.
6. `thesis_docs/demo/` holds the report artifacts; README explains setup and run.
