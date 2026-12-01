# BDSL Real-Time Demo

Real-time Bangla Sign Language (BDSL) recognition and text-speech generation:
webcam/video → MediaPipe landmarks → word segmenter → two GCN models side by side
→ word sequence → LLM grammar fix → TTS.

**Plan:** [docs/PLAN.md](docs/PLAN.md) (v2, frozen decisions D1–D12, milestones M0–M6).
**Agent rules:** [AGENTS.md](AGENTS.md). **Facts found in the training code:** [docs/INPUTS.md](docs/INPUTS.md).

## Status

| Milestone | State |
|---|---|
| M0 Inputs and setup | **done 2026-12-02** — gate passed with CIs (see `thesis_docs/demo/progress.md`) |
| M1 Landmark parity and capture | not started |
| M2 Recognition parity | not started |
| M3 Segmenter + headless pipeline | not started |
| M4 LLM + TTS, CLI end-to-end | not started |
| M5 UI and live webcam | not started |
| M6 Evaluation artifacts | not started |

## Setup

```powershell
cd "F:\BDSL\BDSL Real-Time Demo"

# venv inherits the measured packages from the base Python 3.14 interpreter
py -3.14 -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -e . --no-build-isolation

# checkpoints (git-ignored, D12) — copy from the training outputs:
New-Item -ItemType Directory -Force assets\checkpoints | Out-Null
Copy-Item F:\BDSL\kaggle_outputs\tuned_outputs\runs\gcn_joint_tuned_seed42\best.pt assets\checkpoints\gcn_joint.pt
Copy-Item F:\BDSL\kaggle_outputs\tuned_outputs\runs\gcn_fused_tuned_seed42\best.pt  assets\checkpoints\gcn_fused.pt
```

API keys (optional, for the LLM stage) go into `.env` — see `.env.example`.

## Run (grows with each milestone)

```powershell
# M0: checkpoint evaluation on a stratified sample of stored tensors
.\.venv\Scripts\python.exe -m bdsl_app.eval.sample_eval --n 500 --splits val test

# tests
.\.venv\Scripts\python.exe -m pytest
```

## Privacy (D11/D12)

No webcam frames are ever saved. Logs contain landmarks, text and timings only.
Checkpoints, `runs/`, `.env` are git-ignored; no public release.
