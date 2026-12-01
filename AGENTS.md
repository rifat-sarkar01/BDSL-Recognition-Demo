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
