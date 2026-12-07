"""Headless CLI — plan §M3 step 2: ``python -m bdsl_app.cli --video X.mp4``.

Prints the detected segments, each model's top-3, the ensemble word and the
word sequence for one video file.

Output is **romanised ASCII only**: the Windows console on this machine is
cp1252 (measured: printing a Bangla label raises ``UnicodeEncodeError``), and
AGENTS.md forbids inventing display paths.  The Bangla text the LLM/TTS path
(M4) consumes comes from ``assets/labels.json`` in-process, never from this
printout.  Uncertain words are marked ``*`` in the word sequence.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .config import REPO_ROOT, load_config
from .pipeline.runner import PipelineRunner, RunResult

LABELS_PATH = REPO_ROOT / "assets" / "labels.json"


def load_labels(path: str | Path | None = None) -> list[str]:
    """Romanised label per class index (``labels[i]['romanised']``)."""
    p = Path(path) if path is not None else LABELS_PATH
    with open(p, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    out = [""] * int(data["num_classes"])
    for e in data["labels"]:
        out[int(e["idx"])] = str(e.get("romanised") or e.get("canonical_id"))
    return out


def format_report(res: RunResult, labels: Sequence[str], top_k: int = 3) -> str:
    """Render one :class:`RunResult` as the CLI's stdout report."""

    def lab(idx: int) -> str:
        return labels[idx] if 0 <= idx < len(labels) else f"cls{idx}"

    n_acc = sum(1 for w in res.words if w.status == "accepted")
    n_unc = sum(1 for w in res.words if w.status == "uncertain")
    lines = [
        f"source: {res.source}",
        f"frames: {res.n_frames}  stream: {res.stream_s:.2f}s  wall: {res.wall_s:.2f}s",
        f"segments: {len(res.segments)}  words: {len(res.words)} "
        f"(accepted {n_acc}, uncertain {n_unc})  sentences: {len(res.sentences)}",
    ]
    for i, s in enumerate(res.segments, 1):
        lines.append(f"[seg {i}] {s.t_start:.2f}-{s.t_end:.2f}s "
                     f"({s.t_end - s.t_start:.2f}s)")
        for out in (s.a, s.b, s.ens):
            top = "  ".join(f"{lab(k)}={p:.2f}" for k, p in out.topk[:top_k])
            lines.append(f"  {out.name:<10} {top}  [{out.ms:.1f} ms]")
        if s.word is None:
            lines.append("  word: (dropped by dedupe)")
        else:
            lines.append(f"  word: {lab(s.word.idx)} [{s.word.status}]")
    if res.words:
        seq = " ".join(lab(w.idx) + ("*" if w.status == "uncertain" else "")
                       for w in res.words)
    else:
        seq = "(none)"
    lines.append(f"word sequence: {seq}")
    for j, sent in enumerate(res.sentences, 1):
        lines.append(f"sentence {j}: " + " ".join(lab(w.idx) for w in sent))
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m bdsl_app.cli",
        description="Headless BDSL demo: video file -> segments -> words (plan §M3).")
    p.add_argument("--video", required=True, help="input video file (.mp4)")
    p.add_argument("--mode", choices=("gated", "sliding"), default=None,
                   help="override segmenter.mode from configs/app.yaml")
    p.add_argument("--vocab", choices=("all", "demo38"), default=None,
                   help="override words.vocab_preset")
    p.add_argument("--top", type=int, default=3, help="top-k shown per model")
    p.add_argument("--config", default=None, help="alternate configs/app.yaml")
    return p


def main(argv: Sequence[str] | None = None,
         runner_factory: Any = PipelineRunner) -> int:
    """CLI entry (``runner_factory`` is injected by tests)."""
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    if args.mode:
        cfg.setdefault("segmenter", {})["mode"] = args.mode
    if args.vocab:
        cfg.setdefault("words", {})["vocab_preset"] = args.vocab

    runner = runner_factory(cfg)
    try:
        res = runner.run_video(args.video)
    except FileNotFoundError:
        print(f"error: video not found: {args.video}", file=sys.stderr)
        return 2
    finally:
        close = getattr(runner, "close", None)
        if callable(close):
            close()
    print(format_report(res, load_labels(), top_k=max(1, args.top)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
