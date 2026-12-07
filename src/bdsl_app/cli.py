"""Headless CLI — plan §M3 step 2 / §M4 step 3.

``python -m bdsl_app.cli --video X.mp4`` prints the detected segments, each
model's top-3, the ensemble word and the word sequence for one video file.
``--speak`` additionally runs the M4 path: sentence buffer -> LLM correction
(plan §7.5) -> TTS audio file (plan §7.6) and reports commit-to-audio
latency per sentence.

Output is **romanised ASCII only** (Bangla is ASCII-escaped with
``backslashescape``): the Windows console on this machine is cp1252
(measured: printing a Bangla label raises ``UnicodeEncodeError``), and
AGENTS.md forbids inventing display paths.  The Bangla text the LLM/TTS path
consumes comes from ``assets/labels.json`` in-process, never from this
printout.  Uncertain words are marked ``*`` in the word sequence.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

from .config import REPO_ROOT, load_config
from .pipeline.runner import PipelineRunner, RunResult
from .types import SentenceResult

LABELS_PATH = REPO_ROOT / "assets" / "labels.json"


def load_labels(path: str | Path | None = None, key: str = "romanised") -> list[str]:
    """One label string per class index (``labels.json`` entries, e.g. ``romanised``)."""
    p = Path(path) if path is not None else LABELS_PATH
    with open(p, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    out = [""] * int(data["num_classes"])
    for e in data["labels"]:
        out[int(e["idx"])] = str(e.get(key) or e.get("canonical_id"))
    return out


def ascii_safe(text: str) -> str:
    """cp1252-safe rendering of Bangla (``\\uXXXX`` escapes, never invented text)."""
    return text.encode("ascii", "backslashreplace").decode("ascii")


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


# ------------------------------------------------------------------ M4 ------
def speak_sentences(res: RunResult, cfg: dict[str, Any], *,
                    corrector_factory: Callable[[dict], Any] | None = None,
                    tts_factory: Callable[[dict], Any] | None = None,
                    labels_bn: Sequence[str] | None = None) -> list[SentenceResult]:
    """Plan §M4 step 3: every committed sentence -> corrected Bangla -> audio file.

    Timings are recorded per sentence (``llm_wall_ms``, ``tts_ms`` and their
    sum = commit-to-audio, the §M4 gate metric).  Failures fall through: an
    LLM error becomes the rule fallback inside ``Corrector.correct``; a TTS
    failure leaves ``audio_path`` ``None`` (§7.6, never crashes).
    """
    import time as _time

    from .llm import build_corrector
    from .tts import build_tts

    corrector = (corrector_factory or build_corrector)(cfg)
    tts = (tts_factory or build_tts)(cfg)
    labels = list(labels_bn) if labels_bn is not None else load_labels(key="bangla")
    out: list[SentenceResult] = []
    for words in res.sentences:
        t0 = _time.perf_counter()
        chosen, sentence, source = corrector.correct(words, labels)
        llm_ms = (_time.perf_counter() - t0) * 1000.0
        t1 = _time.perf_counter()
        audio = tts.speak(sentence) if sentence else None
        tts_ms = (_time.perf_counter() - t1) * 1000.0
        timings = dict(getattr(corrector, "last_timings_ms", {}) or {})
        timings.update({"llm_wall_ms": round(llm_ms, 1),
                        "tts_ms": round(tts_ms, 1),
                        "commit_to_audio_ms": round(llm_ms + tts_ms, 1)})
        out.append(SentenceResult(words=words, words_chosen=chosen, sentence_bn=sentence,
                                  source=source, audio_path=audio, timings_ms=timings))
    return out


def format_speak(results: Sequence[SentenceResult]) -> str:
    """ASCII-only M4 report lines (Bangla escaped, paths as produced)."""
    lines: list[str] = []
    for j, s in enumerate(results, 1):
        status = "ok" if s.audio_path else "NO AUDIO"
        lines.append(
            f"sentence {j} [{s.source}] ({status}): {ascii_safe(s.sentence_bn)}")
        lines.append(f"  chosen: {ascii_safe(' '.join(s.words_chosen))}")
        lines.append(f"  timing: llm {s.timings_ms.get('llm_wall_ms', 0):.0f} ms  "
                     f"tts {s.timings_ms.get('tts_ms', 0):.0f} ms  "
                     f"commit-to-audio {s.timings_ms.get('commit_to_audio_ms', 0):.0f} ms")
        lines.append(f"  audio: {s.audio_path or '(none)'}")
    if not results:
        lines.append("speak: (no sentences committed)")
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
    p.add_argument("--speak", action="store_true",
                   help="M4: correct each sentence with the LLM and synthesise audio")
    p.add_argument("--config", default=None, help="alternate configs/app.yaml")
    return p


def main(argv: Sequence[str] | None = None,
         runner_factory: Any = PipelineRunner,
         corrector_factory: Callable[[dict], Any] | None = None,
         tts_factory: Callable[[dict], Any] | None = None) -> int:
    """CLI entry (factories are injected by tests)."""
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
    if args.speak:
        spoken = speak_sentences(res, cfg, corrector_factory=corrector_factory,
                                 tts_factory=tts_factory)
        print(format_speak(spoken))
    return 0


if __name__ == "__main__":
    sys.exit(main())
