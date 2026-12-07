"""Plan §M6 step 4: per-stage latency of a finished run (DEMO-016).

Four plan §M6 stages, derived from one run directory's ``events.jsonl`` +
``summary.json`` (nothing else):

* **capture → landmarks** — per-frame ``landmark_ms`` (summary.json; the
  landmark thread's detect + overlay + ``segmenter.push`` stage, n =
  frames processed);
* **segment → words** — per-segment ``infer_ms`` from the ``segment``
  events (``recognizer.predict`` + ``word_filter.decide``; cross-checked
  against ``summary.json latency_ms.infer_ms`` in tests);
* **commit → LLM** — ``llm.t_mono − commit.t_mono`` joined by the event
  ``n`` (queue wait + corrector wall);
* **LLM → audio** — ``tts.t_mono − llm.t_mono`` joined by ``n`` (same
  worker, sequential: the ``llm`` event is logged after the corrector, the
  ``tts`` event after ``speak``).

Percentiles use the same nearest-rank rule as ``RunStats._pct`` (summary
main_window: ``sorted[round(q*(n-1))]``, 2 dp) so every number matches
``summary.json``.

Outputs: ``runs/m6_latency_<run>.json`` +
``thesis_docs/demo/tables/m6_latency.md``.

Usage::

    python -m bdsl_app.eval.latency --run runs/20261207_093212_m5gate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from ..config import REPO_ROOT

THESIS_TABLES = REPO_ROOT.parent / "thesis_docs" / "demo" / "tables"

STAGES = ("capture_to_landmarks", "segment_to_words",
          "commit_to_llm", "llm_to_audio")


def pct(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile — identical to ``RunStats._pct``."""
    if not values:
        return None
    s = sorted(float(v) for v in values)
    return round(s[min(len(s) - 1, int(round(q * (len(s) - 1))))], 2)


def stats(values: Sequence[float]) -> dict[str, Any]:
    """n / p50 / p95 / max (2 dp), the summary.json latency_ms shape."""
    return {"n": len(values),
            "p50": pct(values, 0.50),
            "p95": pct(values, 0.95),
            "max": pct(values, 1.00)}


def load_run(run_dir: Path | str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    run_dir = Path(run_dir)
    ev_path = run_dir / "events.jsonl"
    sm_path = run_dir / "summary.json"
    if not ev_path.exists() or not sm_path.exists():
        raise FileNotFoundError(f"need {ev_path} and {sm_path}")
    with open(ev_path, "r", encoding="utf-8") as fh:
        events = [json.loads(line) for line in fh if line.strip()]
    with open(sm_path, "r", encoding="utf-8") as fh:
        summary = json.load(fh)
    return events, summary


def paired_spans(events: Sequence[dict[str, Any]], first: str,
                 second: str) -> tuple[list[float], dict[str, int]]:
    """``second.t_mono − first.t_mono`` for every ``n`` present in both."""
    t_first = {e["n"]: float(e["t_mono"]) for e in events
               if e.get("kind") == first and "n" in e}
    t_second = {e["n"]: float(e["t_mono"]) for e in events
                if e.get("kind") == second and "n" in e}
    spans = [round((t_second[n] - t_first[n]) * 1000.0, 2)
             for n in sorted(t_first.keys() & t_second.keys())]
    meta = {"first_n": len(t_first), "second_n": len(t_second),
            "paired": len(spans),
            "unpaired_first": len(t_first.keys() - t_second.keys()),
            "unpaired_second": len(t_second.keys() - t_first.keys())}
    return spans, meta


def compute(run_dir: Path | str) -> dict[str, Any]:
    """All four §M6 stages for one run directory."""
    events, summary = load_run(run_dir)
    seg_landmark = [float(e["landmark_ms"]) for e in events
                    if e.get("kind") == "segment"
                    and e.get("landmark_ms") is not None]
    seg_infer = [float(e["infer_ms"]) for e in events
                 if e.get("kind") == "segment"
                 and e.get("infer_ms") is not None]
    c2l_spans, c2l_meta = paired_spans(events, "commit", "llm")
    l2a_spans, l2a_meta = paired_spans(events, "llm", "tts")
    lat = summary.get("latency_ms", {})
    return {
        "run_dir": str(run_dir),
        "stages": {
            "capture_to_landmarks": {
                "source": "summary.json latency_ms.landmark_ms (per frame)",
                **{k: v for k, v in lat.get("landmark_ms", {}).items()}},
            "segment_to_words": {
                "source": "events.jsonl segment.infer_ms",
                **stats(seg_infer),
                "summary_crosscheck": lat.get("infer_ms"),
                "segment_landmark_crosscheck": stats(seg_landmark)},
            "commit_to_llm": {
                "source": "events: llm.t_mono - commit.t_mono (by n)",
                **stats(c2l_spans), "pairing": c2l_meta,
                "summary_crosscheck": lat.get("llm_ms")},
            "llm_to_audio": {
                "source": "events: tts.t_mono - llm.t_mono (by n)",
                **stats(l2a_spans), "pairing": l2a_meta,
                "summary_crosscheck": lat.get("tts_ms")},
        },
        "counts": summary.get("counts", {}),
        "run": summary.get("run", {}),
    }


def write_table(res: dict[str, Any],
                tables_dir: Path = THESIS_TABLES) -> Path:
    """Markdown table -> thesis_docs/demo/tables/m6_latency.md."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    path = tables_dir / "m6_latency.md"
    run_id = Path(res["run_dir"]).name
    lines = [
        "# M6 per-stage latency (plan §M6 step 4)",
        "",
        f"- run `{run_id}` (`events.jsonl` + `summary.json` only); JSON "
        f"`runs/m6_latency_{run_id}.json`",
        "- percentiles: nearest-rank, identical rule to `summary.json` "
        "(`RunStats._pct`)",
        "",
        "| stage | source | n | p50 ms | p95 ms | max ms |",
        "|---|---|---|---|---|---|",
    ]
    labels = {"capture_to_landmarks": "capture → landmarks",
              "segment_to_words": "segment → words",
              "commit_to_llm": "commit → LLM",
              "llm_to_audio": "LLM → audio"}
    for key in STAGES:
        s = res["stages"][key]
        lines.append(f"| {labels[key]} | {s['source']} | {s.get('n', '—')} "
                     f"| {s.get('p50', '—')} | {s.get('p95', '—')} "
                     f"| {s.get('max', '—')} |")
    lines += ["", "Notes:", ""]
    c2l = res["stages"]["commit_to_llm"]
    l2a = res["stages"]["llm_to_audio"]
    if c2l["pairing"]["unpaired_first"] or c2l["pairing"]["unpaired_second"]:
        lines.append(f"- commit→LLM pairing: {c2l['pairing']}")
    if l2a["pairing"]["unpaired_first"] or l2a["pairing"]["unpaired_second"]:
        lines.append(f"- LLM→audio pairing: {l2a['pairing']}")
    x_llm = c2l.get("summary_crosscheck") or {}
    x_tts = l2a.get("summary_crosscheck") or {}
    if x_llm:
        lines.append(f"- provider-internal `llm_ms` from summary.json "
                     f"(corrector wall): {x_llm}")
    if x_tts:
        lines.append(f"- provider-internal `tts_ms` from summary.json "
                     f"(speak wall): {x_tts}")
    lines += ["- capture→landmarks is per frame (summary.json); the other "
              "stages are per segment / per committed sentence.",
              "- online LLM latency is `[VERIFY]` (rule-only run, no `.env`)."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="M6 per-stage latency")
    p.add_argument("--run", required=True,
                   help="run directory, e.g. runs/20261207_093212_m5gate")
    args = p.parse_args(argv)

    run_dir = Path(args.run)
    if not run_dir.is_absolute():
        run_dir = REPO_ROOT / run_dir
    res = compute(run_dir)
    out = REPO_ROOT / "runs" / f"m6_latency_{run_dir.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print(f"wrote {out}")
    for key in STAGES:
        s = res["stages"][key]
        print(f"  {key}: n={s.get('n')} p50={s.get('p50')} "
              f"p95={s.get('p95')} max={s.get('max')}")
    table = write_table(res)
    print(f"wrote {table}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
