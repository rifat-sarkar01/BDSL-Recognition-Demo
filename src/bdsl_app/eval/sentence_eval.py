"""M6 sentence evaluation + ablations — plan §M6 steps 2–3 (DEMO-016).

Runs ``data/sentences.csv`` (the owner-approved **[proxy]** set) through the
headless §5 pipeline, then the LLM corrector (rule-only on this machine —
no ``.env``, online providers are ``[VERIFY]``, DEMO-013 precedent), and
reports per plan §M6 step 2:

* **GWER before the LLM** — word-level edit distance between the pipeline's
  kept word sequence and ``ref_words``, normalised by ``len(ref)``;
* **word-correction rate by the LLM** — committed words whose surface form
  changed (``chosen`` vs the pipeline's own Bangla words) / committed words;
* **exact-match rate** — normalised corrected sentence vs
  ``ref_sentence_bn`` (pre- and post-correction are both recorded);
* **fluency rating** — ``NEEDS-RATING``: the 1–5 rating is the owner's to
  give (AGENTS.md: empty stays NEEDS-RATING, no padding).

Ablations (plan §M6 step 3, ``--variant``): ``baseline``, ``single_a``
(gcn_joint only), ``single_b`` (gcn_fused only), ``vocab_demo38`` (vocab
mask on), ``no_candidates`` (``llm.use_candidates=false``), ``sliding``
(sliding segmenter). TTS is skipped here (text metrics only — M4 already
measured audio latency).

Outputs: ``runs/m6_sentence_eval_<variant>.json`` (full detail) +
``thesis_docs/demo/tables/m6_sentence_eval.md`` (baseline per-sentence) +
``thesis_docs/demo/tables/m6_ablations.md`` (variant comparison).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Sequence

from ..config import REPO_ROOT, load_config
from ..llm.base import Cache, Corrector

THESIS_TABLES = REPO_ROOT.parent / "thesis_docs" / "demo" / "tables"
SENTENCES_CSV = REPO_ROOT / "data" / "sentences.csv"
LABELS_PATH = REPO_ROOT / "assets" / "labels.json"
VARIANTS = ("baseline", "single_a", "single_b", "vocab_demo38",
            "no_candidates", "sliding")
FLUENCY = "NEEDS-RATING"          # owner gives the 1–5 rating (DEMO-016)


# ------------------------------------------------------------- labels/csv --
def load_labels(path: Path | str = LABELS_PATH) -> tuple[list[str],
                                                         list[str],
                                                         dict[str, int]]:
    """(romanised by idx, bangla by idx, romanised -> idx) from labels.json."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    n = 1 + max(int(e["idx"]) for e in data["labels"])
    roman = [""] * n
    bangla = [""] * n
    index: dict[str, int] = {}
    for e in data["labels"]:
        i = int(e["idx"])
        roman[i] = str(e["romanised"])
        bangla[i] = str(e["bangla"])
        index[roman[i]] = i
    return roman, bangla, index


def load_sentences(path: Path | str = SENTENCES_CSV) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        rows = [dict(r) for r in csv.DictReader(fh)]
    if not rows:
        raise ValueError(f"{path} is empty — run scripts/build_sentences.py")
    return rows


# --------------------------------------------------------------- metrics ---
def edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    """Levenshtein distance (two-row DP)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        cur = [i]
        for j, y in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def gwer(pred: Sequence[str], ref: Sequence[str]) -> float:
    """Gloss word error rate before the LLM (edit distance / len(ref))."""
    if not ref:
        return 0.0 if not pred else 1.0
    return round(edit_distance(pred, ref) / len(ref), 4)


def normalize_sentence(s: str) -> str:
    """NFC + whitespace collapse + strip trailing danda/punctuation."""
    s = unicodedata.normalize("NFC", s)
    s = " ".join(s.split())
    return s.rstrip("।.!? ")


def exact_match(a: str, b: str) -> bool:
    na, nb = normalize_sentence(a), normalize_sentence(b)
    return bool(na) and na == nb


def correction_stats(raw_bn: Sequence[str],
                     chosen: Sequence[str]) -> tuple[int, float]:
    """(word edits, rate) — chosen vs pipeline Bangla, insertion-aware."""
    changed = edit_distance(raw_bn, chosen)
    return changed, round(changed / max(1, len(raw_bn)), 4)


def sentence_metrics(pred: Sequence[str], ref: Sequence[str],
                     raw_sentence: str, corrected_sentence: str,
                     ref_sentence: str, raw_bn: Sequence[str],
                     chosen: Sequence[str], source: str) -> dict[str, Any]:
    """All §M6 step 2 metrics for one committed sentence (pure function)."""
    changed, rate = correction_stats(raw_bn, chosen)
    return {
        "gwer": gwer(pred, ref),
        "n_ref": len(ref),
        "n_pred": len(pred),
        "raw_sentence": raw_sentence,
        "corrected_sentence": corrected_sentence,
        "source": source,
        "changed": changed,
        "correction_rate": rate,
        "exact_pre": exact_match(raw_sentence, ref_sentence),
        "exact_post": exact_match(corrected_sentence, ref_sentence),
    }


# ------------------------------------------------------------- ablations ---
def apply_variant(cfg: dict[str, Any], variant: str) -> dict[str, Any]:
    """Deep-copied config with the variant's overrides (DEMO-016)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r} (choose {list(VARIANTS)})")
    out = copy.deepcopy(cfg)
    if variant == "vocab_demo38":
        out.setdefault("words", {})["vocab_preset"] = "demo38"
    elif variant == "no_candidates":
        out.setdefault("llm", {})["use_candidates"] = False
    elif variant == "sliding":
        out.setdefault("segmenter", {})["mode"] = "sliding"
    return out


class SingleModelRecognizer:
    """Ablation wrapper: force ``ens := member A|B`` (plan §M6 step 3).

    The word filter decides on the ensemble output, so returning the chosen
    member for all three slots makes top-1/status/vocab-mask run on that
    model alone.
    """

    def __init__(self, inner: Any, member: str) -> None:
        if member not in ("a", "b"):
            raise ValueError(member)
        self.inner = inner
        self.member = member

    def predict(self, seg: Any) -> tuple[Any, Any, Any]:
        a, b, _ens = self.inner.predict(seg)
        m = a if self.member == "a" else b
        return m, m, m


# ------------------------------------------------------------------ eval ---
def evaluate_rows(rows: Sequence[dict[str, str]], cfg: dict[str, Any],
                  variant: str, models: dict[str, Any] | None = None,
                  ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run every sentence through pipeline + rule corrector for one variant."""
    from ..landmarks.extractor import HolisticExtractor
    from ..models.ensemble import build_recognizer
    from ..pipeline.runner import PipelineRunner

    t_wall = time.perf_counter()
    if variant in ("single_a", "single_b"):
        recognizer: Any = SingleModelRecognizer(
            build_recognizer(cfg, models=models), variant[-1])
    else:
        recognizer = build_recognizer(cfg, models=models)
    corrector = Corrector(cfg, providers=[],
                          cache=Cache(dir_path=REPO_ROOT / "runs"
                                      / "m6_sentence_eval_cache"))
    roman, bangla, index = load_labels()
    out_rows: list[dict[str, Any]] = []

    with HolisticExtractor() as extractor:
        for row in rows:
            # Fresh segmenter + word filter per video: VocabWordFilter's
            # dedupe state (§7.4) is stream-relative and must not leak
            # across videos; extractor/recognizer are shared (expensive).
            runner = PipelineRunner(cfg, extractor=extractor,
                                    recognizer=recognizer)
            res = runner.run_video(str(REPO_ROOT / row["video_path"]))
            runner.close()

            ref = [str(index[w]) for w in row["ref_words"].split()]
            pred = [str(w.idx) for w in res.words]
            raw_bn = [bangla[w.idx] if 0 <= w.idx < len(bangla) else ""
                      for w in res.words]
            raw_sentence = " ".join(x for x in raw_bn if x)
            corrected_parts: list[str] = []
            chosen_all: list[str] = []
            sources: list[str] = []
            for sent in res.sentences:
                chosen, sentence, source = corrector.correct(list(sent),
                                                             bangla)
                chosen_all.extend(chosen)
                corrected_parts.append(sentence)
                sources.append(source)
            corrected = " ".join(corrected_parts)
            m = sentence_metrics(pred, ref, raw_sentence, corrected,
                                 row["ref_sentence_bn"],
                                 [x for x in raw_bn if x], chosen_all,
                                 sources[-1] if sources else "rule")
            m.update({
                "id": row["id"],
                "signer": row["signer"],
                "ref_words": row["ref_words"],
                "ref_sentence_bn": row["ref_sentence_bn"],
                "video_path": row["video_path"],
                "pred_list": pred,
                "ref_list": ref,
                "n_segments": len(res.segments),
                "n_commits": len(res.sentences),
                "commit_word_counts": [len(sent) for sent in res.sentences],
                "commit_word_spans": [
                    {"t_start": round(min(w.t_start for w in sent), 3),
                     "t_end": round(max(w.t_end for w in sent), 3)}
                    for sent in res.sentences if sent],
                "pred_words": " ".join(roman[int(i)] for i in pred),
                "stream_s": round(res.stream_s, 2),
                "wall_s": round(res.wall_s, 2),
                "fluency": FLUENCY,
            })
            out_rows.append(m)
            print(f"[{variant}] {row['id']} {row['signer']}: "
                  f"gwer={m['gwer']} words={m['n_pred']}/{m['n_ref']} "
                  f"exact={int(m['exact_post'])} "
                  f"pred={ascii(m['pred_words'])}")

    n = len(out_rows)
    total_ref = sum(r["n_ref"] for r in out_rows)
    total_pred = sum(r["n_pred"] for r in out_rows)
    total_changed = sum(r["changed"] for r in out_rows)
    summary = {
        "variant": variant,
        "n_rows": n,
        "gwer_mean": round(sum(r["gwer"] for r in out_rows) / max(1, n), 4),
        "gwer_micro": round(sum(edit_distance(r["pred_list"], r["ref_list"])
                                for r in out_rows) / max(1, total_ref), 4),
        "correction_rate": round(total_changed / max(1, total_pred), 4),
        "exact_pre": round(sum(int(r["exact_pre"]) for r in out_rows)
                           / max(1, n), 4),
        "exact_post": round(sum(int(r["exact_post"]) for r in out_rows)
                            / max(1, n), 4),
        "words_total": total_pred,
        "segments_total": sum(r["n_segments"] for r in out_rows),
        "commits_total": sum(r["n_commits"] for r in out_rows),
        "sources": sorted({r["source"] for r in out_rows}),
        "fluency": FLUENCY,
        "wall_s": round(time.perf_counter() - t_wall, 1),
    }
    return out_rows, summary


# --------------------------------------------------------------- tables ----
def write_baseline_table(rows: Sequence[dict[str, Any]],
                         summary: dict[str, Any], run_id: str,
                         tables_dir: Path = THESIS_TABLES) -> Path:
    """Markdown per-sentence table -> thesis_docs/demo/tables/m6_sentence_eval.md."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    path = tables_dir / "m6_sentence_eval.md"
    split_rows = sum(int(r.get("n_commits", 0)) > 1 for r in rows)
    patterns: dict[str, int] = {}
    for row in rows:
        sizes = row.get("commit_word_counts")
        if sizes is not None:
            key = "+".join(str(int(n)) for n in sizes)
            patterns[key] = patterns.get(key, 0) + 1
    lines = [
        "# M6 sentence evaluation — proxy set (DEMO-016), baseline variant",
        "",
        "- source: `data/sentences.csv` [proxy] (10 sentences × 2 signers), "
        "videos `runs/m6_sentences/proxy/`",
        "- pipeline: gated segmenter, vocab `all`, ensemble (gcn_joint + "
        "gcn_fused), top-3 candidates; **rule-based LLM only** (no `.env` — "
        "online providers `[VERIFY]`); TTS skipped (text metrics)",
        f"- run `{run_id}`; source JSON `runs/m6_sentence_eval_baseline.json`",
        "",
        "| id | signer | ref_words | GWER | pred n | pred words | "
        "word-correction rate | corrected sentence | exact pre | exact post | fluency |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['id']} | {r['signer']} | {r['ref_words']} | {r['gwer']} "
            f"| {r['n_pred']} | {r['pred_words']} | {r['correction_rate']} "
            f"| {r['corrected_sentence']} "
            f"| {int(r['exact_pre'])} | {int(r['exact_post'])} "
            f"| {r['fluency']} |")
    lines += [
        "",
        "## Summary",
        "",
        "| metric | value |",
        "|---|---|",
        f"| sentences | {summary['n_rows']} |",
        f"| GWER (mean, pre-LLM) | {summary['gwer_mean']} |",
        f"| GWER (micro, pre-LLM) | {summary['gwer_micro']} |",
        f"| word-correction rate (LLM) | {summary['correction_rate']} |",
        f"| exact-match (pre-LLM) | {summary['exact_pre']} |",
        f"| exact-match (post-LLM) | {summary['exact_post']} |",
        f"| words / segments / commits | {summary['words_total']} / "
        f"{summary['segments_total']} / {summary['commits_total']} |",
        f"| rows split across commits | {split_rows}/{len(rows)} |",
        f"| LLM source(s) | {', '.join(summary['sources'])} |",
        f"| fluency (1–5) | {FLUENCY} — owner to rate each output |",
        "",
        "Fluency is intentionally unfilled (AGENTS.md: NEEDS-RATING, no "
        "padding); the owner rates each output 1–5 in this column.",
        "",
        "Observed commit pattern (DEMO-017): " +
        (", ".join(f"{k}: {v} rows" for k, v in sorted(patterns.items()))
         if patterns else "commit-word grouping not captured in this run JSON."),
        "The inserted 1.2 s black gap did not guarantee one idle-commit per row; "
        "exact causal timing is `[VERIFY]`. Exact-post compares actual per-commit "
        "outputs, including internal danda punctuation.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_ablation_table(summaries: Sequence[dict[str, Any]],
                         run_id: str,
                         tables_dir: Path = THESIS_TABLES) -> Path:
    """Markdown variant comparison -> thesis_docs/demo/tables/m6_ablations.md."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    path = tables_dir / "m6_ablations.md"
    lines = [
        "# M6 ablations — proxy sentence set (DEMO-016)",
        "",
        "- same 20 proxy sentences per variant; rule-based LLM only; "
        "TTS skipped",
        f"- run `{run_id}`; JSONs `runs/m6_sentence_eval_<variant>.json`",
        "",
        "| variant | GWER mean | GWER micro | correction rate | "
        "exact pre | exact post | words | segments | commits | wall s |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        lines.append(
            f"| {s['variant']} | {s['gwer_mean']} | {s['gwer_micro']} "
            f"| {s['correction_rate']} | {s['exact_pre']} "
            f"| {s['exact_post']} | {s['words_total']} "
            f"| {s['segments_total']} | {s['commits_total']} | {s['wall_s']} |")
    lines += [
        "",
        "Notes:",
        "",
        "- `single_a` = gcn_joint only, `single_b` = gcn_fused only "
        "(ensemble replaced by one member).",
        "- `vocab_demo38` masks to the demo-38 vocabulary; only 7 of the 13 "
        "eligible glosses are in demo38 (DEMO-016), so a drop is expected "
        "and reported as measured.",
        "- `no_candidates` sends top-1 instead of top-3 to the LLM; the "
        "rule fallback reads top-1 only, so under the rule-only LLM this "
        "variant is expected to equal `baseline` — online-LLM effect "
        "`[VERIFY]`.",
        "- `sliding` swaps the gated segmenter for sliding windows "
        "(`segmenter.mode: sliding`).",
        "- Sliding GWER can exceed 1 because edit distance includes insertions; "
        "the measured sliding variant emitted more words than the two-word refs.",
        f"- fluency (1–5): {FLUENCY} — owner to rate.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------ main ---
def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="M6 sentence evaluation")
    p.add_argument("--variant", default="baseline",
                   help=f"comma list from {list(VARIANTS)} or 'all'")
    p.add_argument("--config", default=None)
    p.add_argument("--tag", default="m6eval")
    args = p.parse_args(argv)

    variants = (list(VARIANTS) if args.variant == "all"
                else [v.strip() for v in args.variant.split(",") if v.strip()])
    bad = [v for v in variants if v not in VARIANTS]
    if bad:
        raise SystemExit(f"unknown variants {bad} (choose from {list(VARIANTS)})")

    base_cfg = load_config(args.config)
    rows = load_sentences()
    from ..models.registry import load_models
    models = load_models(base_cfg)
    run_id = args.tag
    all_summaries: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    baseline_summary: dict[str, Any] | None = None
    for variant in variants:
        cfg = apply_variant(base_cfg, variant)
        out_rows, summary = evaluate_rows(rows, cfg, variant, models=models)
        out_path = REPO_ROOT / "runs" / f"m6_sentence_eval_{variant}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"run_id": run_id, "variant": variant,
                       "config": cfg,
                       "input_csv": SENTENCES_CSV.relative_to(REPO_ROOT).as_posix(),
                       "summary": summary, "rows": out_rows},
                      fh, ensure_ascii=False, indent=2)
        all_summaries.append(summary)
        if variant == "baseline":
            baseline_rows = out_rows
            baseline_summary = summary
        print(f"[{variant}] summary: {json.dumps(summary, ensure_ascii=True)}")

    if baseline_rows and baseline_summary is not None:
        t1 = write_baseline_table(baseline_rows, baseline_summary, run_id)
        print(f"wrote {t1}")
    if len(all_summaries) > 1:
        t2 = write_ablation_table(all_summaries, run_id)
        print(f"wrote {t2}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
