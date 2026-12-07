"""Unit tests for eval/sentence_eval.py (plan §M6 steps 2–3, DEMO-016)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from bdsl_app.eval import sentence_eval as se


# ------------------------------------------------------------- metrics ------
def test_edit_distance_cases():
    assert se.edit_distance([], []) == 0
    assert se.edit_distance(["a"], ["a"]) == 0
    assert se.edit_distance(["a"], ["a", "b"]) == 1
    assert se.edit_distance(["a", "b"], ["a", "c"]) == 1
    assert se.edit_distance([], ["a", "b"]) == 2


def test_gwer_normalised_by_ref_length():
    assert se.gwer(["1", "2"], ["1", "2"]) == 0.0
    assert se.gwer(["1", "9"], ["1", "2"]) == 0.5
    assert se.gwer([], ["1", "2"]) == 1.0
    assert se.gwer(["1"], []) == 1.0
    assert se.gwer([], []) == 0.0


def test_exact_match_normalises_danda_whitespace_and_nfc():
    assert se.exact_match("আমি যাই।", "আমি যাই")
    assert se.exact_match("  আমি   যাই  ", "আমি যাই")
    assert not se.exact_match("", "")
    assert not se.exact_match("আমি যাই", "আমি আসি")


def test_correction_stats_counts_edits_and_length_delta():
    assert se.correction_stats(["a", "b"], ["a", "b"]) == (0, 0.0)
    assert se.correction_stats(["a", "b"], ["a", "x"]) == (1, 0.5)
    assert se.correction_stats(["a", "b"], ["a"]) == (1, 0.5)
    assert se.correction_stats(["a", "b"], ["x", "a", "b"]) == (1, 0.5)


def test_sentence_metrics_exact_pre_and_post_use_the_reference():
    m = se.sentence_metrics(pred=["1", "2"], ref=["1", "2"],
                            raw_sentence="x y", corrected_sentence="আমি যাই",
                            ref_sentence="আমি যাই",
                            raw_bn=["আমি", "যাই"], chosen=["আমি", "যাই"],
                            source="rule")
    assert m["gwer"] == 0.0
    assert m["exact_pre"] is False          # raw pipeline text ≠ reference
    assert m["exact_post"] is True          # corrected == reference
    assert m["changed"] == 0 and m["correction_rate"] == 0.0


# ------------------------------------------------------------- ablations ----
def test_apply_variant_overrides_and_is_deep():
    cfg = {"words": {"vocab_preset": "all"},
           "llm": {"use_candidates": True},
           "segmenter": {"mode": "gated"}}
    out = se.apply_variant(cfg, "vocab_demo38")
    assert out["words"]["vocab_preset"] == "demo38"
    assert cfg["words"]["vocab_preset"] == "all"        # input untouched
    assert se.apply_variant(cfg, "no_candidates")["llm"]["use_candidates"] is False
    assert se.apply_variant(cfg, "sliding")["segmenter"]["mode"] == "sliding"
    assert se.apply_variant(cfg, "baseline") == cfg
    with pytest.raises(ValueError):
        se.apply_variant(cfg, "bogus")


class _FakeInner:
    def __init__(self):
        self.calls = 0

    def predict(self, seg):
        self.calls += 1
        return "A-out", "B-out", "ENS-out"


def test_single_model_recognizer_forces_ens_to_member():
    inner = _FakeInner()
    ra = se.SingleModelRecognizer(inner, "a")
    assert ra.predict(None) == ("A-out", "A-out", "A-out")
    rb = se.SingleModelRecognizer(inner, "b")
    assert rb.predict(None) == ("B-out", "B-out", "B-out")
    with pytest.raises(ValueError):
        se.SingleModelRecognizer(inner, "c")


# ------------------------------------------------------------ labels/csv -----
def test_load_labels_index_shapes():
    roman, bangla, index = se.load_labels()
    assert len(roman) == len(bangla) == 550
    assert index["asa"] >= 0
    assert roman[index["asa"]] == "asa"
    assert bangla[index["asa"]].strip()


def test_load_sentences_reads_written_csv(tmp_path: Path):
    path = tmp_path / "sentences.csv"
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "video_path", "ref_words",
                                           "ref_sentence_bn", "signer"])
        w.writeheader()
        w.writerow({"id": "s01", "video_path": "runs/x.mp4",
                    "ref_words": "asa bosa", "ref_sentence_bn": "আ খ",
                    "signer": "Tamim"})
    rows = se.load_sentences(path)
    assert rows == [{"id": "s01", "video_path": "runs/x.mp4",
                     "ref_words": "asa bosa", "ref_sentence_bn": "আ খ",
                     "signer": "Tamim"}]
    empty = tmp_path / "empty.csv"
    empty.write_text("id,video_path,ref_words,ref_sentence_bn,signer\n",
                     encoding="utf-8")
    with pytest.raises(ValueError):
        se.load_sentences(empty)


# --------------------------------------------------------------- tables -----
def _row(**kw):
    base = {"id": "s01", "signer": "Tamim", "ref_words": "asa bosa",
            "ref_sentence_bn": "আসা বসা", "gwer": 0.0, "n_pred": 2,
            "pred_words": "asa bosa", "raw_sentence": "আসা বসা",
            "corrected_sentence": "আসা বসা।", "exact_pre": True,
            "exact_post": True, "fluency": se.FLUENCY, "n_ref": 2,
            "source": "rule", "changed": 0, "correction_rate": 0.0,
            "pred_list": [], "ref_list": [], "n_segments": 2,
            "n_commits": 1, "video_path": "x", "stream_s": 1.0,
            "wall_s": 1.0}
    base.update(kw)
    return base


def _summary(**kw):
    base = {"variant": "baseline", "n_rows": 1, "gwer_mean": 0.0,
            "gwer_micro": 0.0, "correction_rate": 0.0, "exact_pre": 1.0,
            "exact_post": 1.0, "words_total": 2, "segments_total": 2,
            "commits_total": 1, "sources": ["rule"], "fluency": se.FLUENCY,
            "wall_s": 1.0}
    base.update(kw)
    return base


def test_write_baseline_table_marks_fluency_needs_rating(tmp_path: Path):
    p = se.write_baseline_table([_row()], _summary(), "run1",
                                tables_dir=tmp_path)
    text = p.read_text(encoding="utf-8")
    assert "m6_sentence_eval" in p.name
    assert "NEEDS-RATING" in text
    assert "run1" in text and "rule" in text


def test_write_ablation_table_lists_all_variants(tmp_path: Path):
    sums = [_summary(variant=v) for v in se.VARIANTS]
    p = se.write_ablation_table(sums, "run1", tables_dir=tmp_path)
    text = p.read_text(encoding="utf-8")
    for v in se.VARIANTS:
        assert v in text
    assert "NEEDS-RATING" in text
