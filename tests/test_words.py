"""Unit tests for postproc/words.py (plan §7.3/§7.4, M3)."""

from __future__ import annotations

import numpy as np

from bdsl_app.config import load_config
from bdsl_app.models.ensemble import model_out
from bdsl_app.postproc.words import VocabWordFilter, load_vocab_indices, mask_probs
from bdsl_app.types import ModelOut

N = 550


def probs_with(top: list[tuple[int, float]]) -> np.ndarray:
    """A (550,) row whose FINAL probabilities are exactly the listed pairs;
    the remainder (1 - sum) is spread uniformly over the unlisted classes."""
    total = sum(v for _, v in top)
    if not total < 1.0:
        raise ValueError("listed probabilities must sum to < 1")
    p = np.full(N, (1.0 - total) / (N - len(top)), dtype=np.float32)
    for idx, v in top:
        p[idx] = np.float32(v)
    return p


def outs(top: list[tuple[int, float]]) -> tuple[ModelOut, ModelOut, ModelOut]:
    p = probs_with(top)
    return (model_out("gcn_joint", p), model_out("gcn_fused", p),
            model_out("ensemble", p))


def test_accepted_when_confident():
    f = VocabWordFilter(tau=0.35, margin=0.10)
    a, b, e = outs([(7, 0.80), (9, 0.10)])
    ev = f.decide(0.0, 1.0, a, b, e)
    assert ev is not None and ev.status == "accepted" and ev.idx == 7


def test_uncertain_on_low_margin():
    f = VocabWordFilter(tau=0.35, margin=0.10)
    a, b, e = outs([(7, 0.40), (9, 0.35)])
    ev = f.decide(0.0, 1.0, a, b, e)
    assert ev is not None and ev.status == "uncertain"   # kept, flagged


def test_uncertain_on_low_tau():
    f = VocabWordFilter(tau=0.35, margin=0.10)
    a, b, e = outs([(7, 0.30), (9, 0.05)])   # final p(top1) = 0.30 < tau
    ev = f.decide(0.0, 1.0, a, b, e)
    assert ev is not None and ev.status == "uncertain"


def test_dedupe_drops_repeated_word_within_window():
    f = VocabWordFilter(tau=0.35, margin=0.10, dedupe_s=1.0)
    a, b, e = outs([(7, 0.80), (9, 0.10)])
    first = f.decide(1.0, 2.0, a, b, e)
    dup = f.decide(1.8, 2.6, a, b, e)          # same top-1, starts 0.8 s later
    assert first is not None
    assert dup is None                          # within dedupe_s of the first


def test_dedupe_keeps_word_after_gap_or_other_class():
    f = VocabWordFilter(tau=0.35, margin=0.10, dedupe_s=1.0)
    a, b, e7 = outs([(7, 0.80), (9, 0.10)])
    _, _, e8 = outs([(8, 0.80), (9, 0.10)])
    assert f.decide(1.0, 2.0, a, b, e7) is not None   # reference word (idx 7)
    assert f.decide(1.5, 2.5, a, b, e8) is not None   # different class kept
    assert f.decide(1.8, 2.8, a, b, e7) is not None   # last was 8, not a repeat
    assert f.decide(2.4, 3.4, a, b, e7) is None       # repeat of 7 within 1.0 s
    # a dropped repeat does NOT move the reference time (previous *event*)
    assert f.decide(3.5, 4.5, a, b, e7) is not None   # 3.5 - 1.8 = 1.7 >= 1.0


def test_mask_probs_identity_and_renormalisation():
    p = probs_with([(7, 0.5), (9, 0.3), (20, 0.19)])   # remainder 0.01 elsewhere
    assert mask_probs(p, None) is not None
    np.testing.assert_array_equal(mask_probs(p, None), p)
    m = mask_probs(p, np.array([7, 9]))
    assert m[20] == 0.0
    assert abs(float(m.sum()) - 1.0) < 1e-5
    assert m[7] > m[9] > 0


def test_mask_changes_the_decision():
    # Raw top-1 is class 20 (outside the vocab, p=0.62, margin 0.52)
    # -> accepted unmasked.  Masked to {7,9,11,13} only 0.34 of the mass is
    # inside the vocab: masked top-1 = 0.10/0.34 ≈ 0.29 < tau and the margin
    # ≈ 0.03 < margin -> uncertain, top-1 inside the mask.
    p = probs_with([(20, 0.62), (7, 0.10), (9, 0.09), (11, 0.08), (13, 0.07)])
    a, b, e = model_out("gcn_joint", p), model_out("gcn_fused", p), model_out("ensemble", p)
    f_masked = VocabWordFilter(tau=0.35, margin=0.10, mask_idx=np.array([7, 9, 11, 13]))
    ev = f_masked.decide(0.0, 1.0, a, b, e)
    assert ev is not None
    assert ev.idx in (7, 9, 11, 13)             # masked top-1 is inside the vocab
    assert ev.status == "uncertain"             # masked mass below tau
    # Same segment unmasked accepts the outside-vocab class
    f_all = VocabWordFilter(tau=0.35, margin=0.10, mask_idx=None)
    ev2 = f_all.decide(0.0, 1.0, a, b, e)
    assert ev2 is not None and ev2.status == "accepted" and ev2.idx == 20


def test_load_vocab_indices_presets():
    assert load_vocab_indices("all") is None
    idx = load_vocab_indices("demo38")
    assert idx is not None and len(idx) == 38
    assert len(set(idx.tolist())) == 38
    import pytest
    with pytest.raises(ValueError):
        load_vocab_indices("nope")


def test_from_config_reads_words_block():
    cfg = load_config()
    f = VocabWordFilter.from_config(cfg)
    assert f.tau == float(cfg["words"]["tau"])
    assert f.margin == float(cfg["words"]["margin"])
    assert f.mask_idx is None                   # default preset is "all"
