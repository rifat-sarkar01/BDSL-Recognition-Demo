"""M2 tests: models/ensemble.py (plan §7.3 / decision D3).

Uses small randomly-initialised ``SignGCN`` instances so no checkpoint (and no
network) is needed: the ensemble maths and the plan §5 ``Recognizer`` contract
are what is under test, not the trained weights.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from bdsl_app.models.defs.stgcn import SignGCN, build_adjacency
from bdsl_app.models.ensemble import (
    EnsembleRecognizer,
    build_recognizer,
    mean_probs,
    model_out,
    topk_probs,
)
from bdsl_app.types import Segment

N_CLASSES = 7


def _model(in_ch: int, seed: int) -> SignGCN:
    torch.manual_seed(seed)
    m = SignGCN(in_ch, N_CLASSES, build_adjacency(), widths=(8, 8, 8),
                dropout=0.0, head_dropout=0.0)
    m.eval()
    return m


def _segment(n_valid: int = 50, seed: int = 0) -> Segment:
    x = np.random.default_rng(seed).normal(size=(128, 144)).astype(np.float32)
    return Segment(t_start=0.0, t_end=2.0, x=x, n_valid=n_valid)


def _probs(n: int, seed: int) -> np.ndarray:
    p = np.abs(np.random.default_rng(seed).normal(size=(n, N_CLASSES))).astype(np.float32)
    return p / p.sum(axis=1, keepdims=True)


# ------------------------------------------------------------- pure helpers ---

def test_mean_probs_is_elementwise_average() -> None:
    a, b = _probs(4, 1), _probs(4, 2)
    got = mean_probs(a, b)
    assert got.shape == a.shape and got.dtype == np.float32
    assert np.allclose(got, (a + b) / 2.0)
    assert np.allclose(got.sum(axis=1), 1.0, atol=1e-6)


def test_mean_probs_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        mean_probs(_probs(4, 1), _probs(3, 2))


def test_topk_probs_sorted_descending() -> None:
    probs = np.array([0.1, 0.6, 0.05, 0.2, 0.03, 0.02], dtype=np.float32)
    top = topk_probs(probs, k=3)
    assert top == [(1, pytest.approx(0.6)), (3, pytest.approx(0.2)),
                   (0, pytest.approx(0.1))]
    assert len(topk_probs(probs, k=99)) == len(probs)   # k > n_classes is safe


def test_model_out_fills_plan_fields() -> None:
    out = model_out("ensemble", _probs(1, 3)[0], ms=12.5)
    assert out.name == "ensemble"
    assert out.probs.shape == (N_CLASSES,)
    assert len(out.topk) == 5 and out.ms == 12.5
    assert [p for _, p in out.topk] == sorted((p for _, p in out.topk), reverse=True)


# ------------------------------------------------------- EnsembleRecognizer ---

def test_predict_returns_a_b_ensemble() -> None:
    rec = EnsembleRecognizer(_model(6, 0), _model(12, 1))
    a, b, ens = rec.predict(_segment())
    assert (a.name, b.name, ens.name) == ("gcn_joint", "gcn_fused", "ensemble")
    for out in (a, b, ens):
        assert out.probs.shape == (N_CLASSES,)
        assert np.isclose(out.probs.sum(), 1.0, atol=1e-5)
        assert len(out.topk) == 5 and out.ms >= 0.0
    assert np.allclose(ens.probs, (a.probs + b.probs) / 2.0)   # D3
    assert ens.ms == a.ms + b.ms                               # §7.3 A+B budget


def test_predict_honours_n_valid() -> None:
    rec = EnsembleRecognizer(_model(6, 2), _model(12, 3))
    full = rec.predict(_segment(n_valid=128))[2].probs
    short = rec.predict(_segment(n_valid=10))[2].probs
    assert not np.allclose(full, short)                        # lengths mask is live


def test_flip_tta_averages_the_mirrored_pass() -> None:
    plain = EnsembleRecognizer(_model(6, 4), _model(12, 5), flip_tta=False)
    tta = EnsembleRecognizer(_model(6, 4), _model(12, 5), flip_tta=True)
    seg = _segment()
    a0, b0, e0 = plain.predict(seg)
    a1, b1, e1 = tta.predict(seg)
    assert not np.allclose(a0.probs, a1.probs)
    assert np.isclose(a1.probs.sum(), 1.0, atol=1e-5)
    assert np.allclose(e1.probs, (a1.probs + b1.probs) / 2.0)
    assert a1.ms >= a0.ms                                       # second pass costs time


def test_build_recognizer_reads_config() -> None:
    cfg = {"models": {"a": {"name": "gcn_joint"}, "b": {"name": "gcn_fused"},
                      "flip_tta": True}}
    models = {"gcn_joint": _model(6, 6), "gcn_fused": _model(12, 7)}
    rec = build_recognizer(cfg, models=models)
    assert (rec.name_a, rec.name_b, rec.flip_tta) == ("gcn_joint", "gcn_fused", True)
    assert rec.model_a is models["gcn_joint"]
