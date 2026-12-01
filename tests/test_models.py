"""M0 tests: checkpoint loading and forward pass (plan M0 step 4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bdsl_app.models.registry import (
    EXPECTED_PARAMS,
    build_model_from_checkpoint,
    infer_arch,
    load_checkpoint,
    load_models,
    predict_probs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPTS = {
    "gcn_joint": REPO_ROOT / "assets" / "checkpoints" / "gcn_joint.pt",
    "gcn_fused": REPO_ROOT / "assets" / "checkpoints" / "gcn_fused.pt",
}

pytestmark = pytest.mark.skipif(
    not all(p.exists() for p in CKPTS.values()),
    reason="checkpoints missing (see README setup)",
)


@pytest.mark.parametrize("name", sorted(CKPTS))
def test_load_and_param_count(name: str) -> None:
    model = build_model_from_checkpoint(CKPTS[name], name=name)  # asserts param count internally
    got = sum(p.numel() for p in model.parameters())
    assert got == EXPECTED_PARAMS[name]


@pytest.mark.parametrize("name", sorted(CKPTS))
def test_checkpoint_metadata(name: str) -> None:
    ck = load_checkpoint(CKPTS[name])
    assert set(ck) >= {"model", "epoch", "val_metrics", "config", "in_dim"}
    assert ck["config"]["data"]["num_classes"] == 550
    assert ck["config"]["data"]["T"] == 128


@pytest.mark.parametrize("name", sorted(CKPTS))
def test_forward_shapes_and_softmax(name: str) -> None:
    model = build_model_from_checkpoint(CKPTS[name], name=name)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 128, 144)).astype(np.float32)
    lengths = np.array([128, 54, 1], dtype=np.int64)
    probs = predict_probs(model, x, lengths, batch_size=2)
    assert probs.shape == (3, 550)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    assert np.isfinite(probs).all()


@pytest.mark.parametrize("name", sorted(CKPTS))
def test_eval_deterministic(name: str) -> None:
    model = build_model_from_checkpoint(CKPTS[name], name=name)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 128, 144)).astype(np.float32)
    lengths = np.array([128, 100], dtype=np.int64)
    p1 = predict_probs(model, x, lengths)
    p2 = predict_probs(model, x, lengths)
    assert np.array_equal(p1, p2)


def test_infer_arch_roundtrip() -> None:
    ck = load_checkpoint(CKPTS["gcn_joint"])
    arch = infer_arch(ck["model"])
    assert arch["in_ch"] == 6
    assert arch["num_classes"] == 550
    assert arch["w1"] == 80 and arch["w2"] == 160 and arch["w3"] == 320


def test_load_models_from_config() -> None:
    models = load_models()
    assert set(models) == {"gcn_joint", "gcn_fused"}
    assert all(not m.training for m in models.values())
    # spot-check: a zero (empty) segment yields finite logits
    for m in models.values():
        probs = predict_probs(m, np.zeros((1, 128, 144), np.float32),
                              np.array([1], dtype=np.int64))
        assert np.isfinite(probs).all()
