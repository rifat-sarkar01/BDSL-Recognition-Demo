"""M0 tests: assets built from the real manifests (plan M0 step 3)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS = REPO_ROOT / "assets"
MANIFEST = Path(r"F:\BDSL\manifests\phase3_v1")

pytestmark = pytest.mark.skipif(
    not (ASSETS / "labels.json").exists(),
    reason="assets not built yet (run scripts/build_assets.py)",
)


def _labels() -> dict:
    return json.loads((ASSETS / "labels.json").read_text(encoding="utf-8"))


def test_labels_match_source_manifests() -> None:
    labels = _labels()
    assert labels["num_classes"] == 550
    rows = labels["labels"]
    assert [r["idx"] for r in rows] == list(range(550))

    with open(MANIFEST / "label_index_v1.csv", encoding="utf-8", newline="") as fh:
        src_index = list(csv.DictReader(fh))
    with open(MANIFEST / "gloss_map_v1.csv", encoding="utf-8", newline="") as fh:
        src_map = {r["canonical_id"]: r for r in csv.DictReader(fh)}
    assert len(src_index) == 550
    for row, src in zip(rows, src_index):
        assert row["canonical_id"] == src["canonical_id"]
        gm = src_map[src["canonical_id"]]
        assert row["bangla"] == gm["canonical_bangla"]
        assert row["romanised"] == gm["canonical_romanised"]


def test_demo_vocab_shape_and_consistency() -> None:
    vocab = json.loads((ASSETS / "demo_vocab.json").read_text(encoding="utf-8"))
    assert vocab["n"] == 38 == len(vocab["words"])
    idxs = [w["idx"] for w in vocab["words"]]
    assert len(set(idxs)) == 38, "demo-vocab indices must be unique"
    assert all(0 <= i < 550 for i in idxs)
    assert sum(w["n_test"] for w in vocab["words"]) == 1020  # facts §8 total

    labels = {r["idx"]: r for r in _labels()["labels"]}
    for w in vocab["words"]:
        lab = labels[w["idx"]]
        assert lab["bangla"] == w["bangla"]
        assert lab["romanised"] == w["romanised"]
        assert lab["canonical_id"] == w["canonical_id"]
