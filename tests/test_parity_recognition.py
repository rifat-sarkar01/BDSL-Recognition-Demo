"""M2 tests for eval/parity_recognition.py (sampling, gate math, table).

No MediaPipe, no checkpoints: the heavy extraction/scoring loop is exercised by
the real gate run; these tests cover the pure pieces — sampling, Δ/gate math,
mode choice and the markdown table.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bdsl_app.eval import parity_recognition as pr
from bdsl_app.eval.sample_eval import score


# ------------------------------------------------------------------- scoring ---

def _probs(n: int, n_classes: int, seed: int) -> np.ndarray:
    p = np.abs(np.random.default_rng(seed).normal(size=(n, n_classes)))
    return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)


def _pred_bundle(n: int, seed: int = 0) -> dict:
    return {"30": {"gcn_joint": {"tta": _probs(n, 550, seed),
                                 "no_tta": _probs(n, 550, seed + 1)},
                   "gcn_fused": {"tta": _probs(n, 550, seed + 2),
                                 "no_tta": _probs(n, 550, seed + 3)}}}


def test_add_ensemble_is_the_mean_of_members() -> None:
    pred = _pred_bundle(12)
    pr.add_ensemble(pred)
    ens = pred["30"]["ensemble"]["tta"]
    want = (pred["30"]["gcn_joint"]["tta"] + pred["30"]["gcn_fused"]["tta"]) / 2.0
    assert np.allclose(ens, want)
    assert set(pred["30"]) == {"gcn_joint", "gcn_fused", "ensemble"}


def test_collect_scores_scopes_and_datasets() -> None:
    pred = _pred_bundle(20, seed=5)
    pr.add_ensemble(pred)
    y = np.arange(20) % 7
    datasets = np.array(["BdSLW60"] * 12 + ["BDSLW401"] * 8)
    out = pr.collect_scores(pred, y, datasets)

    s = out["30"]
    assert set(s["all"]["tta"]) == set(pr.MODEL_NAMES)
    assert s["all"]["tta"]["gcn_joint"]["n"] == 20
    # lineage scope drops BDSLW401 (DEMO-007)
    assert s["lineage"]["tta"]["gcn_joint"]["n"] == 12
    assert s["lineage"]["no_tta"]["ensemble"]["n"] == 12
    assert set(s["by_dataset"]) == {"BdSLW60", "BDSLW401"}
    assert s["by_dataset"]["BDSLW401"]["tta"]["ensemble"]["n"] == 8
    # ensemble score equals scoring the member mean directly
    want = score(pred["30"]["ensemble"]["tta"], y)
    assert s["all"]["tta"]["ensemble"]["top1"] == want["top1"]


def test_collect_scores_without_lineage_rows_skips_the_scope() -> None:
    pred = _pred_bundle(6, seed=9)
    pr.add_ensemble(pred)
    out = pr.collect_scores(pred, np.arange(6) % 3,
                            np.array(["BDSLW401"] * 6))
    assert out["30"]["lineage"] == {}
    assert set(out["30"]["by_dataset"]) == {"BDSLW401"}


# ---------------------------------------------------------------------- gate ---

def _top1s(tta: float, no_tta: float | None = None) -> dict:
    out = {"tta": {m: {"top1": tta, "top5": min(1.0, tta + 0.1), "n": 100}
                   for m in pr.MODEL_NAMES}}
    if no_tta is not None:
        out["no_tta"] = {m: {"top1": no_tta, "top5": min(1.0, no_tta + 0.1), "n": 100}
                         for m in pr.MODEL_NAMES}
    return out


def test_scope_gate_deltas_and_pass() -> None:
    offline = _top1s(0.7400, 0.7250)
    app = _top1s(0.7350, 0.7200)          # −0.50 pts on both bases
    g = pr.scope_gate(app, offline)
    assert g["pass"] is True
    for m in pr.MODEL_NAMES:
        assert g["bases"]["tta"]["models"][m]["delta_pts"] == -0.5
        assert g["bases"]["tta"]["models"][m]["within_max_delta"] is True


def test_scope_gate_fails_past_two_points() -> None:
    offline = _top1s(0.7400)
    app = _top1s(0.7199)                  # −2.01 pts
    g = pr.scope_gate(app, offline)
    assert g["pass"] is False
    assert g["bases"]["tta"]["models"]["gcn_joint"]["delta_pts"] == -2.01
    assert g["bases"]["tta"]["models"]["gcn_joint"]["within_max_delta"] is False


def test_scope_gate_boundary_is_inclusive() -> None:
    g = pr.scope_gate(_top1s(0.7400 - 0.02), _top1s(0.7400))
    assert g["bases"]["tta"]["models"]["gcn_joint"]["delta_pts"] == -2.0
    assert g["bases"]["tta"]["models"]["gcn_joint"]["within_max_delta"] is True
    assert g["pass"] is True


def test_scope_gate_skips_basis_missing_on_one_side() -> None:
    # app scored on the TTA basis only → the no-TTA comparison is skipped
    g = pr.scope_gate(_top1s(0.74), _top1s(0.74, 0.70))
    assert set(g["bases"]) == {"tta"}
    assert g["pass"] is True


def test_choose_mode_picks_best_and_breaks_ties_toward_30() -> None:
    def scores(null_top1: float, t30_top1: float) -> dict:
        return {mode: {"all": {"tta": {"ensemble": {"top1": t}},
                               "no_tta": {"ensemble": {"top1": t}}}}
                for mode, t in (("null", null_top1), ("30", t30_top1))}

    assert pr.choose_mode(scores(0.70, 0.74)) == "30"
    assert pr.choose_mode(scores(0.76, 0.74)) == "null"
    assert pr.choose_mode(scores(0.74, 0.74)) == "30"      # tie → training basis
    with pytest.raises(ValueError):
        pr.choose_mode({})


# ----------------------------------------------------------------- sampling ---

def _master_csv(path: Path, n_a: int, n_b: int) -> None:
    lines = ["uid,dataset,split,label_index_global,trimmed_len"]
    for i in range(n_a):
        lines.append(f"a{i},BdSLW60,test,{i % 550},80")
    for i in range(n_b):
        lines.append(f"b{i},BDSLW401,train,{i % 550},80")     # train split: excluded
    for i in range(n_b):
        lines.append(f"c{i},BDSLW401,test,{i % 550},80")
    path.write_text("\n".join(lines), encoding="utf-8")


def test_sample_rows_filters_split_and_missing_files(tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    master = tmp_path / "master_index.csv"
    _master_csv(master, n_a=60, n_b=40)
    tensors = tmp_path / "tensors"
    monkeypatch.setattr(pr, "BDSL_MASTER", master)
    monkeypatch.setattr(pr, "BDSL_TENSORS", tensors)

    video_paths = {("BdSLW60", f"a{i}"): f"X/a{i}.mp4" for i in range(60)}
    video_paths.update({("BDSLW401", f"c{i}"): f"X/c{i}.mp4" for i in range(40)})
    del video_paths[("BdSLW60", "a0")]                      # video missing
    for ds, uid in list(video_paths):
        p = tensors / ds / f"{uid}.npy"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
    (tensors / "BDSLW401").joinpath("c1.npy").unlink()      # tensor missing

    rows, dropped = pr.sample_rows(10, 42, ("BdSLW60", "BDSLW401"), video_paths)

    assert len(rows) == 10
    assert dropped == {"no_video": 1, "no_tensor": 1}
    counts = rows["dataset"].value_counts().to_dict()
    assert counts["BdSLW60"] in (5, 6) and counts["BDSLW401"] in (4, 5)
    assert sum(counts.values()) == 10
    assert "train" not in rows["split"].tolist()
    assert rows.iloc[0]["video_path"].endswith(".mp4")
    assert rows.iloc[0]["tensor_path"].endswith(".npy")
    assert ("BdSLW60", "a0") not in set(zip(rows["dataset"], rows["uid"]))
    assert ("BDSLW401", "c1") not in set(zip(rows["dataset"], rows["uid"]))


def test_sample_rows_impossible_n_raises(tmp_path: Path,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    master = tmp_path / "master_index.csv"
    _master_csv(master, n_a=5, n_b=5)
    monkeypatch.setattr(pr, "BDSL_MASTER", master)
    monkeypatch.setattr(pr, "BDSL_TENSORS", tmp_path / "tensors")
    video_paths = {("BdSLW60", f"a{i}"): "x.mp4" for i in range(5)}
    with pytest.raises(SystemExit, match="cannot sample"):
        pr.sample_rows(50, 42, ("BdSLW60",), video_paths)


# -------------------------------------------------------------------- table ---

def _scored(top1: float, n: int = 100) -> dict:
    return {"n": n, "top1": top1, "top5": min(1.0, top1 + 0.12),
            "macro_f1_present": top1, "top1_ci95": [top1 - 0.05, top1 + 0.05],
            "n_classes_present": 42}


def _basis(top1: float) -> dict:
    return {"gcn_joint": _scored(top1), "gcn_fused": _scored(top1 - 0.01),
            "ensemble": _scored(top1 + 0.01)}


def _results(gate_pass: bool = True, delta: float = -0.5) -> dict:
    modes = ["null", "30"]
    offline_all = {"tta": _basis(0.74), "no_tta": _basis(0.725)}
    app_all = {"tta": {m: _scored(v["top1"] + delta / 100)
                       for m, v in offline_all["tta"].items()},
               "no_tta": {m: _scored(v["top1"] + delta / 100)
                          for m, v in offline_all["no_tta"].items()}}
    scores = {"offline": {"all": offline_all,
                          "lineage": offline_all,
                          "by_dataset": {"BdSLW60": offline_all,
                                         "BDSLW401": offline_all}}}
    for mode in modes:
        scores[mode] = {"all": app_all, "lineage": app_all,
                        "by_dataset": {"BdSLW60": app_all, "BDSLW401": app_all}}
    frozen = {
        "gcn_joint": {"tta": {"top1": 0.7260, "top5": 0.8651},
                      "no_tta": {"top1": 0.7252, "top5": 0.8654}, "source": "m.json"},
        "gcn_fused": {"tta": {"top1": 0.7126, "top5": 0.8573},
                      "no_tta": {"top1": 0.7097, "top5": 0.8570}, "source": "m.json"},
        "ensemble": {"tta": {"top1": 0.7401, "top5": 0.8771, "n": 15265,
                             "per_dataset": {"BdSLW60": {"top1": 0.7717}}},
                     "no_tta": None, "source": "results_tuned.json"},
    }
    models_tta = {m: {"delta_pts": delta, "within_max_delta": gate_pass}
                  for m in pr.MODEL_NAMES}
    return {
        "timestamp": "2026-12-06T00:00:00", "n_target": 500, "n_ok": 500,
        "seed": 42, "datasets": ["BdSLW60", "BDSLW401"], "modes": modes,
        "flip_tta": True, "torch_threads": 2, "chosen_mode": "30",
        "versions": {"python": "3.14.4", "mediapipe": "1.0.0", "opencv": "5.0.0"},
        "scores": scores, "frozen": frozen,
        "gate": {"primary_basis": "tta", "chosen_mode": "30", "pass": gate_pass,
                 "scope_all": {"bases": {"tta": {"models": models_tta,
                                                 "pass": gate_pass}}},
                 "scope_lineage": {"n": 480, "pass": gate_pass,
                                   "bases": {"tta": {"models": models_tta,
                                                     "pass": gate_pass}}},
                 "reason": None},
    }


def test_write_table_pass_and_structure(tmp_path: Path,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pr, "THESIS_TABLES", tmp_path)
    out = pr.write_table(_results(gate_pass=True))
    text = out.read_text(encoding="utf-8")

    assert out == tmp_path / "parity.md"
    assert "**PASS**" in text
    assert "03-lineage subset" in text
    assert "-0.50 pts" in text
    assert "results_tuned.json" in text
    assert "BDSLW401" in text
    assert "nan" not in text

    # every markdown table block keeps a constant column count
    block: list[int] = []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            block.append(line.count("|"))
        elif block:
            assert len(set(block)) == 1, f"ragged table: {block}"
            block = []


def test_write_table_fail_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pr, "THESIS_TABLES", tmp_path)
    res = _results(gate_pass=False, delta=-3.2)
    res["gate"]["reason"] = "n_ok=498 < 500 usable clips (2 extraction errors)"
    text = pr.write_table(res).read_text(encoding="utf-8")
    assert "**FAIL**" in text
    assert "n_ok=498" in text
    assert "-3.20 pts" in text


def test_frozen_references_reads_the_tuned_runs() -> None:
    frozen = pr.frozen_references()
    assert set(frozen) == {"gcn_joint", "gcn_fused", "ensemble"}
    if pr.TUNED_RESULTS.exists():                      # author's machine only
        ens = frozen["ensemble"]["tta"]
        assert ens["top1"] == pytest.approx(0.7401, abs=1e-4)
        assert ens["per_dataset"]["BdSLW60"]["top1"] == pytest.approx(0.7717, abs=1e-4)
        assert frozen["ensemble"]["no_tta"] is None
    else:
        assert "[MISSING]" in frozen["ensemble"]["source"]
