"""Build assets/labels.json and assets/demo_vocab.json (milestone M0 step 3).

Sources (never hand-typed):
  labels      F:\\BDSL\\manifests\\phase3_v1\\label_index_v1.csv  (idx -> canonical_id)
              F:\\BDSL\\manifests\\phase3_v1\\gloss_map_v1.csv    (canonical_id -> romanised/bangla/english)
  demo vocab  F:\\BDSL\\kaggle_outputs\\BDSL_model_run_facts.md section 8
              ("38-word health vocabulary" markdown table, 38 rows)

Run:  python scripts/build_assets.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BDSL_ROOT = Path(r"F:\BDSL")
MANIFEST = BDSL_ROOT / "manifests" / "phase3_v1"
FACTS_MD = BDSL_ROOT / "kaggle_outputs" / "BDSL_model_run_facts.md"
ASSETS = REPO_ROOT / "assets"


def read_gloss_map() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with open(MANIFEST / "gloss_map_v1.csv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    return rows


def read_label_index() -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    with open(MANIFEST / "label_index_v1.csv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            out.append((int(r["label_index_global"]), r["canonical_id"]))
    return out


def parse_demo38_table() -> list[dict[str, object]]:
    """Parse the 38-row markdown table from BDSL_model_run_facts.md section 8."""
    text = FACTS_MD.read_text(encoding="utf-8")
    marker = "38-word health vocabulary"
    start = text.index(marker)
    rows: list[dict[str, object]] = []
    for line in text[start:].splitlines():
        line = line.strip()
        if not line.startswith("|"):
            if rows:
                break
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if not cells or cells[0] in ("romanised", "") or cells[0].startswith("---"):
            continue
        # NOTE: the dataset column contains unescaped pipes (BDSLW200|BDSLW401),
        # so cells after index 3 shift; locate n_test (first all-digit cell from 4).
        if len(cells) < 8:
            continue
        n_test_at = next((i for i in range(4, len(cells)) if re.fullmatch(r"\d+", cells[i])), None)
        if n_test_at is None:
            continue
        rows.append({
            "romanised": cells[0],
            "bangla": cells[1],
            "english": cells[2],
            "role": cells[3],
            "datasets": cells[4:n_test_at],
            "n_test": int(cells[n_test_at]),
        })
        if len(rows) == 38:
            break
    if len(rows) != 38:
        raise SystemExit(f"expected 38 demo-vocab rows, parsed {len(rows)}")
    return rows


def resolve_vocab_idx(word: dict[str, object], gloss: list[dict[str, str]]) -> dict[str, str]:
    """Resolve one demo-vocab word to its canonical row (romanised + datasets + bangla)."""
    name, bangla = str(word["romanised"]), str(word["bangla"])
    datasets = set(word["datasets"])  # type: ignore[arg-type]
    cands = [g for g in gloss if g["canonical_romanised"] == name]
    if not cands:
        cands = [g for g in gloss
                 if g["canonical_id"] == name or g["canonical_id"].endswith(":" + name)]
    if not cands:
        raise SystemExit(f"demo-vocab '{name}': no gloss_map candidate")
    bangla_ok = [g for g in cands if g["canonical_bangla"] == bangla]
    pool = bangla_ok or cands
    if len(pool) > 1:
        ds_ok = [g for g in pool if g["anchor_dataset"] in datasets]
        pool = ds_ok or pool
    if len(pool) != 1:
        raise SystemExit(f"demo-vocab '{name}': ambiguous -> {[g['canonical_id'] for g in pool]}")
    chosen = pool[0]
    if chosen["canonical_bangla"] != bangla:
        raise SystemExit(
            f"demo-vocab '{name}': bangla mismatch gloss_map={chosen['canonical_bangla']!r} "
            f"facts={bangla!r}")
    return chosen


def main() -> int:
    gloss = read_gloss_map()
    label_index = read_label_index()
    if len(label_index) != 550 or len(gloss) != 550:
        raise SystemExit(f"expected 550 classes, got label_index={len(label_index)} gloss_map={len(gloss)}")
    by_id = {g["canonical_id"]: g for g in gloss}
    if len(by_id) != 550:
        raise SystemExit("duplicate canonical_id in gloss_map")

    labels = []
    for idx, cid in label_index:
        g = by_id[cid]
        labels.append({
            "idx": idx,
            "canonical_id": cid,
            "romanised": g["canonical_romanised"],
            "bangla": g["canonical_bangla"],
            "english": g["canonical_english"],
        })
    labels_path = ASSETS / "labels.json"
    labels_path.write_text(
        json.dumps({
            "source": {
                "label_index": str(MANIFEST / "label_index_v1.csv"),
                "gloss_map": str(MANIFEST / "gloss_map_v1.csv"),
                "generated_by": "scripts/build_assets.py",
            },
            "num_classes": len(labels),
            "labels": labels,
        }, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"wrote {labels_path} ({len(labels)} classes)")

    words_src = parse_demo38_table()
    words = []
    for w in words_src:
        g = resolve_vocab_idx(w, gloss)
        idx = next(i for i, cid in label_index if cid == g["canonical_id"])
        words.append({
            "idx": idx,
            "canonical_id": g["canonical_id"],
            "romanised": g["canonical_romanised"],
            "bangla": g["canonical_bangla"],
            "english": g["canonical_english"],
            "n_test": w["n_test"],
        })
    if len({w["idx"] for w in words}) != 38:
        raise SystemExit("demo-vocab label indices are not unique")
    if sum(w["n_test"] for w in words) != 1020:
        raise SystemExit(f"n_test sum {sum(w['n_test'] for w in words)} != 1020 (facts §8)")

    vocab_path = ASSETS / "demo_vocab.json"
    vocab_path.write_text(
        json.dumps({
            "source": {
                "facts_md": str(FACTS_MD),
                "section": "8. 38-word health vocabulary",
                "note": "hand-picked vocabulary (facts md: not thesis-approved); "
                        "closed-set test top-1 94.4% / top-5 99.0% on n=1020 clips",
                "generated_by": "scripts/build_assets.py",
            },
            "name": "demo38",
            "n": len(words),
            "words": words,
        }, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"wrote {vocab_path} ({len(words)} words, n_test sum {sum(w['n_test'] for w in words)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
