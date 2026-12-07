"""Unit tests for scripts/build_sentences.py (plan §M6 step 1, DEMO-016)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_sentences.py"


def _load():
    spec = importlib.util.spec_from_file_location("build_sentences", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bs = _load()


# ------------------------------------------------------------ sentence set --
def test_ten_sentences_cover_exactly_the_eligible_glosses():
    assert len(bs.SENTENCES) == 10
    assert all(len(pair) == 2 for pair in bs.SENTENCES)
    # DEMO-016: 13 eligible glosses, every one covered, nothing else
    assert len(bs.ELIGIBLE) == 13
    assert bs.ELIGIBLE == {"asa", "bosa", "darano", "jana", "jawa", "kaj",
                           "kata", "khawa", "lekha", "pora", "takano",
                           "utha", "vanga"}


def test_labels_cover_every_gloss_with_idx_and_bangla():
    labels = bs.load_labels()
    for gloss in bs.ELIGIBLE:
        assert gloss in labels
        assert labels[gloss]["idx"] >= 0
        assert labels[gloss]["bangla"].strip()


def test_sentence_rows_schema_and_bangla_refs():
    assert bs.DEFAULT_OUT.name == "proxy"
    labels = bs.load_labels()
    rows = bs.sentence_rows(labels)
    assert len(rows) == 20                       # 10 sentences × 2 signers
    assert {r["signer"] for r in rows} == set(bs.SIGNERS)
    ids = {r["id"] for r in rows}
    assert ids == {f"s{i:02d}" for i in range(1, 11)}
    for r in rows:
        assert set(r) == {"id", "video_path", "ref_words",
                          "ref_sentence_bn", "signer"}
        words = r["ref_words"].split()
        assert len(words) == 2
        expected = " ".join(labels[w]["bangla"] for w in words)
        assert r["ref_sentence_bn"] == expected
    # each id appears once per signer
    for i in ids:
        assert sum(1 for r in rows if r["id"] == i) == 2


def test_sentence_rows_missing_gloss_raises():
    with pytest.raises(KeyError):
        bs.sentence_rows({"asa": {"idx": 1, "bangla": "x"}},
                         sentences=[("asa", "nope")])


# ------------------------------------------------------------ clip picking --
def test_gloss_clips_sorted_and_missing_folder_raises(tmp_path: Path):
    folder = tmp_path / "Signer-Tamim" / "Asa"
    folder.mkdir(parents=True)
    for name in ("b.mp4", "a.mp4", "skip.txt"):
        (folder / name).write_bytes(b"x")
    clips = bs.gloss_clips(tmp_path, "Tamim", "asa")
    assert [c.name for c in clips] == ["a.mp4", "b.mp4"]
    with pytest.raises(FileNotFoundError):
        bs.gloss_clips(tmp_path, "Tamim", "missing")
    (tmp_path / "Signer-Tamim" / "Empty").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        bs.gloss_clips(tmp_path, "Tamim", "empty")   # folder exists, no clips


def test_pick_clip_cycles_deterministically(tmp_path: Path):
    clips = [tmp_path / f"{i}.mp4" for i in range(3)]
    assert [bs.pick_clip(clips, c).name for c in range(7)] == \
        ["0.mp4", "1.mp4", "2.mp4", "0.mp4", "1.mp4", "2.mp4", "0.mp4"]


# ------------------------------------------------------------ ffmpeg cmd ----
def test_build_ffmpeg_cmd_shape(tmp_path: Path):
    out = tmp_path / "out.mp4"
    cmd = bs.build_ffmpeg_cmd(Path("c1.mp4"), 1.2, Path("c2.mp4"), out)
    joined = " ".join(cmd)
    assert cmd[0] == "ffmpeg" and cmd[1] == "-y"
    assert "color=c=black" in joined and "d=1.2" in joined
    assert "concat=n=3:v=1:a=0" in joined
    assert "-an" in cmd and "[v]" in cmd
    assert f"scale={bs.SIZE_W}:{bs.SIZE_H}" in joined
    assert f"fps={bs.FPS}" in joined
    assert cmd[-1] == str(out)                     # output path is last


def test_find_ffmpeg_explicit_override():
    assert bs.find_ffmpeg("C:/custom/ffmpeg.exe") == "C:/custom/ffmpeg.exe"


def test_write_csv_roundtrip(tmp_path: Path):
    labels = bs.load_labels()
    rows = bs.sentence_rows(labels)
    rows[0]["video_path"] = "runs/m6_sentences/tamim_s01.mp4"
    path = tmp_path / "sentences.csv"
    bs.write_csv(rows, path)
    text = path.read_text(encoding="utf-8")
    assert text.splitlines()[0] == ("id,video_path,ref_words,"
                                    "ref_sentence_bn,signer")
    assert "runs/m6_sentences/tamim_s01.mp4" in text
    # Bangla bytes survive the utf-8 round-trip
    assert rows[0]["ref_sentence_bn"] in text
