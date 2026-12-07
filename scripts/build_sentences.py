"""Build the M6 proxy sentence set (plan §M6 step 1, decision DEMO-016).

Ten two-word sentences × two signers (Signer-Tamim, Signer-Rifat — the only
two signers in BDSLVW16), built from isolated-gloss corpus clips:

* each sentence = two gloss clips concatenated by ffmpeg with a **~1.2 s
  black pause** between them — just over ``segmenter.off_hold_s: 1.00`` so
  the gated segmenter closes each gloss as its own segment, and under
  ``words.commit_idle_s: 2.0`` so the §7.4 idle-commit fires once per
  sentence at end of stream;
* all output is resampled to a uniform 1280×720 @ 30 fps (mixed corpus
  sizes/fps: 1280×720/1920×1080, 28–51 fps — DEMO-015's frame-size lock
  covers the rest);
* words are the 13 eligible glosses (ensemble per-class test recall ≥ 0.85
  or demo38 — measured in DEMO-016); Bangla references come from
  ``assets/labels.json`` ``bangla`` fields, never hand-translated.

Outputs: ``runs/m6_sentences/proxy/<signer>_<id>.mp4`` (git-ignored; the
``proxy`` path component is the explicit row marker) and
``data/sentences.csv`` (schema ``id,video_path,ref_words,ref_sentence_bn,signer``;
rows are the owner-approved **[proxy]** set — real recordings can replace
``video_path`` later without a schema change).

Usage (from the demo root)::

    python scripts/build_sentences.py [--corpus ROOT] [--out DIR] [--csv PATH]
                                      [--pause-s 1.2] [--ffmpeg PATH]
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = Path(r"F:\BDSL\raw\BDSLVW16")
DEFAULT_OUT = REPO_ROOT / "runs" / "m6_sentences" / "proxy"
DEFAULT_CSV = REPO_ROOT / "data" / "sentences.csv"
LABELS_PATH = REPO_ROOT / "assets" / "labels.json"

SIGNERS = ("Tamim", "Rifat")
SIZE_W, SIZE_H = 1280, 720
FPS = 30
PAUSE_S = 1.2
WINGET_FFMPEG = Path(
    r"C:\Users\rifat\AppData\Local\Microsoft\WinGet\Links\ffmpeg.exe")

# The 13 eligible glosses (DEMO-016: ensemble per-class test recall ≥ 0.85
# or in demo38) paired into 10 two-word sentences; each gloss appears in
# 1–2 sentences, covering each of the 13 eligible glosses at least once.
SENTENCES: tuple[tuple[str, str], ...] = (
    ("asa", "bosa"),
    ("darano", "jana"),
    ("jawa", "kaj"),
    ("kata", "khawa"),
    ("lekha", "pora"),
    ("takano", "utha"),
    ("vanga", "asa"),
    ("bosa", "darano"),
    ("jana", "jawa"),
    ("kaj", "kata"),
)
ELIGIBLE = frozenset(w for pair in SENTENCES for w in pair)


def load_labels(path: Path | str = LABELS_PATH) -> dict[str, dict[str, Any]]:
    """romanised -> {idx, bangla} for every class (assets/labels.json)."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    out: dict[str, dict[str, Any]] = {}
    for e in data["labels"]:
        out[str(e["romanised"])] = {"idx": int(e["idx"]),
                                    "bangla": str(e["bangla"])}
    return out


def sentence_rows(labels: dict[str, dict[str, Any]],
                  sentences: Sequence[tuple[str, str]] = SENTENCES,
                  signers: Sequence[str] = SIGNERS) -> list[dict[str, str]]:
    """CSV rows (id, ref_words, ref_sentence_bn, signer) — no paths yet."""
    rows: list[dict[str, str]] = []
    for i, pair in enumerate(sentences, start=1):
        for word in pair:
            if word not in labels:
                raise KeyError(f"labels.json has no gloss {word!r}")
        ref_words = " ".join(pair)
        ref_bn = " ".join(labels[w]["bangla"] for w in pair)
        for signer in signers:
            rows.append({"id": f"s{i:02d}", "video_path": "",
                         "ref_words": ref_words, "ref_sentence_bn": ref_bn,
                         "signer": signer})
    return rows


def gloss_clips(corpus: Path, signer: str, gloss: str) -> list[Path]:
    """Sorted clip files of one gloss folder (``Signer-<s>/<Gloss>/``)."""
    folder = corpus / f"Signer-{signer}" / gloss.capitalize()
    if not folder.is_dir():
        raise FileNotFoundError(f"missing gloss folder: {folder}")
    clips = sorted(p for p in folder.iterdir()
                   if p.is_file() and p.suffix.lower() in {".mp4", ".mov"})
    if not clips:
        raise FileNotFoundError(f"no clips in {folder}")
    return clips


def pick_clip(clips: Sequence[Path], cursor: int) -> Path:
    """Deterministic cycle: cursor 0,1,2... walks the sorted clip list."""
    return clips[cursor % len(clips)]


def build_ffmpeg_cmd(clip1: Path, pause_s: float, clip2: Path,
                     out: Path, ffmpeg: str = "ffmpeg") -> list[str]:
    """One ffmpeg command: clip + black pause + clip -> uniform MP4."""
    scale = (f"scale={SIZE_W}:{SIZE_H}:force_original_aspect_ratio=decrease,"
             f"pad={SIZE_W}:{SIZE_H}:(ow-iw)/2:(oh-ih)/2,"
             f"fps={FPS},setsar=1")
    black = (f"color=c=black:s={SIZE_W}x{SIZE_H}:r={FPS}:d={pause_s}")
    fc = (f"[0:v]{scale}[a];"
          f"[1:v]setsar=1[b];"
          f"[2:v]{scale}[c];"
          f"[a][b][c]concat=n=3:v=1:a=0[v]")
    return [ffmpeg, "-y", "-v", "error",
            "-i", str(clip1),
            "-f", "lavfi", "-i", black,
            "-i", str(clip2),
            "-filter_complex", fc,
            "-map", "[v]", "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", str(out)]


def find_ffmpeg(explicit: str | None = None) -> str:
    """CLI override -> PATH -> the measured WinGet install (DEMO-015)."""
    if explicit:
        return explicit
    found = shutil.which("ffmpeg")
    if found:
        return found
    if WINGET_FFMPEG.exists():
        return str(WINGET_FFMPEG)
    raise FileNotFoundError("ffmpeg not found on PATH; pass --ffmpeg")


def build_all(rows: list[dict[str, str]], corpus: Path, out_dir: Path,
              pause_s: float, ffmpeg: str) -> None:
    """Render one MP4 per row and fill ``video_path`` (repo-relative)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cursors: dict[tuple[str, str], int] = {}
    for row in rows:
        gloss1, gloss2 = row["ref_words"].split()
        c1 = pick_clip(gloss_clips(corpus, row["signer"], gloss1),
                       cursors.setdefault((row["signer"], gloss1), 0))
        cursors[(row["signer"], gloss1)] += 1
        c2 = pick_clip(gloss_clips(corpus, row["signer"], gloss2),
                       cursors.setdefault((row["signer"], gloss2), 0))
        cursors[(row["signer"], gloss2)] += 1
        out = out_dir / f"{row['signer'].lower()}_{row['id']}.mp4"
        cmd = build_ffmpeg_cmd(c1, pause_s, c2, out, ffmpeg=ffmpeg)
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0 or not out.exists():
            err = proc.stderr.decode("utf-8", "replace")[-800:]
            raise RuntimeError(f"ffmpeg failed for {out.name}:\n{err}")
        try:
            row["video_path"] = out.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:                 # custom --out may be outside the repo
            row["video_path"] = str(out.resolve())


def write_csv(rows: Sequence[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "video_path", "ref_words",
                                           "ref_sentence_bn", "signer"])
        w.writeheader()
        for row in rows:
            w.writerow(row)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="build the M6 proxy sentence set")
    p.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--csv", default=str(DEFAULT_CSV))
    p.add_argument("--pause-s", type=float, default=PAUSE_S)
    p.add_argument("--ffmpeg", default=None)
    args = p.parse_args(argv)

    labels = load_labels()
    rows = sentence_rows(labels)
    ffmpeg = find_ffmpeg(args.ffmpeg)
    build_all(rows, Path(args.corpus), Path(args.out), args.pause_s, ffmpeg)
    write_csv(rows, Path(args.csv))
    n = len(rows)
    print(f"wrote {n} videos to {args.out} + {args.csv}")
    for row in rows[:3]:
        print(f"  {row['id']} {row['signer']}: {row['ref_words']} -> "
              f"{ascii(row['ref_sentence_bn'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
