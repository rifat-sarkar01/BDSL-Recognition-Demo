"""Overlay preview — draw extracted landmarks on video frames (plan §M1 step 4).

Video files only: D11 forbids saving webcam frames, so this script has no
camera option at all.  Two modes:

  --video clip.mp4   run the app extractor frame by frame and draw the RAW
                     (pre-normalisation) landmarks over the frame; writes
                     runs/overlay_preview.mp4 and prints processing FPS.
  --npy stored.npy   draw the middle frame of a stored (T,144) normalised
                     array on a white canvas (autoscaled, equal aspect);
                     writes runs/overlay_npy.png.

Run:
  python scripts/overlay_preview.py --video "F:\\BDSL\\raw\\BdSLW60\\AALU\\U1W38F_trial_0_L.mp4"
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

# MediaPipe hand topology (21 nodes, 20 edges) — standard graph, not data.
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),
]
# Pose block = POSE_INDICES [11,12,13,14,15,16] -> local 0..5
# (0 L-shoulder, 1 R-shoulder, 2 L-elbow, 3 R-elbow, 4 L-wrist, 5 R-wrist).
POSE_EDGES = [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5)]

COL_LH = (0, 255, 0)      # green
COL_RH = (255, 128, 0)    # blue
COL_POSE = (0, 255, 255)  # yellow
RADIUS = 3


def _pts(raw: np.ndarray, start: int, w: int, h: int) -> list[tuple[int, int] | None]:
    """Image pixels for 21/6 triplets starting at `start`; None where NaN."""
    n = 6 if start == 126 else 21
    out: list[tuple[int, int] | None] = []
    for i in range(n):
        x, y = raw[start + i * 3], raw[start + i * 3 + 1]
        out.append(None if np.isnan(x) or np.isnan(y)
                   else (int(round(x * w)), int(round(y * h))))
    return out


def _draw_edges(cv2, img, pts, edges, color) -> None:
    for a, b in edges:
        if pts[a] is not None and pts[b] is not None:
            cv2.line(img, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for p in pts:
        if p is not None:
            cv2.circle(img, p, RADIUS, color, -1, cv2.LINE_AA)


def overlay_video(video: str, out_path: Path, max_frames: int) -> dict:
    import cv2

    from bdsl_app.landmarks.extractor import HolisticExtractor

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise SystemExit(f"cannot open writer {out_path}")

    extractor = HolisticExtractor()
    n = 0
    t0 = time.perf_counter()
    try:
        while n < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            raw, hands = extractor.detect_raw(frame, n / fps)
            _draw_edges(cv2, frame, _pts(raw, 126, w, h), POSE_EDGES, COL_POSE)
            _draw_edges(cv2, frame, _pts(raw, 0, w, h), HAND_EDGES, COL_LH)
            _draw_edges(cv2, frame, _pts(raw, 63, w, h), HAND_EDGES, COL_RH)
            cv2.putText(frame, f"n={n} hands L={int(hands[0])} R={int(hands[1])}",
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                        cv2.LINE_AA)
            writer.write(frame)
            n += 1
    finally:
        extractor.close()
        cap.release()
        writer.release()
    elapsed = time.perf_counter() - t0
    return {"frames": n, "seconds": round(elapsed, 2),
            "fps": round(n / elapsed, 2) if elapsed > 0 else 0.0,
            "out": str(out_path)}


def overlay_npy(npy_path: str, out_path: Path) -> dict:
    import cv2

    arr = np.load(npy_path).astype(np.float32)
    if arr.ndim != 2 or arr.shape[1] != 144:
        raise SystemExit(f"expected (T,144), got {arr.shape}")
    frame = arr[len(arr) // 2]
    size = 640
    canvas = np.full((size, size, 3), 255, np.uint8)

    used = frame[~np.isnan(frame)]
    if used.size:
        lo, hi = float(used.min()), float(used.max())
        span = max(hi - lo, 1e-6)
        scale = (size - 40) / span
        def to_px(i: int) -> tuple[int, int]:
            x = int(20 + (frame[i * 3] - lo) * scale)
            y = int(20 + (frame[i * 3 + 1] - lo) * scale)
            return x, y
    else:
        def to_px(i: int) -> tuple[int, int]:
            return 0, 0

    def block(start: int, n: int) -> list[tuple[int, int] | None]:
        out = []
        for i in range(n):
            x, y = frame[start + i * 3], frame[start + i * 3 + 1]
            out.append(None if np.isnan(x) or np.isnan(y) else to_px(start // 3 + i))
        return out

    _draw_edges(cv2, canvas, block(126, 6), POSE_EDGES, COL_POSE)
    _draw_edges(cv2, canvas, block(0, 21), HAND_EDGES, COL_LH)
    _draw_edges(cv2, canvas, block(63, 21), HAND_EDGES, COL_RH)
    cv2.putText(canvas, f"stored npy, middle frame {len(arr) // 2}/{len(arr)} "
                        f"(normalised, autoscaled)",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return {"frames": int(arr.shape[0]), "out": str(out_path)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", default=None, help="video file (never a webcam index)")
    ap.add_argument("--npy", default=None, help="stored (T,144) .npy for canvas mode")
    ap.add_argument("--out", default=None, help="output path (video .mp4 or image .png)")
    ap.add_argument("--max-frames", type=int, default=150)
    args = ap.parse_args()
    if args.video == args.npy:
        raise SystemExit("give exactly one of --video or --npy")

    if args.video:
        out = Path(args.out) if args.out else REPO_ROOT / "runs" / "overlay_preview.mp4"
        stats = overlay_video(args.video, out, args.max_frames)
        print(f"wrote {stats['out']} — {stats['frames']} frames in "
              f"{stats['seconds']}s = {stats['fps']} FPS (capture+landmark+draw)")
        return 0
    out = Path(args.out) if args.out else REPO_ROOT / "runs" / "overlay_npy.png"
    stats = overlay_npy(args.npy, out)
    print(f"wrote {stats['out']} ({stats['frames']} frames in array)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
