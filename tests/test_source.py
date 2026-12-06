"""Unit tests for io/source.py (video files, mirror, bench; webcam if present)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bdsl_app.io.source import VideoFileSource, bench, mirror


@pytest.fixture()
def sample_video(tmp_path: Path) -> Path:
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "clip.avi"
    w, h, n, fps = 32, 24, 10, 25.0
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened()
    rng = np.random.default_rng(0)
    for _ in range(n):
        writer.write(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
    writer.release()
    return path


def test_video_file_source_reads_all_frames(sample_video: Path) -> None:
    with VideoFileSource(sample_video) as src:
        assert src.is_open
        assert src.n_frames == 10
        got = []
        while True:
            ok, frame, t = src.read()
            if not ok:
                break
            assert frame is not None and frame.shape == (24, 32, 3)
            got.append(t)
        assert len(got) == 10
        # deterministic timestamps: frame_idx / fps, strictly increasing
        assert got == pytest.approx([i / src.fps for i in range(10)])
        assert all(b > a for a, b in zip(got, got[1:]))


def test_video_file_source_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        VideoFileSource("Z:/does/not/exist.mp4")


def test_video_file_source_end_of_stream_is_false(sample_video: Path) -> None:
    src = VideoFileSource(sample_video)
    try:
        for _ in range(10):
            ok, _, _ = src.read()
            assert ok
        ok, frame, t = src.read()
        assert (ok, frame, t) == (False, None, 0.0)
    finally:
        src.release()


def test_mirror_flips_and_is_contiguous() -> None:
    frame = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    out = mirror(frame)
    assert np.array_equal(out, frame[:, ::-1])
    assert out.flags["C_CONTIGUOUS"]
    assert out is not frame  # display copy must not alias the capture buffer


class _FakeSource:
    def __init__(self, n: int) -> None:
        self.n = n
        self.i = 0

    def read(self):  # noqa: D102 - duck type of VideoFileSource.read
        if self.i >= self.n:
            return False, None, 0.0
        self.i += 1
        return True, np.zeros((4, 4, 3), np.uint8), self.i / 30.0


def test_bench_counts_processed_frames() -> None:
    calls: list[float] = []
    out = bench(_FakeSource(7), lambda f, t: calls.append(t), n_frames=100)
    assert out["frames"] == 7
    assert out["fps"] > 0
    assert len(calls) == 7


def test_bench_respects_frame_budget() -> None:
    out = bench(_FakeSource(100), lambda f, t: None, n_frames=5)
    assert out["frames"] == 5


def test_bench_single_frame_reports_zero() -> None:
    out = bench(_FakeSource(1), lambda f, t: None, n_frames=10)
    assert out["frames"] == 1
    assert out["fps"] == 0.0


def test_webcam_source_if_present() -> None:
    pytest.importorskip("cv2")
    from bdsl_app.io.source import WebcamSource

    try:
        cam = WebcamSource(index=0, width=64, height=48)
    except RuntimeError as exc:
        pytest.skip(f"no webcam: {exc}")
    with cam:
        ok, frame, t = cam.read()
        if not ok:
            pytest.skip("webcam opened but produced no frames")
        assert frame is not None and frame.ndim == 3
        assert t >= 0.0
        # preview is mirrored for display; the capture frame stays un-mirrored
        if cam.mirror_preview:
            assert not np.array_equal(cam.preview(frame), frame)
        else:
            assert np.array_equal(cam.preview(frame), frame)
