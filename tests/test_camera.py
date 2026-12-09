"""Live-camera integration tests — phone camera over DroidCam USB (DEMO-018).

Implements the seven checks required by the DroidCam integration:

  (1) Windows enumerates the DroidCam virtual camera,
  (2) OpenCV opens it and captures frames,
  (3) frame dimensions / fps / BGR layout,
  (4) MediaPipe landmarks extract from those frames,
  (5) the recognition pipeline accepts those landmarks,
  (6) disconnect then reconnect,
  (7) an original (non-DroidCam) webcam still works when selected.

Everything runs against the real device.  No frame is ever written to disk
(D11) and nothing touches the network.  Checks that need a signer in front of
the camera (4, 5) or a second physical camera (7) skip with the measured
reason rather than fail, so the suite stays green on a machine that cannot
satisfy them.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

from bdsl_app.config import load_config
from bdsl_app.io.source import (WebcamSource, list_device_names,
                                open_source, resolve_camera)

#: Probe ceiling for ``webcam_index: auto`` (configs/app.yaml source block).
MAX_INDEX = 8
#: Seconds spent waiting for a signer before a pose-dependent test skips.
POSE_BUDGET_S = 10.0
#: Minimum live frames that must carry a usable pose for checks (4) and (5).
MIN_POSE_FRAMES = 4


# ------------------------------------------------------------------ helpers --
def _open(**kwargs) -> WebcamSource:
    """Open the configured camera, or skip when no camera is available."""
    pytest.importorskip("cv2")
    kwargs.setdefault("index", "auto")
    kwargs.setdefault("prefer", "DroidCam")
    try:
        return WebcamSource(**kwargs)
    except RuntimeError as exc:
        pytest.skip(f"no camera: {exc}")


def _droidcam_driver_installed() -> bool:
    """True when the DroidCam video driver is present in ROOT\\MEDIA."""
    if os.name != "nt":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            "SYSTEM\\CurrentControlSet\\Enum\\ROOT\\MEDIA") as root:
            i = 0
            while True:
                try:
                    instance = winreg.EnumKey(root, i)
                except OSError:
                    return False
                i += 1
                try:
                    with winreg.OpenKey(root, instance) as sub:
                        service, _kind = winreg.QueryValueEx(sub, "Service")
                except OSError:
                    continue
                # the driver registers as "droidvcam0_vid0" (DEV47APPS)
                if "droid" in str(service).lower():
                    return True
    except OSError:
        return False
    return False


def _collect_live(n_frames: int) -> tuple[list, WebcamSource]:
    """Grab ``n_frames`` real frames + their landmarks from the phone camera."""
    from bdsl_app.landmarks.extractor import HolisticExtractor

    frames = []
    cam = _open(width=640, height=480)
    try:
        with HolisticExtractor() as extractor:
            for _ in range(n_frames):
                ok, frame, t = cam.read()
                assert ok, "camera opened but stopped delivering frames"
                frames.append(extractor.process(frame, t))
    except Exception:
        cam.release()
        raise
    return frames, cam


def _usable(frame) -> bool:
    """True when the frame carries non-degenerate landmarks.

    ``FrameLM.vec`` is ``None`` when MediaPipe reports no pose, and can be an
    all-zero vector when the normalisation degenerates (zero shoulder width) —
    neither is a usable landmark row for the recognition path.
    """
    return frame.vec is not None and bool(np.any(frame.vec))


def _collect_until(budget_s: float, predicate) -> tuple[list, WebcamSource]:
    """Collect frames until ``predicate(frames)`` holds, or the budget lapses."""
    from bdsl_app.landmarks.extractor import HolisticExtractor

    frames = []
    cam = _open(width=640, height=480)
    deadline = time.monotonic() + budget_s
    try:
        with HolisticExtractor() as extractor:
            while time.monotonic() < deadline:
                ok, frame, t = cam.read()
                assert ok, "camera opened but stopped delivering frames"
                frames.append(extractor.process(frame, t))
                if predicate(frames):
                    break
    except Exception:
        cam.release()
        raise
    return frames, cam


def _wait_for_pose(budget_s: float) -> tuple[list, WebcamSource]:
    """Collect frames until ``MIN_POSE_FRAMES`` carry a usable pose."""
    return _collect_until(
        budget_s,
        lambda fs: sum(1 for f in fs if _usable(f)) >= MIN_POSE_FRAMES)


def _wait_for_hand(budget_s: float) -> tuple[list, WebcamSource]:
    """Collect frames until at least one hand landmark is seen, or time out."""
    return _collect_until(budget_s, lambda fs: any(any(f.hands) for f in fs))


# (1) Windows device enumeration ---------------------------------------------
@pytest.mark.skipif(os.name != "nt", reason="Windows device enumeration only")
def test_windows_enumerates_the_droidcam_virtual_camera() -> None:
    if not _droidcam_driver_installed():
        pytest.skip("DroidCam video driver not installed on this machine")
    names = list_device_names()
    assert names, "driver installed but Windows reported no camera device"
    assert any("droidcam" in n.lower() for n in names), (
        f"DroidCam driver present but not enumerated; Windows reports: {names}")


@pytest.mark.skipif(os.name != "nt", reason="Windows device enumeration only")
def test_auto_selection_resolves_the_droidcam_name() -> None:
    resolved = resolve_camera("auto", "auto", "DroidCam", MAX_INDEX)
    assert 0 <= resolved.index < MAX_INDEX
    if len(list_device_names()) == 1:
        # unique mapping by elimination: one camera reported, one index chosen
        assert resolved.name is not None
        assert "droidcam" in resolved.name.lower()


# (2) OpenCV capture ----------------------------------------------------------
def test_opencv_opens_the_selected_camera_and_reads_frames() -> None:
    with _open() as cam:
        assert cam.is_open
        assert cam.is_live
        for _ in range(3):
            ok, frame, t = cam.read()
            assert ok, "camera opened but produced no frames"
            assert frame is not None and frame.ndim == 3
            assert t >= 0.0


def test_open_source_reads_the_camera_config_block() -> None:
    cfg = load_config()
    source_cfg = cfg["source"]
    assert source_cfg["webcam_index"] == "auto", "must not assume index 0"
    src = open_source(cfg, "webcam")
    try:
        assert isinstance(src, WebcamSource)
        assert src.index >= 0
        ok, _frame, _t = src.read()
        assert ok
    finally:
        src.release()


# (3) Frame geometry, fps, BGR -----------------------------------------------
def test_frame_size_fps_and_uint8_layout() -> None:
    with _open(width=640, height=480) as cam:
        width, height = cam.size
        assert width > 0 and height > 0
        assert cam.fps > 0, "camera reported no frame rate"
        ok, frame, t = cam.read()
        assert ok
        assert frame.dtype == np.uint8
        assert frame.shape == (height, width, 3)
        assert t >= 0.0
        assert cam.describe().startswith(cam.name or "camera")


def test_preview_consumes_the_frame_as_bgr() -> None:
    """The UI reads the camera bytes as B, G, R (QImage.Format_BGR888)."""
    pytest.importorskip("PySide6")
    from PySide6.QtGui import QImage

    with _open(width=640, height=480) as cam:
        ok, frame, _t = cam.read()
        assert ok
        height, width = frame.shape[:2]
        img = QImage(frame.data, width, height, frame.strides[0],
                     QImage.Format.Format_BGR888).copy()
        for y, x in ((height // 4, width // 4),
                     (height // 2, width // 2),
                     (3 * height // 4, 3 * width // 4)):
            colour = img.pixelColor(x, y)
            blue, green, red = (int(v) for v in frame[y, x])
            assert (colour.red(), colour.green(), colour.blue()) == (
                red, green, blue), "frame is not being consumed as BGR"


# (4) MediaPipe ---------------------------------------------------------------
def test_mediapipe_extracts_landmarks_from_live_frames() -> None:
    pytest.importorskip("mediapipe")
    from bdsl_app.landmarks.extractor import DEFAULT_MODEL_PATH

    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip(f"landmarker model missing: {DEFAULT_MODEL_PATH}")

    frames, cam = _collect_live(10)
    try:
        assert frames, "no frames captured"
        assert all(f.t >= 0.0 for f in frames)
        assert all(b.t > a.t for a, b in zip(frames, frames[1:])), (
            "webcam timestamps must be strictly increasing")
        for f in frames:
            if f.vec is not None:
                assert f.vec.shape == (144,)
                assert f.vec.dtype == np.float32
                assert np.isfinite(f.vec).all()
        posed = [f for f in frames if _usable(f)]
    finally:
        cam.release()

    if not posed:
        # the feed is alive but sees no signer - look a bit longer
        more, cam2 = _wait_for_pose(POSE_BUDGET_S)
        try:
            posed = [f for f in more if _usable(f)]
        finally:
            cam2.release()
    if not posed:
        pytest.skip(
            "camera delivered frames but MediaPipe found no usable pose "
            "(no signer in view) - landmark extraction not exercised")

    assert posed[0].vec is not None and posed[0].vec.shape == (144,)
    assert np.isfinite(posed[0].vec).all()
    assert np.any(posed[0].vec), "pose vector is degenerate (all zero)"


def test_mediapipe_detects_hand_landmarks_from_live_frames() -> None:
    """Hand landmarks need a signer whose hands are in view; else skip."""
    pytest.importorskip("mediapipe")
    from bdsl_app.landmarks.extractor import DEFAULT_MODEL_PATH

    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip(f"landmarker model missing: {DEFAULT_MODEL_PATH}")

    frames, cam = _wait_for_hand(POSE_BUDGET_S)
    try:
        seen = [f for f in frames if any(f.hands)]
    finally:
        cam.release()
    if not seen:
        pytest.skip(
            "pose landmarks extract, but no hand was visible in the camera "
            "view - hand-landmark claim UNVERIFIED")
    assert seen[0].hands in ((True, False), (False, True), (True, True))


# (5) Recognition pipeline ----------------------------------------------------
def test_recognition_pipeline_accepts_live_landmarks() -> None:
    pytest.importorskip("mediapipe")
    from bdsl_app.landmarks.extractor import DEFAULT_MODEL_PATH
    from bdsl_app.models.ensemble import build_recognizer
    from bdsl_app.segment.tensorize import DEFAULT_LENGTH, tensorize_frames
    from bdsl_app.types import Segment

    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip(f"landmarker model missing: {DEFAULT_MODEL_PATH}")

    frames, cam = _wait_for_pose(POSE_BUDGET_S)
    try:
        posed = [f for f in frames if _usable(f)]
        if len(posed) < MIN_POSE_FRAMES:
            pytest.skip(
                f"only {len(posed)}/{MIN_POSE_FRAMES} live frames carried a "
                "usable pose (no signer in view) - recognition not exercised")
        # exactly what SlidingSegmenter._emit does with a window of frames
        x, n_valid, fps = tensorize_frames(
            frames, DEFAULT_LENGTH, resample_to_fps=30.0)
        segment = Segment(t_start=frames[0].t, t_end=frames[-1].t,
                          x=x, n_valid=n_valid)
    finally:
        cam.release()

    assert x.shape == (DEFAULT_LENGTH, 144)
    assert x.dtype == np.float32
    assert np.isfinite(x).all()
    assert n_valid > 0
    assert np.abs(x).sum() > 0, "segment holds only zero-filled rows"

    recognizer = build_recognizer(load_config())
    a, b, ens = recognizer.predict(segment)
    for out in (a, b, ens):
        assert out.probs.shape[0] > 0
        assert np.isfinite(out.probs).all()
        assert abs(float(out.probs.sum()) - 1.0) < 1e-3
        assert out.topk and len(out.topk) <= 5
        for idx, prob in out.topk:
            assert 0 <= int(idx) < out.probs.shape[0]
            assert 0.0 <= float(prob) <= 1.0
        assert out.ms > 0.0


# (6) Disconnect / reconnect --------------------------------------------------
def test_disconnect_then_reconnect() -> None:
    cam = _open()
    ok, _frame, _t = cam.read()
    assert ok
    cam.release()

    # a released capture reports the loss instead of raising (plan §4.2)
    ok, frame, t = cam.read()
    assert (ok, frame, t) == (False, None, 0.0)

    # reconnect: a fresh source opens the same device again
    again = _open()
    try:
        ok2, frame2, _t2 = again.read()
        assert ok2 and frame2 is not None, "camera did not reconnect"
        assert frame2.shape[2] == 3
    finally:
        again.release()


# (7) Original webcam ---------------------------------------------------------
def test_manual_index_selection_bypasses_the_droidcam_preference() -> None:
    """A concrete webcam_index is used verbatim (the original-webcam path)."""
    resolved = resolve_camera(0, "auto", "DefinitelyNotACamera", MAX_INDEX)
    assert resolved.index == 0
    with WebcamSource(index=0, prefer="DefinitelyNotACamera") as cam:
        assert cam.index == 0
        ok, frame, _t = cam.read()
        assert ok and frame is not None


def test_original_webcam_still_works_when_selected() -> None:
    names = list_device_names()
    others = [n for n in names if "droidcam" not in n.lower()]
    if not others:
        pytest.skip(
            "no non-DroidCam camera on this machine (Windows reports: "
            f"{names or 'none'}) - check (7) UNVERIFIED here")
    # A second camera exists but OpenCV exposes no device name, so the index
    # has to be forced by hand - exactly what source.webcam_index is for.
    found = None
    for index in range(MAX_INDEX):
        try:
            cam = WebcamSource(index=index, prefer="")
        except RuntimeError:
            continue
        ok, frame, _t = cam.read()
        cam.release()
        if ok and frame is not None:
            found = index
            break
    assert found is not None, f"no index opened; Windows reports: {names}"
