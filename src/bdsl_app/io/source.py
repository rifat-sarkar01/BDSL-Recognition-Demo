"""Video capture sources — plan §7.1 / §4.2.

D11: webcam frames are never saved; ``WebcamSource`` only yields frames to the
live pipeline and ``preview()`` returns a display-only mirrored copy —
landmarks always come from the un-mirrored frame (§4.2).

Both sources share one read contract:
    ok, frame_bgr, t = source.read()   # t = seconds since source start
``t`` is deterministic (frame_idx / fps) for files and wall-clock for the webcam.

Camera selection (DEMO-018): ``source.webcam_index`` accepts ``auto``, which
probes the backends instead of assuming index 0, and ``source.prefer`` gates
the choice on the Windows device name (e.g. the DroidCam virtual camera).
OpenCV exposes no device-name API, so names come from the Windows device
interface list and are only attached when the name->index mapping is provably
unambiguous.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config import get_cfg


def mirror(frame: np.ndarray) -> np.ndarray:
    """Horizontally flipped, contiguous copy (preview only — D11/§4.2)."""
    return np.ascontiguousarray(frame[:, ::-1])


class VideoFileSource:
    """Read a video file frame by frame with deterministic timestamps."""

    is_live = False

    def __init__(self, path: str | Path) -> None:
        import cv2

        self._cv2 = cv2
        self.path = str(path)
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            raise FileNotFoundError(self.path)
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._fps = float(fps) if fps and fps > 0 else 30.0  # same fallback as 03
        self._n = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._i = 0

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def n_frames(self) -> int:
        return self._n

    @property
    def is_open(self) -> bool:
        return self._cap.isOpened()

    def describe(self) -> str:
        """Input identity for the status bar / video panel (no status word)."""
        return f"video file | {self.path} | {self._fps:.1f} fps"

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        ok, frame = self._cap.read()
        if not ok:
            return False, None, 0.0
        t = self._i / self._fps
        self._i += 1
        return True, frame, t

    def release(self) -> None:
        self._cap.release()

    def __enter__(self) -> "VideoFileSource":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


# ------------------------------------------------------------------ camera --
# GUID_DEVINTERFACE_CAMERA: the device interface every Windows camera exposes.
# OpenCV has no device-name property (there is no CAP_PROP_DEVICE_NAME), so the
# friendly name is read from the registry instead.  OpenCV's index order is NOT
# guaranteed to match the device-interface order, therefore a name is attached
# to an index only when exactly one index opens and the name mapping is unique.
_CAMERA_INTERFACE_GUID = "{E5323777-F976-4f5b-9B55-B94699C46E44}"


@dataclass(frozen=True)
class ResolvedCamera:
    """The index chosen for a run plus the device name, when provable."""

    index: int
    name: str | None


def _registry_device_name(instance: str) -> str | None:
    """Friendly name of one PnP instance id, e.g. ``ROOT\\MEDIA\\0000``."""
    import winreg

    key = "SYSTEM\\CurrentControlSet\\Enum\\" + instance
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
            for value in ("FriendlyName", "DeviceDesc"):
                try:
                    raw, _kind = winreg.QueryValueEx(handle, value)
                except OSError:
                    continue
                text = str(raw).strip()
                if not text:
                    continue
                # INF decoration: "@oem60.inf,%token%;Human readable name"
                if ";" in text:
                    text = text.rsplit(";", 1)[-1].strip()
                if text.startswith("@"):        # undecorated INF reference
                    continue
                return text or None
    except OSError:
        return None
    return None


def _windows_camera_names() -> list[str]:
    """Camera device-interface list -> registry friendly names (deduped)."""
    import ctypes
    import uuid

    class GUID(ctypes.Structure):
        _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16),
                    ("Data3", ctypes.c_uint16), ("Data4", ctypes.c_ubyte * 8)]

    u = uuid.UUID(_CAMERA_INTERFACE_GUID)
    guid = GUID()
    guid.Data1, guid.Data2, guid.Data3 = u.time_low, u.time_mid, u.time_hi_version
    for i, byte in enumerate(u.bytes[8:]):
        guid.Data4[i] = byte

    cfg = ctypes.WinDLL("cfgmgr32", use_last_error=True)
    cfg.CM_Get_Device_Interface_List_SizeW.argtypes = [
        ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(GUID),
        ctypes.c_wchar_p, ctypes.c_ulong]
    cfg.CM_Get_Device_Interface_List_SizeW.restype = ctypes.c_ulong
    cfg.CM_Get_Device_Interface_ListW.argtypes = [
        ctypes.POINTER(GUID), ctypes.c_wchar_p, ctypes.c_wchar_p,
        ctypes.c_ulong, ctypes.c_ulong]
    cfg.CM_Get_Device_Interface_ListW.restype = ctypes.c_ulong

    size = ctypes.c_uint(0)
    if cfg.CM_Get_Device_Interface_List_SizeW(
            ctypes.byref(size), ctypes.byref(guid), None, 0) != 0:
        return []
    if not size.value:
        return []
    buffer = ctypes.create_unicode_buffer(size.value)
    if cfg.CM_Get_Device_Interface_ListW(
            ctypes.byref(guid), None, buffer, size.value, 0) != 0:
        return []
    raw = ctypes.string_at(ctypes.addressof(buffer), size.value * 2)
    interfaces = [s for s in raw.decode("utf-16-le").split("\0") if s]

    names: list[str] = []
    for iface in interfaces:
        instance = iface[4:] if iface.startswith("\\\\?\\") else iface
        instance = instance.split("#{")[0].replace("#", "\\")
        if instance.upper().endswith("\\GLOBAL"):
            instance = instance[:-len("\\GLOBAL")]
        name = _registry_device_name(instance)
        if name and name not in names:
            names.append(name)
    return names


def list_device_names() -> list[str]:
    """Friendly names of the cameras Windows exposes (best effort, may be []).

    Never raises: on a non-Windows host, or when the configuration manager is
    unavailable, the app simply reports no names and selection falls back to
    probing indices.
    """
    if os.name != "nt":
        return []
    try:
        return _windows_camera_names()
    except Exception:                     # pragma: no cover - defensive
        return []


def _backend_order(backend: Any) -> tuple[str, ...]:
    """Config value -> ordered backend names to try, or RuntimeError."""
    key = str(backend or "auto").strip().lower()
    if key == "auto":
        # MSMF first: OpenCV's DirectShow (videoInput) cannot open the DroidCam
        # KS proxy filter in any version measured (see docs/DECISIONS.md).
        return ("msmf", "dshow") if os.name == "nt" else ("any",)
    known = ("msmf", "dshow", "v4l2", "avfoundation", "any")
    if key not in known:
        raise RuntimeError(
            f"unknown camera backend {backend!r}; use one of: auto, "
            + ", ".join(known))
    return (key,)


def _backend_api(cv2: Any, name: str) -> int:
    attr = {"any": "CAP_ANY", "msmf": "CAP_MSMF", "dshow": "CAP_DSHOW",
            "v4l2": "CAP_V4L2", "avfoundation": "CAP_AVFOUNDATION"}[name]
    api = getattr(cv2, attr, None)
    if api is None:                       # pragma: no cover - build dependent
        raise RuntimeError(f"this OpenCV build has no {attr} backend")
    return int(api)


def _opencv_reason(text: str) -> str:
    """Strip the OpenCV location prefix off an error string."""
    line = text.strip().splitlines()[0] if text.strip() else "open failed"
    start = line.find("error: (")
    if start >= 0:
        close = line.find(")", start)
        if close >= 0:
            line = line[close + 1:].strip()
    if " in function " in line:
        line = line.split(" in function ")[0].strip()
    return line.strip(" :-") or "open failed"


def _build_hint(cv2: Any, tried: tuple[str, ...]) -> str:
    """Explain the 5.0.0.93 failure mode when MSMF is missing from the build."""
    if "msmf" not in tried:
        return ""
    try:
        info = cv2.getBuildInformation()
    except Exception:                     # pragma: no cover - defensive
        return ""
    if "Media Foundation" in info:
        return ""
    return (" — this OpenCV build has no Media Foundation backend, which "
            "DroidCam requires (docs/DECISIONS.md)")


def _open_capture(cv2: Any, index: int, backend: Any) -> tuple[Any, str]:
    """Open one index with the first backend that works.

    Returns ``(capture, backend_name)``.  Raises ``RuntimeError`` listing the
    per-backend reason when none of them opens the index.  Exception mode is
    enabled only for the open so a mid-run disconnect still returns ``ok=False``
    from ``read()`` instead of raising (plan §4.2).
    """
    tried = _backend_order(backend)
    failures: list[str] = []
    for name in tried:
        try:
            api = _backend_api(cv2, name)
        except RuntimeError as exc:
            failures.append(str(exc))
            continue
        cap = cv2.VideoCapture()
        cap.setExceptionMode(True)
        try:
            cap.open(index, api)
        except cv2.error as exc:
            failures.append(f"{name}: {_opencv_reason(str(exc))}")
            cap.release()
            continue
        except Exception as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
            cap.release()
            continue
        if not cap.isOpened():
            failures.append(f"{name}: did not open")
            cap.release()
            continue
        cap.setExceptionMode(False)
        return cap, name
    raise RuntimeError(
        f"index {index}: " + ("; ".join(failures) or "no backend available")
        + _build_hint(cv2, tried))


def _probe_first(cv2: Any, backend: Any,
                 max_index: int) -> tuple[int | None, dict[int, str]]:
    """Probe indices in order and stop at the first one that opens.

    Stopping early keeps the happy path silent (OpenCV logs a warning per
    failed backend/index pair) and costs one open instead of ``max_index``.
    Returns ``(index, reasons)`` with ``index=None`` when nothing opened.
    """
    reasons: dict[int, str] = {}
    for index in range(max(max_index, 1)):
        try:
            cap, _used = _open_capture(cv2, index, backend)
        except RuntimeError as exc:
            reasons[index] = str(exc)
            continue
        cap.release()
        return index, reasons
    return None, reasons


def resolve_camera(index: Any = 0, backend: str = "auto", prefer: str = "",
                   max_index: int = 8) -> ResolvedCamera:
    """Choose the camera index from config — never assumes 0 for ``auto``.

    A concrete index is used verbatim (no probing, no name gate), which is the
    manual-override path and the way to select any camera when several exist.
    ``auto`` probes ``0..max_index-1`` in order and stops at the first index
    that opens:

    * ``prefer`` set and Windows does not report that name -> RuntimeError;
    * ``prefer`` set and Windows reports several cameras   -> RuntimeError
      asking for an explicit ``source.webcam_index``, because OpenCV exposes
      no device name and index -> name cannot be mapped;
    * nothing opens -> RuntimeError listing what Windows does report;
    * otherwise the first working index, labelled with the device name when
      Windows reports exactly one camera (the mapping is then unique by
      elimination).
    """
    import cv2

    if index is not None and str(index).strip().lower() == "auto":
        names = list_device_names()
        want = str(prefer or "").strip()
        if want and names:
            hits = [n for n in names if want.lower() in n.lower()]
            if not hits:
                raise RuntimeError(
                    f"preferred camera {want!r} not detected; Windows reports: "
                    + ", ".join(names))
            if len(names) > 1:
                raise RuntimeError(
                    f"cannot map camera {want!r} to one index: Windows reports "
                    f"{len(names)} cameras ({', '.join(names)}) and OpenCV "
                    "exposes no device name. Set source.webcam_index "
                    "explicitly in configs/app.yaml.")
        chosen, reasons = _probe_first(cv2, backend, max_index)
        if chosen is None:
            detail = (f"Windows reports: {', '.join(names)}" if names
                      else "Windows reports no camera devices")
            first = reasons.get(0, "")
            raise RuntimeError(
                f"no camera could be opened (indices 0..{max_index - 1}, "
                f"backend={backend}); {detail}"
                + (f"; index 0: {first}" if first else "")
                + _build_hint(cv2, _backend_order(backend)))
        return ResolvedCamera(index=chosen,
                              name=names[0] if len(names) == 1 else None)
    try:
        return ResolvedCamera(index=int(index), name=None)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"source.webcam_index must be 'auto' or an integer, got {index!r}"
        ) from exc


class WebcamSource:
    """Live capture at the configured resolution with wall-clock timestamps."""

    is_live = True                      # distinguishes a camera from a file

    def __init__(self, index: int | str = 0, width: int = 640, height: int = 480,
                 mirror_preview: bool = True, backend: str = "auto",
                 prefer: str = "", max_index: int = 8) -> None:
        import cv2

        self._cv2 = cv2
        self.mirror_preview = mirror_preview
        chosen = resolve_camera(index, backend, prefer, max_index)
        self.index = chosen.index
        self.name = chosen.name
        try:
            self._cap, self.backend = _open_capture(cv2, self.index, backend)
        except RuntimeError as exc:
            names = list_device_names()
            raise RuntimeError(
                f"camera {self.index} is not available: {exc}"
                + (f" (Windows reports: {', '.join(names)})" if names else "")
            ) from None
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or width)
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or height)
        self._t0 = time.monotonic()

    def describe(self) -> str:
        """Camera identity for the status bar / video panel (no status word)."""
        label = self.name or f"camera {self.index}"
        w, h = self.size
        return (f"{label} | {self.backend} | idx {self.index} | "
                f"{w}x{h} @ {self.fps:.1f} fps")

    @property
    def fps(self) -> float:
        fps = self._cap.get(self._cv2.CAP_PROP_FPS)
        return float(fps) if fps and fps > 0 else 30.0

    @property
    def size(self) -> tuple[int, int]:
        return self._width, self._height

    @property
    def is_open(self) -> bool:
        return self._cap.isOpened()

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        """Un-mirrored frame + seconds since open (landmarks use this — §4.2)."""
        ok, frame = self._cap.read()
        if not ok:
            return False, None, 0.0
        return True, frame, time.monotonic() - self._t0

    def preview(self, frame: np.ndarray) -> np.ndarray:
        """Display-only mirrored copy when mirror_preview is on (D11/§4.2)."""
        return mirror(frame) if self.mirror_preview else frame

    def release(self) -> None:
        self._cap.release()

    def __enter__(self) -> "WebcamSource":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


def open_source(cfg: dict[str, Any], kind: str, video_path: str | Path | None = None):
    """Build a source from configs/app.yaml (plan §6 ``source:`` block)."""
    if kind == "webcam":
        return WebcamSource(
            index=get_cfg(cfg, "source.webcam_index", "auto"),
            width=int(get_cfg(cfg, "source.width", 640)),
            height=int(get_cfg(cfg, "source.height", 480)),
            mirror_preview=bool(get_cfg(cfg, "source.mirror_preview", True)),
            backend=str(get_cfg(cfg, "source.backend", "auto") or "auto"),
            prefer=str(get_cfg(cfg, "source.prefer", "") or ""),
        )
    if kind == "video":
        if video_path is None:
            raise ValueError("kind='video' needs a video_path")
        return VideoFileSource(video_path)
    raise ValueError(f"unknown source kind: {kind!r}")


def bench(source: Any, process_fn: Callable[[np.ndarray, float], Any],
          n_frames: int) -> dict[str, Any]:
    """Measure read+process throughput (the M1 FPS gate).

    ``process_fn(frame, t)`` is usually ``extractor.process``.  Stops at the
    end of the stream.  Returns frames processed, elapsed seconds and FPS.
    """
    t0 = time.perf_counter()
    n = 0
    first = t0
    while n < n_frames:
        ok, frame, t = source.read()
        if not ok:
            break
        process_fn(frame, t)
        n += 1
        if n == 1:
            first = time.perf_counter()  # exclude source warm-up (first decode)
    elapsed = time.perf_counter() - first
    if n <= 1:
        return {"frames": n, "seconds": 0.0, "fps": 0.0}
    return {"frames": n, "seconds": round(elapsed, 3),
            "fps": round((n - 1) / elapsed, 2)}
