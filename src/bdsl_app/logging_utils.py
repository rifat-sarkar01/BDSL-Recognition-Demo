"""Plan §7.8 run logging: ``runs/<timestamp>/events.jsonl`` + snapshots.

Every event is one JSON line with a **monotonic** timestamp (``t_mono``) plus
a wall-clock time, written through a lock so worker threads can log
concurrently.  ``close()`` writes ``config_snapshot.yaml`` (the exact config
in force) and ``env.txt`` (``pip freeze``, OS, CPU) — all report tables are
generated from these files, never typed by hand (§7.8).
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .config import REPO_ROOT

DEFAULT_RUNS_DIR = REPO_ROOT / "runs"


class EventLog:
    """Append-only JSONL event log for one run (plan §7.8)."""

    def __init__(self, runs_dir: Path | str | None = None, tag: str = "run",
                 cfg: dict[str, Any] | None = None) -> None:
        base = Path(runs_dir) if runs_dir is not None else DEFAULT_RUNS_DIR
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.dir = base / f"{stamp}_{tag}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "events.jsonl"
        self._fh = open(self.path, "a", encoding="utf-8")
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self.n_events = 0
        self._cfg = cfg
        self._closed = False

    def event(self, kind: str, **fields: Any) -> None:
        """Append one event (thread-safe, non-blocking on failure).

        ``kind`` is the event name (``run_start``, ``segment``, ...); do not
        pass a *field* of the same name (it would collide with the argument).
        """
        rec = {"t_mono": round(time.monotonic() - self._t0, 6),
               "t_wall": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "kind": kind}
        rec.update(fields)
        try:
            with self._lock:
                if self._closed:
                    return
                self._fh.write(json.dumps(rec, ensure_ascii=False,
                                          default=str) + "\n")
                self._fh.flush()
                self.n_events += 1
        except (OSError, ValueError):
            pass                                  # logging must never crash the app

    def close(self) -> None:
        """Write ``config_snapshot.yaml`` + ``env.txt`` and close the stream."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._fh.close()
            except OSError:
                pass
        try:
            self._write_snapshots()
        except Exception:
            pass

    def _write_snapshots(self) -> None:
        if self._cfg is not None:
            import yaml
            (self.dir / "config_snapshot.yaml").write_text(
                yaml.safe_dump(self._cfg, sort_keys=False, allow_unicode=True),
                encoding="utf-8")
        lines = [f"python: {sys.version.split()[0]}",
                 f"platform: {platform.platform()}",
                 f"processor: {platform.processor() or '(unknown)'}",
                 f"cpu_count: {os.cpu_count()}",
                 # full CLI invocation — the report's config provenance (§7.8)
                 f"argv: {subprocess.list2cmdline(sys.argv)}",
                 "", "pip freeze:"]
        try:
            out = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                                 capture_output=True, text=True, timeout=60)
            lines.append((out.stdout or "").strip())
        except Exception as exc:
            lines.append(f"(pip freeze failed: {exc})")
        (self.dir / "env.txt").write_text("\n".join(lines), encoding="utf-8")

    def __enter__(self) -> "EventLog":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
