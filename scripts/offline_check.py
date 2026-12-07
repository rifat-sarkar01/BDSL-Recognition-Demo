"""M4 step 4 — offline test: network disabled, rule fallback + MMS must work.

Disables the network at the socket level (``socket.socket.connect``,
``socket.create_connection``, ``socket.getaddrinfo`` all raise), then checks:

1. LLM: providers marked available but every call fails -> ``Corrector``
   falls through to the **rule** fallback (no crash, no hang).
2. TTS: ``gtts`` (needs internet) fails -> the chain falls through to **mms**,
   which must synthesise a wav from the local Hugging Face cache only
   (``local_files_only=True``; ``HF_HUB_OFFLINE=1``).

Prints an ASCII-only report, writes ``runs/offline_check_<ts>.json`` and
exits 0 only when both checks pass (plan §M4 step 4).
"""

from __future__ import annotations

import json
import socket
import time
from pathlib import Path

TEXT = "আমি ভাত খাই।"


def disable_network() -> None:
    def blocked(*_a, **_k):
        raise OSError("offline_check: network disabled")

    socket.socket.connect = blocked           # type: ignore[method-assign]
    socket.create_connection = blocked        # type: ignore[assignment]
    socket.getaddrinfo = blocked              # type: ignore[assignment]


def main() -> int:
    # offline guarantees before transformers/gtts are imported
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    disable_network()
    from bdsl_app.cli import ascii_safe, load_labels
    from bdsl_app.config import load_config
    from bdsl_app.llm import build_corrector
    from bdsl_app.llm.base import Cache
    from bdsl_app.tts import build_tts

    cfg = load_config()
    labels = load_labels(key="bangla")
    out: dict = {"network": "disabled", "checks": {}}

    # ---------------------------------------------------------- 1. LLM ----
    # fake keys so the adapters *are* available -> the network is what fails
    os.environ.setdefault("ANTHROPIC_API_KEY", "offline-check-fake")
    os.environ.setdefault("GEMINI_API_KEY", "offline-check-fake")
    words = _fake_words()
    corrector = build_corrector(cfg)
    t0 = time.perf_counter()
    chosen, sentence, source = corrector.correct(words, labels)
    llm_ms = (time.perf_counter() - t0) * 1000.0
    rule_ok = source == "rule" and bool(sentence)
    out["checks"]["llm_rule_fallback"] = {
        "ok": rule_ok, "source": source, "ms": round(llm_ms, 1),
        "sentence": sentence}
    print(f"[1] llm no-network  -> source={source} in {llm_ms:.0f} ms "
          f"({ascii_safe(sentence)})")

    # ---------------------------------------------------------- 2. TTS ----
    tts = build_tts(cfg)
    t0 = time.perf_counter()
    path1 = tts.speak(TEXT)
    tts1_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    path2 = tts.speak(TEXT)
    tts2_ms = (time.perf_counter() - t0) * 1000.0
    mms_ok = (path1 is not None and tts.last_backend == "mms"
              and Path(path1).exists() and Path(path1).stat().st_size > 0
              and path2 == path1)
    out["checks"]["tts_mms_offline"] = {
        "ok": bool(mms_ok), "backend": tts.last_backend,
        "first_ms": round(tts1_ms, 1), "cached_ms": round(tts2_ms, 1),
        "audio": path1, "bytes": Path(path1).stat().st_size if path1 else 0}
    print(f"[2] tts offline     -> backend={tts.last_backend} "
          f"first {tts1_ms:.0f} ms, cached {tts2_ms:.0f} ms, "
          f"{out['checks']['tts_mms_offline']['bytes']} bytes")

    ok = rule_ok and mms_ok
    out["pass"] = bool(ok)
    from bdsl_app.config import REPO_ROOT
    run_id = time.strftime("offline_check_%Y%m%d_%H%M%S")
    dst = REPO_ROOT / "runs" / f"{run_id}.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {dst}")
    print("OFFLINE CHECK:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def _fake_words():
    """Three WordEvents (top-1 class 0,1,2) without needing a model run."""
    import numpy as np
    from bdsl_app.models.ensemble import model_out
    from bdsl_app.types import WordEvent

    def out(i: int):
        p = np.full(550, 0.001, dtype=np.float32)
        p[i] = 0.97
        return model_out("ensemble", p, ms=1.0)

    return [WordEvent(t_start=0.0, t_end=1.0, a=out(i), b=out(i), ens=out(i),
                      status="accepted", idx=i) for i in range(3)]


if __name__ == "__main__":
    raise SystemExit(main())
