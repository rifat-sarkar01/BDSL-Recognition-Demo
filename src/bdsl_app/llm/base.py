"""Plan §7.5 fallback chain: retry once -> next provider -> ``rule_fallback``.

``Corrector`` implements the frozen plan §5 ``LLMCorrector`` interface
(``correct(words, labels) -> chosen, sentence, source``).  It owns:

- the input-JSON build (``prompt``) and response validation (``validate``);
- the response cache (hash of the input JSON, ``runs/llm_cache`` per §6
  ``logging.runs_dir``), in-memory + on disk;
- provider iteration in ``llm.provider_order`` with ``llm.retries`` extra
  attempts per provider and ``llm.timeout_s`` per call;
- the terminal ``rule_fallback`` (join top-1 words, end with "।").

Providers are injected as objects with ``name``, ``available()`` and
``complete(system, user, timeout_s) -> str``; tests pass fakes, no network.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Protocol, Sequence

from ..config import REPO_ROOT, get_cfg
from ..types import LLMCorrector, WordEvent
from .prompt import SYSTEM_PROMPT, build_user_message
from .rule_fallback import rule_correct
from .validate import validate

ENV_PATH = REPO_ROOT / ".env"
CACHE_DIR = REPO_ROOT / "runs" / "llm_cache"


def env_key(name: str) -> str | None:
    """Read one key from the process env or ``.env`` (never logged/printed).

    The process environment wins whenever the variable is **present**, even
    as ``''``: an explicit empty value disables the key (DEMO-019), which is
    how a run opts out of a provider without editing ``.env``.
    """
    if name in os.environ:
        return os.environ.get(name) or None
    try:
        from dotenv import dotenv_values
    except ImportError:                      # pragma: no cover - dotenv is a dep
        return None
    if ENV_PATH.exists():
        v = dotenv_values(ENV_PATH).get(name)
        return v or None
    return None


class Provider(Protocol):
    """One LLM adapter (plan §7.5 fallback chain member)."""

    name: str

    def available(self) -> bool: ...
    def complete(self, system: str, user: str, timeout_s: float) -> str: ...


class Cache:
    """Hash-of-input-JSON response cache (plan §7.5), memory + disk."""

    def __init__(self, dir_path: Path | None = None) -> None:
        self.dir = Path(dir_path) if dir_path is not None else CACHE_DIR
        self._mem: dict[str, dict[str, Any]] = {}

    @staticmethod
    def key(system: str, user: str) -> str:
        return hashlib.sha256((system + "\n" + user).encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        if key in self._mem:
            return self._mem[key]
        p = self.dir / f"{key}.json"
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
            self._mem[key] = data
            return data
        return None

    def put(self, key: str, payload: dict[str, Any]) -> None:
        self._mem[key] = payload
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            (self.dir / f"{key}.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:                       # cache is best-effort
            pass


class Corrector(LLMCorrector):
    """Plan §7.5 corrector (frozen §5 ``LLMCorrector``)."""

    def __init__(self, cfg: dict[str, Any], providers: Sequence[Provider] | None = None,
                 cache: Cache | None = None) -> None:
        self.cfg = cfg
        if providers is None:
            from .anthropic_adapter import AnthropicAdapter
            from .gemini_adapter import GeminiAdapter
            providers = [AnthropicAdapter(cfg), GeminiAdapter(cfg)]
        self.providers = list(providers)
        self.cache = cache if cache is not None else Cache()
        self.timeout_s = float(get_cfg(cfg, "llm.timeout_s", 5.0))
        self.retries = int(get_cfg(cfg, "llm.retries", 1))
        self.use_candidates = bool(get_cfg(cfg, "llm.use_candidates", True))
        order = list(get_cfg(cfg, "llm.provider_order", ["anthropic", "gemini", "rule"]))
        by_name = {p.name: p for p in self.providers}
        self.chain = [by_name[n] for n in order if n in by_name]
        self.last_timings_ms: dict[str, float] = {}

    # -------------------------------------------------------------- §5 API --
    def correct(self, words: list[WordEvent], labels: list[str]) -> tuple[list[str], str, str]:
        """chosen, sentence, source — see plan §5 ``LLMCorrector``."""
        import time as _time

        self.last_timings_ms = {}
        if not words:
            return [], "", "rule"
        user, candidates = build_user_message(words, labels, self.use_candidates)
        key = Cache.key(SYSTEM_PROMPT, user)
        hit = self.cache.get(key)
        if hit is not None:
            self.last_timings_ms["llm"] = 0.0
            self.last_timings_ms["cache_hit"] = 1.0
            return list(hit["words_chosen"]), str(hit["sentence_bn"]), str(hit["source"])

        t0 = _time.perf_counter()
        for prov in self.chain:
            if not prov.available():
                continue
            for _ in range(1 + max(0, self.retries)):
                try:
                    raw = prov.complete(SYSTEM_PROMPT, user, self.timeout_s)
                except Exception:             # timeout / network / HTTP -> next try
                    continue
                verdict = validate(raw, candidates)
                if verdict is None:           # malformed output -> next try
                    continue
                chosen, sentence = verdict
                source = f"llm:{prov.name}"
                self.cache.put(key, {"source": source, "words_chosen": chosen,
                                     "sentence_bn": sentence})
                self.last_timings_ms["llm"] = (_time.perf_counter() - t0) * 1000.0
                return chosen, sentence, source
        chosen, sentence = rule_correct(words, labels)
        self.last_timings_ms["llm"] = (_time.perf_counter() - t0) * 1000.0
        return chosen, sentence, "rule"
