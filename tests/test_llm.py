"""Unit tests for llm/* (plan §7.5 / §M4 step 1) — mocked, no network."""

from __future__ import annotations

import json

import numpy as np
import pytest

from bdsl_app.llm import base as llm_base
from bdsl_app.llm.base import Cache, Corrector, env_key
from bdsl_app.llm.prompt import SYSTEM_PROMPT, build_user_message
from bdsl_app.llm.rule_fallback import rule_correct
from bdsl_app.llm.validate import bangla_fraction, validate
from bdsl_app.models.ensemble import model_out
from bdsl_app.types import WordEvent

N = 550
LABELS = ["আমি", "ভাত", "খাওয়া"] + ["শব্দ"] * (N - 3)


def _out(top1: int, p1: float) -> object:
    p = np.full(N, (1.0 - p1) / (N - 1), dtype=np.float32)
    p[top1] = p1
    return model_out("ensemble", p, ms=1.0)


def _ev(idx: int = 0, status: str = "accepted") -> WordEvent:
    a = b = e = _out(idx, 0.9)
    return WordEvent(t_start=0.0, t_end=1.0, a=a, b=b, ens=e, status=status, idx=idx)


class FakeProvider:
    """Scripted provider: responses are strings (returned) or exceptions."""

    def __init__(self, name: str, responses: list) -> None:
        self.name = name
        self.responses = list(responses)
        self.calls = 0
        self.available_flag = True
        self.last_user: str | None = None

    def available(self) -> bool:
        return self.available_flag

    def complete(self, system: str, user: str, timeout_s: float) -> str:
        self.calls += 1
        self.last_user = user
        r = self.responses.pop(0) if self.responses else "not json"
        if isinstance(r, Exception):
            raise r
        return r


def _good_response(candidates: list[list[str]]) -> str:
    chosen = [pool[0] for pool in candidates]
    return json.dumps({"words_chosen": chosen,
                       "sentence_bn": " ".join(chosen) + "।",
                       "changed": False}, ensure_ascii=False)


def _cfg(order: list[str], **llm_extra: object) -> dict:
    llm = {"provider_order": order, "timeout_s": 5, "retries": 1,
           "use_candidates": True}
    llm.update(llm_extra)
    return {"llm": llm}


# ---------------------------------------------------------------- prompt ----
def test_prompt_builds_positions_with_bangla_and_status():
    words = [_ev(0, "accepted"), _ev(1, "uncertain")]
    user, candidates = build_user_message(words, LABELS, True)
    data = json.loads(user)
    assert [p["status"] for p in data["words"]] == ["accepted", "uncertain"]
    assert data["words"][0]["top"][0][0] == "আমি"
    assert candidates[0][0] == "আমি" and candidates[1][0] == "ভাত"
    assert len(candidates[0]) == 3                     # top-3 (llm.use_candidates)
    assert all(isinstance(p, float) for _, p in data["words"][0]["top"])


def test_prompt_top1_only_when_use_candidates_false():
    user, candidates = build_user_message([_ev(0)], LABELS, False)
    data = json.loads(user)
    assert len(data["words"][0]["top"]) == 1
    assert len(candidates[0]) == 1


def test_prompt_is_valid_json_and_not_ascii_escaped():
    user, _ = build_user_message([_ev(0)], LABELS, True)
    assert "আমি" in user                            # ensure_ascii=False


# -------------------------------------------------------------- validate ----
def test_bangla_fraction_ignores_spaces_and_punctuation():
    assert bangla_fraction("আমি ভাত খাই।") == 1.0
    assert bangla_fraction("") == 0.0
    assert bangla_fraction("hello") == 0.0


def test_validate_accepts_well_formed_response():
    _user, cands = build_user_message([_ev(0), _ev(1)], LABELS, True)
    raw = _good_response(cands)
    out = validate(raw, cands)
    assert out is not None
    chosen, sentence = out
    assert chosen == ["আমি", "ভাত"] and sentence.endswith("।")


@pytest.mark.parametrize("bad", [
    "not json at all",
    '{"words_chosen": ["আমি"], "sentence_bn": "x"}',          # missing key
    '{"words_chosen": ["আমি"], "sentence_bn": "আমি।", "changed": true}',          # wrong count (1 vs 2)
    '{"words_chosen": ["সে", "ভাত"], "sentence_bn": "সে ভাত।", "changed": true}',    # not in pool
    '{"words_chosen": ["আমি", "ভাত"], "sentence_bn": "   ", "changed": true}',       # empty
    '{"words_chosen": ["আমি", "ভাত"], "sentence_bn": "this is english text here", "changed": true}',
    '{"words_chosen": ["আমি", "ভাত"], "sentence_bn": 5, "changed": true}',            # wrong type
])
def test_validate_rejects_malformed_outputs(bad: str):
    _user, cands = build_user_message([_ev(0), _ev(1)], LABELS, True)
    assert validate(bad, cands) is None


def test_validate_rejects_overlong_sentence():
    _user, cands = build_user_message([_ev(0)], LABELS, True)
    chosen = ["আমি"]
    long_sentence = "আমি" * 40 + "।"                 # >> 2.5x joined length
    raw = json.dumps({"words_chosen": chosen, "sentence_bn": long_sentence,
                      "changed": True}, ensure_ascii=False)
    assert validate(raw, cands) is None


# --------------------------------------------------------- rule fallback ----
def test_rule_fallback_joins_top1_and_ends_with_danda():
    words = [_ev(0), _ev(1), _ev(2)]
    chosen, sentence = rule_correct(words, LABELS)
    assert chosen == ["আমি", "ভাত", "খাওয়া"]
    assert sentence == "আমি ভাত খাওয়া।"


# ------------------------------------------------------------- corrector ----
def test_corrector_success_then_cache(tmp_path):
    _user, cands = build_user_message([_ev(0)], LABELS, True)
    prov = FakeProvider("anthropic", [_good_response(cands)])
    c = Corrector(_cfg(["anthropic", "rule"]), providers=[prov],
                  cache=Cache(tmp_path))
    words = [_ev(0)]
    chosen, sentence, source = c.correct(words, LABELS)
    assert source == "llm:anthropic" and chosen == ["আমি"]
    assert sentence == "আমি।"
    assert c.last_timings_ms["llm"] >= 0
    # second identical call: served from cache, provider not called again
    chosen2, _s2, source2 = c.correct(words, LABELS)
    assert source2 == "llm:anthropic" and prov.calls == 1
    assert chosen2 == chosen
    assert c.last_timings_ms["cache_hit"] == 1.0
    # and the cache survives a new Corrector (on-disk)
    c2 = Corrector(_cfg(["anthropic", "rule"]), providers=[FakeProvider("anthropic", [])],
                   cache=Cache(tmp_path))
    _ch, _se, src3 = c2.correct(words, LABELS)
    assert src3 == "llm:anthropic"


def test_corrector_retries_once_then_next_provider(tmp_path):
    _user, cands = build_user_message([_ev(0)], LABELS, True)
    good = _good_response(cands)
    a = FakeProvider("anthropic", [TimeoutError("t"), ValueError("bad json")])
    g = FakeProvider("gemini", [good])
    c = Corrector(_cfg(["anthropic", "gemini", "rule"]), providers=[a, g],
                  cache=Cache(tmp_path))
    _ch, _se, source = c.correct([_ev(0)], LABELS)
    assert source == "llm:gemini"
    assert a.calls == 2                              # retries: 1 -> 1+1 attempts
    assert g.calls == 1


def test_corrector_rejects_invalid_output_then_rule(tmp_path):
    # provider answers with a sentence that fails validation (not in pool)
    bad = json.dumps({"words_chosen": ["সে"], "sentence_bn": "সে একটি বাক্য।",
                      "changed": True}, ensure_ascii=False)
    prov = FakeProvider("anthropic", [bad, bad, bad])
    c = Corrector(_cfg(["anthropic", "rule"]), providers=[prov],
                  cache=Cache(tmp_path))
    chosen, sentence, source = c.correct([_ev(0)], LABELS)
    assert source == "rule"
    assert chosen == ["আমি"] and sentence == "আমি।"
    assert prov.calls == 2                              # initial + 1 retry


def test_corrector_no_provider_available_goes_rule(tmp_path):
    prov = FakeProvider("anthropic", [])
    prov.available_flag = False
    c = Corrector(_cfg(["anthropic", "rule"]), providers=[prov],
                  cache=Cache(tmp_path))
    _ch, sentence, source = c.correct([_ev(0), _ev(1)], LABELS)
    assert source == "rule" and sentence == "আমি ভাত।"
    assert prov.calls == 0


def test_corrector_empty_words_short_circuits(tmp_path):
    c = Corrector(_cfg(["anthropic", "rule"]), providers=[], cache=Cache(tmp_path))
    assert c.correct([], LABELS) == ([], "", "rule")


def test_corrector_honours_config_order(tmp_path):
    _user, cands = build_user_message([_ev(0)], LABELS, True)
    good = _good_response(cands)
    a = FakeProvider("anthropic", [good])
    g = FakeProvider("gemini", [good])
    c = Corrector(_cfg(["gemini", "anthropic", "rule"]), providers=[a, g],
                  cache=Cache(tmp_path))
    _ch, _se, source = c.correct([_ev(0)], LABELS)
    assert source == "llm:gemini" and g.calls == 1 and a.calls == 0


def test_system_prompt_is_the_plan_text():
    assert "Output ONLY a JSON object, no prose, no code fences" in SYSTEM_PROMPT
    assert SYSTEM_PROMPT.startswith("You convert a sequence of recognized")


# ---------------------------------------------------------------- DEMO-019 --
def _fake_env(tmp_path, monkeypatch, value: str = "from-file\n") -> None:
    """Point env_key at a temp .env so tests never touch the real one."""
    p = tmp_path / ".env"
    p.write_text(f"GEMINI_API_KEY={value}", encoding="utf-8")
    monkeypatch.setattr(llm_base, "ENV_PATH", p)


def test_env_key_empty_env_var_disables_key(tmp_path, monkeypatch):
    """DEMO-019: process env wins even when '' -- no silent .env fallback."""
    _fake_env(tmp_path, monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "")
    assert env_key("GEMINI_API_KEY") is None


def test_env_key_env_var_wins_over_env_file(tmp_path, monkeypatch):
    _fake_env(tmp_path, monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "from-process")
    assert env_key("GEMINI_API_KEY") == "from-process"


def test_env_key_falls_back_to_env_file_when_unset(tmp_path, monkeypatch):
    _fake_env(tmp_path, monkeypatch, value="from-file\n")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert env_key("GEMINI_API_KEY") == "from-file"


def test_env_key_absent_everywhere_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_base, "ENV_PATH", tmp_path / "nope.env")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert env_key("GEMINI_API_KEY") is None
