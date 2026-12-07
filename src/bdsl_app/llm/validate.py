"""Plan §7.5 validation — reject and fall through on **any** failure.

Rules (verbatim from the plan):
- parses as JSON; has the 3 keys;
- ``len(words_chosen) == number of positions`` and each chosen word is in
  that position's candidate list;
- ``sentence_bn`` non-empty, >= 80 % Bangla-script characters (ignoring
  spaces/punctuation), length <= 2.5 x the joined chosen words.

``validate`` returns ``(words_chosen, sentence_bn)`` on success and ``None``
on any failure — the caller then retries / moves to the next provider /
falls back to the rule.
"""

from __future__ import annotations

import json
import string
from typing import Sequence

REQUIRED_KEYS = {"words_chosen", "sentence_bn", "changed"}
BANGLA_LO, BANGLA_HI = 0x0980, 0x09FF      # Unicode block Bengali
MIN_BANGLA_FRAC = 0.80
MAX_LEN_FACTOR = 2.5
# "ignoring spaces/punctuation": ASCII punctuation + the Bangla danda/dashes
_IGNORE = set(string.punctuation) | set("।॥–—…‘’“” ")


def _is_bangla(ch: str) -> bool:
    return BANGLA_LO <= ord(ch) <= BANGLA_HI


def bangla_fraction(text: str) -> float:
    """Fraction of Bangla-script chars among the *significant* characters."""
    sig = [c for c in text if c not in _IGNORE]
    if not sig:
        return 0.0
    return sum(1 for c in sig if _is_bangla(c)) / len(sig)


def validate(text: str, candidates: Sequence[Sequence[str]]) -> tuple[list[str], str] | None:
    """Validate one raw LLM response against the sent positions."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict) or not REQUIRED_KEYS.issubset(data):
        return None
    chosen = data["words_chosen"]
    sentence = data["sentence_bn"]
    if not isinstance(chosen, list) or not all(isinstance(w, str) for w in chosen):
        return None
    if not isinstance(sentence, str):
        return None
    if len(chosen) != len(candidates):
        return None
    for w, pool in zip(chosen, candidates):
        if w not in pool:
            return None
    sentence = sentence.strip()
    if not sentence:
        return None
    if bangla_fraction(sentence) < MIN_BANGLA_FRAC:
        return None
    joined_len = sum(len(w) for w in chosen)
    if joined_len > 0 and len(sentence) > MAX_LEN_FACTOR * joined_len:
        return None
    return chosen, sentence
