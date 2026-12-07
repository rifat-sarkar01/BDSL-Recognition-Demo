"""Plan §7.5 prompt: the system prompt is **verbatim** from the plan.

``build_user_message`` turns the sentence buffer's :class:`WordEvent` list into
the input JSON the prompt describes (positions with candidate words and a
status).  ``candidates`` is returned alongside so ``validate`` can check that
every chosen word really came from that position's list.
"""

from __future__ import annotations

import json
from typing import Sequence

from ..types import WordEvent

SYSTEM_PROMPT = """\
You convert a sequence of recognized Bangla Sign Language (BDSL) glosses into ONE natural, grammatical Bangla sentence.

The user message is JSON: a list of positions, each with candidate words (most likely first) and a status.

Rules:
1. For each position choose exactly one word from THAT position's candidates. Prefer the first; choose another only when the sentence is clearly more coherent with it.
2. Write sentence_bn in natural Bangla word order using the chosen words. You may add or change ONLY grammatical elements: case markers, verb inflection and tense, auxiliary verbs, postpositions, conjunctions, punctuation (use "।" or "?").
3. Never add new content words (nouns, main verbs, adjectives, names). Never drop a chosen word except an obvious duplicate.
4. If the sequence cannot be made meaningful, output the chosen words in order with minimal fixes.
5. Output ONLY a JSON object, no prose, no code fences:
{"words_chosen": [<one string per position>], "sentence_bn": "<sentence>", "changed": true|false}

Examples:
Input words (top-1 only): আমি, ভাত, খাওয়া  → {"words_chosen":["আমি","ভাত","খাওয়া"],"sentence_bn":"আমি ভাত খাই।","changed":true}
Input words (top-1 only): আমি, স্কুল, যাওয়া → {"words_chosen":["আমি","স্কুল","যাওয়া"],"sentence_bn":"আমি স্কুলে যাই।","changed":true}
Input words (top-1 only): তুমি, নাম, কী      → {"words_chosen":["তুমি","নাম","কী"],"sentence_bn":"তোমার নাম কী?","changed":true}
"""

CANDIDATES_PER_POSITION = 3      # plan §6 llm.use_candidates: "send top-3 per word"


def build_user_message(words: Sequence[WordEvent], labels: Sequence[str],
                       use_candidates: bool = True) -> tuple[str, list[list[str]]]:
    """Input JSON for the prompt + the candidate list per position.

    ``labels[i]`` is the **Bangla** word for class index ``i`` (the prompt and
    the validator work in Bangla script; the CLI's romanised labels are a
    display concern only).  ``use_candidates=False`` sends top-1 only
    (config ``llm.use_candidates``).
    """
    k = CANDIDATES_PER_POSITION if use_candidates else 1
    positions: list[dict[str, object]] = []
    candidates: list[list[str]] = []
    for ev in words:
        top: list[list[object]] = []
        pool: list[str] = []
        for idx, p in ev.ens.topk[:k]:
            w = labels[int(idx)] if 0 <= int(idx) < len(labels) else ""
            if not w or w in pool:
                continue
            top.append([w, round(float(p), 4)])
            pool.append(w)
        if not pool:                       # degenerate: no usable label
            top, pool = [[labels[int(ev.idx)] if 0 <= int(ev.idx) < len(labels) else "", 0.0]], \
                       [labels[int(ev.idx)] if 0 <= int(ev.idx) < len(labels) else ""]
        positions.append({"top": top, "status": ev.status})
        candidates.append(pool)
    return json.dumps({"words": positions}, ensure_ascii=False), candidates
