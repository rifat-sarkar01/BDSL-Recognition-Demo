"""Frozen dataclasses and interfaces — plan §5.

Do not change these signatures without recording a decision in docs/DECISIONS.md.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class FrameLM:
    t: float                      # seconds since source start
    vec: np.ndarray | None        # (144,) float32 normalized; None if pose/hands unusable
    hands: tuple[bool, bool]      # (left_present, right_present)


@dataclass
class Segment:
    t_start: float
    t_end: float
    x: np.ndarray                 # (128,144) float32, front-aligned; pad value/mask = training code [VERIFY]
    n_valid: int                  # real frames before padding


@dataclass
class ModelOut:
    name: str                     # "gcn_joint" | "gcn_fused" | "ensemble"
    probs: np.ndarray             # (550,) softmax
    topk: list[tuple[int, float]] # k=5, sorted desc
    ms: float                     # inference latency


@dataclass
class WordEvent:
    t_start: float
    t_end: float
    a: ModelOut
    b: ModelOut
    ens: ModelOut
    status: str                   # "accepted" | "uncertain"
    idx: int                      # ensemble top-1 class


@dataclass
class SentenceResult:
    words: list[WordEvent]
    words_chosen: list[str]
    sentence_bn: str
    source: str                   # "llm:anthropic" | "llm:gemini" | "rule"
    audio_path: str | None
    timings_ms: dict[str, float]


class Extractor:   # noqa: D101 - interface, plan §5
    def process(self, frame_bgr: np.ndarray, t: float) -> FrameLM:  # noqa: D102
        raise NotImplementedError


class Segmenter:   # noqa: D101
    def push(self, f: FrameLM) -> list[Segment]:  # noqa: D102
        raise NotImplementedError

    def flush(self) -> list[Segment]:  # noqa: D102
        raise NotImplementedError


class Recognizer:  # noqa: D101
    def predict(self, seg: Segment) -> tuple[ModelOut, ModelOut, ModelOut]:  # noqa: D102 - A, B, ensemble
        raise NotImplementedError


class WordFilter:  # noqa: D101
    def decide(self, t0: float, t1: float, a: ModelOut, b: ModelOut, ens: ModelOut) -> WordEvent | None:  # noqa: D102
        raise NotImplementedError


class LLMCorrector:  # noqa: D101
    def correct(self, words: list[WordEvent], labels: list[str]) -> tuple[list[str], str, str]:  # noqa: D102 - chosen, sentence, source
        raise NotImplementedError


class TTSBackend:  # noqa: D101
    def speak(self, text: str) -> str | None:  # noqa: D102 - returns audio path
        raise NotImplementedError
