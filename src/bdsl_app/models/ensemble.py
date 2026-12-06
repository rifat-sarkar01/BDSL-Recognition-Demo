"""Two-model ensemble — plan §7.3 and locked decision D3.

D3: the word shown in the sentence comes from ``ensemble = mean(A, B)
probabilities``; models A and B are still reported side by side.  The offline
number the demo is compared against was produced the same way — "probability
averaging of flip-TTA softmax outputs; weights equal"
(``F:\\BDSL\\kaggle_outputs\\BDSL_model_run_facts.md`` §4; ``summary_tuned.md``
"ENSEMBLES of tuned models (prob. averaging)"), so a plain mean of the two
softmax rows is the reference definition, not an approximation.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..config import get_cfg
from ..types import ModelOut, Recognizer, Segment
from .defs.flip import flip_144
from .registry import SignGCN, predict_probs

TOP_K = 5


def mean_probs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Ensemble probabilities = element-wise mean of the two members (D3)."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"prob shape mismatch: {a.shape} vs {b.shape}")
    return (a + b) / np.float32(2.0)


def topk_probs(probs: np.ndarray, k: int = TOP_K) -> list[tuple[int, float]]:
    """Top-``k`` ``(class, prob)`` pairs sorted by descending probability."""
    p = np.asarray(probs, dtype=np.float32).reshape(-1)
    order = np.argsort(-p)[:k]
    return [(int(i), float(p[i])) for i in order]


def model_out(name: str, probs: np.ndarray, ms: float = 0.0) -> ModelOut:
    """Build the plan §5 ``ModelOut`` (name, (550,) probs, top-5, latency)."""
    p = np.asarray(probs, dtype=np.float32).reshape(-1)
    return ModelOut(name=name, probs=p, topk=topk_probs(p), ms=float(ms))


def _predict_one(model: SignGCN, x: np.ndarray, lengths: np.ndarray,
                 flip_tta: bool, batch_size: int) -> tuple[np.ndarray, float]:
    """Softmax probs for one model, latency in ms (optional flip-TTA average)."""
    t0 = time.perf_counter()
    probs = predict_probs(model, x, lengths, batch_size=batch_size)[0]
    if flip_tta:
        x_flip = np.stack([flip_144(x[0])])
        probs = (probs + predict_probs(model, x_flip, lengths,
                                       batch_size=batch_size)[0]) / np.float32(2.0)
    return probs, (time.perf_counter() - t0) * 1000.0


class EnsembleRecognizer(Recognizer):
    """Plan §5 ``Recognizer``: one segment → ``(A, B, ensemble)`` ModelOut.

    ``flip_tta`` mirrors ``configs/app.yaml`` ``models.flip_tta`` (default
    ``false``, plan §6/DEMO-005); when on, each member's probs are averaged with
    its ``flip_144`` pass before ensembling — the basis of the frozen
    74.01 % test top-1.  ``ModelOut.ms`` is the measured latency of each
    member's own call(s); the ensemble adds no inference of its own, so its
    ``ms`` is A + B (the plan's "< 100 ms for A+B" budget).

    Vocabulary masking (§7.3) is applied by the word filter, not here — M2 only
    measures raw 550-way parity.
    """

    def __init__(self, model_a: SignGCN, model_b: SignGCN,
                 name_a: str = "gcn_joint", name_b: str = "gcn_fused",
                 flip_tta: bool = False, batch_size: int = 1) -> None:
        self.model_a = model_a
        self.model_b = model_b
        self.name_a = name_a
        self.name_b = name_b
        self.flip_tta = bool(flip_tta)
        self.batch_size = int(batch_size)

    def predict(self, seg: Segment) -> tuple[ModelOut, ModelOut, ModelOut]:
        x = np.asarray(seg.x, dtype=np.float32)[None, ...]
        lengths = np.array([int(seg.n_valid)], dtype=np.int64)
        a_probs, a_ms = _predict_one(self.model_a, x, lengths,
                                     self.flip_tta, self.batch_size)
        b_probs, b_ms = _predict_one(self.model_b, x, lengths,
                                     self.flip_tta, self.batch_size)
        ens = mean_probs(a_probs, b_probs)
        return (model_out(self.name_a, a_probs, a_ms),
                model_out(self.name_b, b_probs, b_ms),
                model_out("ensemble", ens, a_ms + b_ms))


def build_recognizer(cfg: dict[str, Any],
                     models: dict[str, SignGCN] | None = None) -> EnsembleRecognizer:
    """Build the recognizer from ``configs/app.yaml`` (plan §6 ``models:``).

    ``models`` may be injected (tests, or a caller that already loaded them);
    otherwise ``registry.load_models`` reads the checkpoints.
    """
    from .registry import load_models

    name_a = str(get_cfg(cfg, "models.a.name", "gcn_joint"))
    name_b = str(get_cfg(cfg, "models.b.name", "gcn_fused"))
    if models is None:
        models = load_models(cfg)
    return EnsembleRecognizer(models[name_a], models[name_b],
                              name_a=name_a, name_b=name_b,
                              flip_tta=bool(get_cfg(cfg, "models.flip_tta", False)))
