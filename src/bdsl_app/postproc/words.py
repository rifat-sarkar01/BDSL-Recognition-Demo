"""Word post-processing — plan §7.4 (milestone M3).

* **Accept rule** (§7.4): the ensemble word is ``accepted`` when its top-1
  probability >= ``words.tau`` *and* the top1-top2 gap >= ``words.margin``;
  otherwise ``uncertain`` (kept and flagged, never dropped for low confidence).
* **Dedupe** (§7.4): drop an event whose top-1 equals the previous *emitted*
  event's top-1 and starts within ``words.dedupe_s`` of it (sliding mode
  produces overlapping windows; gated mode can re-fire on one sign).
* **Vocabulary mask** (§7.3): with ``words.vocab_preset: demo38`` the probs of
  A, B and the ensemble are zeroed outside the preset and renormalised before
  the accept rule runs, so the decision and the displayed top-k are made on the
  same (masked) distribution.  ``all`` leaves the raw 550-way output untouched.

Calibration of ``tau``/``margin``: ``scripts/calibrate_segmenter.py`` stage B
(segment-level precision/recall on the val split).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..config import REPO_ROOT, get_cfg
from ..models.ensemble import model_out
from ..types import ModelOut, WordEvent, WordFilter

DEFAULT_VOCAB_PATH = REPO_ROOT / "assets" / "demo_vocab.json"


def mask_probs(probs: np.ndarray, mask_idx: np.ndarray | None) -> np.ndarray:
    """Zero classes outside ``mask_idx`` and renormalise (plan §7.3).

    ``mask_idx=None`` (preset ``all``) returns the input unchanged.  An empty
    masked mass cannot happen with a softmax, but is guarded anyway: the
    unmasked row is returned rather than dividing by zero.
    """
    if mask_idx is None:
        return np.asarray(probs, dtype=np.float32)
    p = np.asarray(probs, dtype=np.float32).copy()
    keep = np.zeros(p.shape[0], dtype=bool)
    keep[np.asarray(mask_idx, dtype=int)] = True
    p[~keep] = 0.0
    total = float(p.sum())
    if total <= 0.0:
        return np.asarray(probs, dtype=np.float32)
    return p / np.float32(total)


def load_vocab_indices(preset: str, path: str | Path | None = None) -> np.ndarray | None:
    """Class indices of a vocabulary preset (``all`` -> ``None`` = no mask)."""
    if preset in (None, "all"):
        return None
    vocab_path = Path(path) if path is not None else DEFAULT_VOCAB_PATH
    with open(vocab_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("name") != preset:
        raise ValueError(f"vocab {vocab_path} is {data.get('name')!r}, not {preset!r}")
    idx = sorted(int(w["idx"]) for w in data["words"])
    if len(idx) != int(data.get("n", len(idx))):
        raise ValueError(f"vocab {preset}: n={data.get('n')} != {len(idx)} words")
    return np.asarray(idx, dtype=int)


class VocabWordFilter(WordFilter):
    """Plan §5 ``WordFilter``: one segment's ModelOuts -> ``WordEvent`` | None."""

    def __init__(self, tau: float = 0.35, margin: float = 0.10,
                 dedupe_s: float = 1.0,
                 mask_idx: np.ndarray | None = None) -> None:
        self.tau = float(tau)
        self.margin = float(margin)
        self.dedupe_s = float(dedupe_s)
        self.mask_idx = mask_idx
        self._last_idx: int | None = None
        self._last_t0 = 0.0

    @classmethod
    def from_config(cls, cfg: dict) -> "VocabWordFilter":
        """Build from ``configs/app.yaml`` (``words:`` block)."""
        preset = str(get_cfg(cfg, "words.vocab_preset", "all"))
        return cls(
            tau=float(get_cfg(cfg, "words.tau", 0.35)),
            margin=float(get_cfg(cfg, "words.margin", 0.10)),
            dedupe_s=float(get_cfg(cfg, "words.dedupe_s", 1.0)),
            mask_idx=load_vocab_indices(preset),
        )

    def _mask_out(self, out: ModelOut) -> ModelOut:
        if self.mask_idx is None:
            return out
        return model_out(out.name, mask_probs(out.probs, self.mask_idx), ms=out.ms)

    def decide(self, t0: float, t1: float, a: ModelOut, b: ModelOut,
               ens: ModelOut) -> WordEvent | None:  # noqa: D102 - plan §5
        a2, b2, e2 = self._mask_out(a), self._mask_out(b), self._mask_out(ens)
        top = e2.topk
        p1 = top[0][1]
        p2 = top[1][1] if len(top) > 1 else 0.0
        status = "accepted" if (p1 >= self.tau and (p1 - p2) >= self.margin) \
            else "uncertain"
        idx = top[0][0]
        if (self._last_idx is not None and idx == self._last_idx
                and t0 - self._last_t0 < self.dedupe_s):
            return None                       # §7.4 dedupe: repeated word too soon
        self._last_idx, self._last_t0 = idx, float(t0)
        return WordEvent(t_start=float(t0), t_end=float(t1),
                         a=a2, b=b2, ens=e2, status=status, idx=idx)
