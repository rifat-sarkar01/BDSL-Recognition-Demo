"""Model loading — plan §7.3.

Architecture is inferred from the checkpoint tensor shapes (see docs/DECISIONS.md
DEMO-002): widths and in_ch are the only structural knobs, and dropout has no
effect under model.eval(), so no external hyperparameter file is required.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import REPO_ROOT, get_cfg, load_config
from .defs.stgcn import SignGCN, V_NODES, build_adjacency

# Expected parameter counts (measured from the tuned runs' metrics.json,
# F:\BDSL\kaggle_outputs\tuned_outputs\runs\*/metrics.json, "params" field).
EXPECTED_PARAMS: dict[str, int] = {
    "gcn_joint": 3_309_558,
    "gcn_fused": 2_165_734,
}


def infer_arch(state_dict: dict[str, torch.Tensor]) -> dict[str, int]:
    """Derive (in_ch, w1, w2, w3, num_classes) from a SignGCN state dict."""
    in_ch = state_dict["data_bn.weight"].shape[0] // V_NODES
    # gcn.weight of block i has shape (cout * K, cin, 1, 1) with K=3;
    # cfgs = [(in,w1,2),(w1,w1,1),(w1,w2,2),(w2,w2,1),(w2,w3,2),(w3,w3,1)]
    k = state_dict["blocks.0.A"].shape[0]
    w1 = state_dict["blocks.0.gcn.weight"].shape[0] // k
    w2 = state_dict["blocks.2.gcn.weight"].shape[0] // k
    w3 = state_dict["blocks.4.gcn.weight"].shape[0] // k
    num_classes = state_dict["head.1.weight"].shape[0]
    return {"in_ch": in_ch, "w1": w1, "w2": w2, "w3": w3, "num_classes": num_classes}


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """torch.load a training checkpoint (dict with keys model/epoch/val_metrics/config/in_dim)."""
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "model" not in ck:
        raise ValueError(f"unexpected checkpoint format in {path}")
    return ck


def build_model_from_checkpoint(path: str | Path, name: str | None = None) -> SignGCN:
    """Construct SignGCN matching the checkpoint and load its (EMA) weights."""
    ck = load_checkpoint(path)
    sd: dict[str, torch.Tensor] = ck["model"]
    arch = infer_arch(sd)
    model = SignGCN(arch["in_ch"], arch["num_classes"], build_adjacency(),
                    widths=(arch["w1"], arch["w2"], arch["w3"]),
                    dropout=0.0, head_dropout=0.0)   # dropout inert under eval()
    model.load_state_dict(sd, strict=True)           # raises on any mismatch
    model.eval()
    if name is not None:
        expected = EXPECTED_PARAMS.get(name)
        if expected is not None:
            got = sum(p.numel() for p in model.parameters())
            if got != expected:
                raise ValueError(f"{name}: parameter count {got} != expected {expected}")
    return model


def resolve_ckpt_path(cfg: dict[str, Any], key: str) -> Path:
    """Resolve models.a/models.b ckpt path (relative paths are repo-root-relative)."""
    raw = get_cfg(cfg, key)
    if not raw:
        raise KeyError(f"config has no '{key}'")
    p = Path(raw)
    return p if p.is_absolute() else REPO_ROOT / p


def load_models(cfg: dict[str, Any] | None = None) -> dict[str, SignGCN]:
    """Load both configured models (A=gcn_joint, B=gcn_fused) on CPU, eval mode."""
    cfg = cfg if cfg is not None else load_config()
    torch.set_num_threads(int(get_cfg(cfg, "models.torch_threads", 2)))
    models: dict[str, SignGCN] = {}
    for key in ("models.a", "models.b"):
        name = get_cfg(cfg, f"{key}.name")
        models[name] = build_model_from_checkpoint(resolve_ckpt_path(cfg, f"{key}.ckpt"), name=name)
    return models


def predict_probs(model: SignGCN, x: np.ndarray, lengths: np.ndarray,
                  batch_size: int = 64) -> np.ndarray:
    """Softmax probabilities for a batch of (N,128,144) float arrays. Returns (N,550)."""
    from .defs.stgcn import stream_feats  # local import to keep module import cheap

    name = _stream_of(model)
    outs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            xb = torch.from_numpy(x[start:start + batch_size].astype(np.float32))
            lb = torch.from_numpy(lengths[start:start + batch_size].astype(np.int64))
            feats = stream_feats(xb, lb, name)
            logits = model(feats, lb)
            outs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    n_classes = model.head[1].out_features
    return np.concatenate(outs, axis=0) if outs else np.empty((0, n_classes), np.float32)


def _stream_of(model: SignGCN) -> str:
    """Recover the stream name ('joint'/'fused') from in_ch (6 / 12)."""
    return {6: "joint", 12: "fused"}[model.in_ch]


def timed_predict(model: SignGCN, x: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, float]:
    """Single-segment predict with latency in ms (plan: ModelOut.ms)."""
    t0 = time.perf_counter()
    probs = predict_probs(model, x[None, ...], lengths[None, ...], batch_size=1)
    return probs[0], (time.perf_counter() - t0) * 1000.0
