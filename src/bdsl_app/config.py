"""Configuration loading — configs/app.yaml (plan §6)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# src/bdsl_app/config.py -> parents[0]=bdsl_app, [1]=src, [2]=repo root
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "app.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the app config as a plain nested dict."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"config {cfg_path} is not a mapping")
    return cfg


def get_cfg(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    """Fetch a dotted key such as "segmenter.on_hold_s"."""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node
