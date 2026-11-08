"""YAML config loading with `_base_` inheritance and dotted CLI overrides."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from typing import Any

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("_base_", None)
    if base:
        bases = base if isinstance(base, list) else [base]
        merged: dict = {}
        for b in bases:
            optional = b.startswith("?")          # "?file.yaml" = merge if it exists
            bp = os.path.join(os.path.dirname(path), b.lstrip("?"))
            if optional and not os.path.exists(bp):
                continue
            merged = deep_merge(merged, load_yaml(bp))
        cfg = deep_merge(merged, cfg)
    return cfg


def _parse_value(s: str) -> Any:
    try:
        v = yaml.safe_load(s)
    except yaml.YAMLError:
        return s
    if isinstance(v, str):          # YAML 1.1 reads "2e-5" as a string
        try:
            return float(v) if any(c in v for c in ".eE") else int(v)
        except ValueError:
            pass
    return v


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """overrides like ["train.lr=2e-5", "credit.name=episode_gate"]."""
    cfg = copy.deepcopy(cfg)
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(val)
    return cfg


def load_config(path: str, overrides: list[str] | None = None) -> dict:
    return apply_overrides(load_yaml(path), overrides)


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def get(cfg: dict, dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for p in dotted.split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node
