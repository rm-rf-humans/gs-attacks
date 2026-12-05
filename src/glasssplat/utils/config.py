from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def _parse_scalar(text: str) -> Any:
    value = yaml.safe_load(text)
    if isinstance(value, str):          # YAML 1.1 reads "5e-4" as a string
        try:
            return float(value)
        except ValueError:
            return value
    return value


def set_dotted(cfg: dict, key: str, value: Any) -> None:
    node = cfg
    *parents, leaf = key.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = value


def get_dotted(cfg: dict, key: str, default: Any = None) -> Any:
    node: Any = cfg
    for p in key.split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> dict:
    cfg: dict = {}
    if path is not None:
        path = Path(path)
        cfg = yaml.safe_load(path.read_text()) or {}
        base = cfg.pop("_base_", None)
        if base is not None:
            cfg = deep_merge(load_config(path.parent / base), cfg)
    for item in overrides or []:
        key, _, val = item.partition("=")
        set_dotted(cfg, key.strip(), _parse_scalar(val))
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False))
