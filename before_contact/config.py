"""YAML config with dotted command-line overrides."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULT = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def _merge(base: dict, new: dict) -> dict:
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(argv: list[str] | None = None) -> dict:
    """Load configs/default.yaml, then apply `--config file.yaml` and `a.b=value` arguments in order."""
    with open(DEFAULT) as f:
        cfg = yaml.safe_load(f)
    argv = list(argv or [])
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--config":
            with open(argv[i + 1]) as f:
                _merge(cfg, yaml.safe_load(f) or {})
            i += 2
            continue
        if "=" not in arg:
            raise SystemExit(f"cannot parse argument {arg!r}; expected key=value or --config file.yaml")
        key, value = arg.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            if p not in node:
                raise SystemExit(f"unknown config key {key!r}")
            node = node[p]
        if leaf not in node:
            raise SystemExit(f"unknown config key {key!r}")
        node[leaf] = yaml.safe_load(value)
        i += 1
    return cfg


def with_overrides(cfg: dict, **dotted) -> dict:
    """Copy of cfg with e.g. {'sample.num_frames': 4} applied."""
    out = copy.deepcopy(cfg)
    for key, value in dotted.items():
        node = out
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = value
    return out
