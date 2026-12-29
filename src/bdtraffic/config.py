"""Experiment settings: one YAML file per run, with an optional shared `base`."""

from pathlib import Path

import yaml


def merge(base: dict, changes: dict) -> dict:
    out = dict(base)
    for key, value in changes.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load(name: str, folder: str | Path = "configs", changes: dict | None = None) -> dict:
    """Read `folder/name.yaml`, fill in its base, then apply `changes` (used for short trial runs)."""
    config = yaml.safe_load((Path(folder) / f"{name}.yaml").read_text(encoding="utf-8")) or {}
    if "base" in config:
        config = merge(load(config.pop("base"), folder), config)
    return merge(config, changes or {})
