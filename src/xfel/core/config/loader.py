"""Load + validate a :class:`~xfel.core.config.schema.FullConfig` from YAML.

Precedence, low -> high: schema defaults -> primary YAML -> extra YAMLs -> ``--set`` overrides.
"""

from __future__ import annotations

import copy
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml

from .schema import FullConfig

__all__ = ["load_config", "FullConfig"]

# _deep_merge/_apply_set_overrides are re-exported to xfel.core.config.recipe so recipes and
# load_config share one precedence rule.


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into ``base`` (override wins on leaves)."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _apply_set_overrides(config_dict: dict, overrides: list[str]) -> dict:
    """Apply ``--set key.subkey=value`` overrides (dot paths, YAML-typed values)."""
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Invalid override '{override}'; expected 'key=value'.")
        key_path, raw_value = override.split("=", 1)
        value = yaml.safe_load(raw_value)  # so epochs=100 is an int, not "100"
        if isinstance(value, (date, datetime)):
            value = value.isoformat()
        node = config_dict
        keys = key_path.split(".")
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
    return config_dict


def load_config(
    config_path: str | Path | None = None,
    overrides: list[str] | None = None,
    extra_configs: list[str | Path] | None = None,
) -> FullConfig:
    """Load a validated :class:`FullConfig` (all defaults when ``config_path`` is None)."""
    config_dict: dict[str, Any] = {}

    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path) as handle:
            config_dict = yaml.safe_load(handle) or {}

    for extra in extra_configs or []:
        extra_path = Path(extra)
        if extra_path.exists():
            with open(extra_path) as handle:
                config_dict = _deep_merge(config_dict, yaml.safe_load(handle) or {})

    if overrides:
        config_dict = _apply_set_overrides(config_dict, overrides)

    return FullConfig(**config_dict)
