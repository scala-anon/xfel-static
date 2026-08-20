"""Self-contained run recipes -- ``xfel train sase-hxr`` with zero flags.

A recipe is a named YAML under the packaged config tree bundling cell / stages /
overrides, layered over shared defaults and a machine-specific env profile.

Precedence, low -> high (same merge semantics as :func:`xfel.core.config.load_config`)::

    schema defaults  <  default.yaml  <  env/<env>.yaml  <  <recipe body>  <  --set

Recipes ship as package data (resolved from ``__file__``) so commands work from any CWD;
set ``$XFEL_CONFIG_DIR`` to point at a different tree.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .loader import _apply_set_overrides, _deep_merge
from .schema import FullConfig

__all__ = [
    "RecipeMeta",
    "CONFIG_DIR",
    "config_dir",
    "recipe_path",
    "list_recipes",
    "load_recipe",
]

CONFIG_DIR: Path = Path(__file__).resolve().parent / "presets"

DEFAULT_ENV = "local"


@dataclass(frozen=True)
class RecipeMeta:
    """Non-config metadata from a recipe's ``recipe:`` block (cell / cells / stages / env)."""

    name: str
    description: str = ""
    cell: str | None = None
    cells: tuple[str, ...] = ()
    stages: tuple[str, ...] = ("train",)
    env: str = DEFAULT_ENV

    @property
    def all_cells(self) -> tuple[str, ...]:
        """Every cell the recipe references (``cells`` if set, else the lone ``cell``)."""
        if self.cells:
            return self.cells
        return (self.cell,) if self.cell else ()


def config_dir(override: str | Path | None = None) -> Path:
    """Resolve the config tree: ``override`` -> ``$XFEL_CONFIG_DIR`` -> packaged."""
    if override is not None:
        return Path(override)
    env = os.environ.get("XFEL_CONFIG_DIR")
    return Path(env) if env else CONFIG_DIR


def _normalize(name: str) -> str:
    """Recipe id -> filename stem: ``sase-hxr`` and ``sase_hxr`` both resolve."""
    return name.strip().replace("-", "_")


def recipe_path(name: str, *, dir_override: str | Path | None = None) -> Path:
    """Absolute path to recipe ``name`` (``.yaml`` optional, dashes normalized)."""
    root = config_dir(dir_override)
    stem = _normalize(name)
    if stem.endswith(".yaml"):
        stem = stem[: -len(".yaml")]
    return root / "recipes" / f"{stem}.yaml"


def list_recipes(*, dir_override: str | Path | None = None) -> list[str]:
    """Sorted recipe ids available in the config tree (filename stems)."""
    recipes = config_dir(dir_override) / "recipes"
    if not recipes.is_dir():
        return []
    return sorted(p.stem for p in recipes.glob("*.yaml"))


def _read_yaml(path: Path) -> dict[str, Any]:
    with open(path) as handle:
        return yaml.safe_load(handle) or {}


def load_recipe(
    name: str,
    *,
    env: str | None = None,
    overrides: list[str] | None = None,
    dir_override: str | Path | None = None,
) -> tuple[RecipeMeta, FullConfig]:
    """Resolve recipe ``name`` to its ``(RecipeMeta, FullConfig)``.

    Raises FileNotFoundError (listing known recipes) if the name is unknown.
    """
    root = config_dir(dir_override)
    path = recipe_path(name, dir_override=dir_override)
    if not path.exists():
        known = ", ".join(list_recipes(dir_override=dir_override)) or "(none)"
        raise FileNotFoundError(f"unknown recipe {name!r}; known recipes: {known}")

    body = _read_yaml(path)
    meta_block = body.pop("recipe", {}) or {}
    extends = body.pop("extends", ["default"]) or []
    if isinstance(extends, str):
        extends = [extends]

    env_name = env or os.environ.get("XFEL_ENV") or DEFAULT_ENV

    merged: dict[str, Any] = {}
    for base in extends:
        base_path = root / f"{_normalize(base)}.yaml"
        if not base_path.exists():
            raise FileNotFoundError(f"recipe {name!r} extends missing base {base_path}")
        merged = _deep_merge(merged, _read_yaml(base_path))

    env_path = root / "env" / f"{_normalize(env_name)}.yaml"
    if env_path.exists():
        merged = _deep_merge(merged, _read_yaml(env_path))
    elif env is not None:  # an explicitly-requested env that doesn't exist is an error
        raise FileNotFoundError(f"unknown env profile {env_name!r} ({env_path} not found)")

    merged = _deep_merge(merged, body)
    if overrides:
        merged = _apply_set_overrides(merged, list(overrides))

    cells = meta_block.get("cells") or ()
    meta = RecipeMeta(
        name=meta_block.get("name", _normalize(name)),
        description=meta_block.get("description", ""),
        cell=meta_block.get("cell"),
        cells=tuple(cells),
        stages=tuple(meta_block.get("stages", ("train",))),
        env=env_name,
    )
    return meta, FullConfig(**merged)
