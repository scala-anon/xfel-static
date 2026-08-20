"""Stage 0 -- configuration (the single source of truth for a run).

Stdlib + pydantic/pyyaml only; importing this stage must not pull in the scientific stack.
"""

from __future__ import annotations

from .loader import load_config
from .recipe import RecipeMeta, list_recipes, load_recipe
from .schema import (
    DataConfig,
    EvaluationConfig,
    FullConfig,
    ModelConfig,
    PathsConfig,
    TrackingConfig,
    TrainingConfig,
)

__all__ = [
    "load_config",
    "load_recipe",
    "list_recipes",
    "RecipeMeta",
    "FullConfig",
    "PathsConfig",
    "DataConfig",
    "ModelConfig",
    "TrainingConfig",
    "EvaluationConfig",
    "TrackingConfig",
]
