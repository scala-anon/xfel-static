"""Concrete :class:`~xfel.core.contracts.ModelBuilder` -- builds the run's surrogate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from xfel.core.config.schema import ModelConfig
    from xfel.core.contracts import Model

__all__ = ["FelModelBuilder"]


@dataclass(frozen=True)
class FelModelBuilder:
    """Builds a fresh ``MultiTaskFELNet`` from a :class:`ModelConfig`.

    The single home for the architecture wiring the train / continual / ablation drivers
    each repeated inline. ``torch`` (via ``net``) is imported inside :meth:`build`, so
    constructing the builder stays dependency-free.
    """

    model_config: "ModelConfig"

    def build(self, input_dim: int, cells: Sequence[Any]) -> "Model":
        """Construct the surrogate for ``input_dim`` features and this run's ``cells``."""
        from xfel.model.net import MultiTaskFELNet
        from xfel.model.quantile import GRIDS

        mc = self.model_config
        spec = None
        if mc.quantile_grid is not None:
            if mc.quantile_grid not in GRIDS:
                raise ValueError(
                    f"unknown model.quantile_grid {mc.quantile_grid!r}; known: {sorted(GRIDS)}"
                )
            spec = GRIDS[mc.quantile_grid]
        return MultiTaskFELNet(
            input_dim,
            list(cells),
            trunk_dims=tuple(mc.trunk_dims),
            head_dims=tuple(mc.head_dims),
            output_size=mc.output_size,
            dropout=mc.dropout,
            quantile_spec=spec,
            quantile_pinball_weight=mc.quantile_pinball_weight,
            quantile_detach_trunk=mc.quantile_detach_trunk,
            distribution=mc.distribution,
        )
