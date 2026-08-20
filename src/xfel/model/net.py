"""Multi-task FEL surrogate: one shared trunk, one head per operating cell.

provenance: LCLS_FEL_modeling/train_fel_model.py ``FELNeuralNetwork``. ELU, Softplus
output, and dropout placement preserved so a single cell matches the original.
Multi-task rationale: train trunk+head on a data-rich cell (XLEAP-SXR), then
freeze_trunk + add_head to fine-tune a head for a data-poor cell (XLEAP-HXR, 12 shifts).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from xfel.core.cell import Cell
from xfel.core.defaults import DEFAULT_HEAD_DIMS, DEFAULT_TRUNK_DIMS
from xfel.model.gamma import raw_to_gamma_params
from xfel.model.quantile import QuantileSpec, raw_to_quantiles

__all__ = ["MultiTaskFELNet"]

# dropout only after these widths -- matches the original single-task net
_DROPOUT_WIDTHS = frozenset({128, 64, 16})


def _mlp(
    in_dim: int,
    dims: Sequence[int],
    dropout: float,
    *,
    out: int | None = None,
    final: nn.Module | None = None,
) -> tuple[nn.Sequential, int]:
    """Build an ELU MLP; return ``(module, output_width)``."""
    layers: list[nn.Module] = []
    prev = in_dim
    for dim in dims:
        layers.append(nn.Linear(prev, dim))
        layers.append(nn.ELU())
        if dim in _DROPOUT_WIDTHS:
            layers.append(nn.Dropout(p=dropout))
        prev = dim
    if out is not None:
        layers.append(nn.Linear(prev, out))
        if final is not None:
            layers.append(final)
        prev = out
    return nn.Sequential(*layers), prev


def _head_name(cell: Cell | str) -> str:
    """ModuleDict-safe head name for a cell (``|`` -> ``__``; ``.`` is illegal in keys)."""
    key = cell.key if isinstance(cell, Cell) else str(cell)
    return key.replace("|", "__").replace(".", "_")


class MultiTaskFELNet(nn.Module):
    """Shared trunk + one Softplus-output head per :class:`~xfel.evaluate.census.common.Cell`.

    Softplus keeps the output strictly positive -- physical for a pulse-intensity target.

    With ``quantile_spec`` the net is DISTRIBUTIONAL: every cell additionally gets a quantile head
    emitting the monotone quantile vector (:func:`~xfel.model.quantile.raw_to_quantiles`) trained by
    pinball loss. :meth:`forward` still returns the scalar Softplus "mean" head (unchanged point
    contract -- RMSE, forgetting matrix, plots all keep working on it); :meth:`forward_quantiles`
    returns the ``[B, K]`` distribution. The mean head is kept alongside deliberately (C12) so
    median-vs-mean is a measured comparison, not an assumption.
    """

    def __init__(
        self,
        input_size: int,
        cells: Sequence[Cell],
        *,
        trunk_dims: Sequence[int] = tuple(DEFAULT_TRUNK_DIMS),
        head_dims: Sequence[int] = tuple(DEFAULT_HEAD_DIMS),
        output_size: int = 1,
        dropout: float = 0.05,
        quantile_spec: QuantileSpec | None = None,
        quantile_pinball_weight: float = 1.0,
        quantile_detach_trunk: bool = True,
        distribution: str | None = None,
    ) -> None:
        super().__init__()
        if not cells:
            raise ValueError("MultiTaskFELNet needs at least one cell")
        if distribution not in (None, "gamma"):
            raise ValueError(f"unknown distribution {distribution!r}; expected None or 'gamma'")
        if distribution is not None and quantile_spec is not None:
            raise ValueError("set at most one of quantile_spec and distribution")
        self.input_size = input_size
        self.output_size = output_size
        self._dropout = dropout
        self._head_dims = tuple(head_dims)
        self.quantile_spec = quantile_spec
        # Distributional family: None -> point (MSE) net; "gamma" -> per-cell gamma location head +
        # one shared feature-conditioned dispersion head over a detached trunk (see model.gamma).
        self.distribution = distribution
        # Tilt of pinball vs mean-head MSE in the combined loss (read by train.losses); point mode
        # ignores it.
        self.quantile_pinball_weight = quantile_pinball_weight
        # Decouple the distributional layer from the point path: when True the quantile heads train
        # on a DETACHED trunk, so pinball gradients never reach the shared trunk. The trunk + mean
        # head then train on MSE exactly as in point mode (the point/deliverable path is protected
        # bit-for-bit and can't be dragged to a constant by the quantile loss), and the quantile
        # heads are a pure add-on over the mean-optimal features. False = old shared-trunk coupling.
        self.quantile_detach_trunk = quantile_detach_trunk
        self.trunk, self._trunk_out = _mlp(input_size, trunk_dims, dropout)
        self.heads = nn.ModuleDict()
        # Quantile heads (parallel to the mean heads over the shared trunk); empty in point mode.
        self.quantile_heads = nn.ModuleDict()
        # Gamma mode: per-cell location head (mu) parallel to the mean head; ONE shared dispersion
        # head (phi, feature-conditioned across cells). Shared on purpose: it pools data across cells
        # to fit phi, which the rare xleap cell (few windows) needs -- per-cell phi starves it and
        # regresses warm-start convergence. Empty / None outside gamma mode.
        self.gamma_loc_heads = nn.ModuleDict()
        self.dispersion_head: nn.Module | None = None
        if distribution == "gamma":
            # No final activation: raw_to_gamma_params applies softplus so phi > 0 by construction.
            self.dispersion_head, _ = _mlp(self._trunk_out, self._head_dims, self._dropout, out=1)
        self._cells: dict[str, Cell] = {}
        for cell in cells:
            self.add_head(cell)

    def add_head(self, cell: Cell) -> None:
        """Add a head for ``cell`` (no-op if it already exists)."""
        name = _head_name(cell)
        if name in self.heads:
            return
        head, _ = _mlp(
            self._trunk_out,
            self._head_dims,
            self._dropout,
            out=self.output_size,
            final=nn.Softplus(),
        )
        self.heads[name] = head
        if self.quantile_spec is not None:
            # No final activation: raw_to_quantiles applies Softplus + cumulative increments so the
            # vector is monotone and non-negative by construction.
            qhead, _ = _mlp(
                self._trunk_out, self._head_dims, self._dropout, out=self.quantile_spec.k
            )
            self.quantile_heads[name] = qhead
        if self.distribution == "gamma":
            # Per-cell gamma location head. NO final activation: raw_to_gamma_params applies the single
            # softplus that makes mu > 0 (matching the dispersion head). A Softplus final here would
            # DOUBLE-softplus mu -> floored at ~softplus(0)=0.69 in scaled units, unable to represent
            # small means (the median target is ~0.13) -- a real fit-killing bug. Keeping it raw also
            # makes the mean-head graft exact: both reduce to softplus(linear) over the same features.
            loc, _ = _mlp(self._trunk_out, self._head_dims, self._dropout, out=self.output_size)
            self.gamma_loc_heads[name] = loc
        self._cells[name] = cell

    def freeze_trunk(self, frozen: bool = True) -> None:
        """Freeze (or unfreeze) the shared trunk for head-only fine-tuning."""
        for param in self.trunk.parameters():
            param.requires_grad = not frozen

    def freeze_gamma_loc(self, cell: Cell | str, frozen: bool = True) -> None:
        """Freeze (or unfreeze) ``cell``'s gamma-location (mu) head. Gamma mode; no-op otherwise.

        During streaming the mu head is pinned to the stable MSE mean head: it is frozen here so the
        NLL retrain fits ONLY the dispersion, then re-grafted from the mean head after the retrain --
        so mu tracks the (MSE-adapted) point predictor and can never run away from it (the source of
        the catastrophic rare-cell CRPS blowup).
        """
        name = _head_name(cell)
        if name in self.gamma_loc_heads:
            for p in self.gamma_loc_heads[name].parameters():
                p.requires_grad = not frozen

    @property
    def cells(self) -> tuple[Cell, ...]:
        """The cells this net has heads for, in insertion order."""
        return tuple(self._cells.values())

    def forward(self, x: torch.Tensor, cell: Cell | str) -> torch.Tensor:
        """Predict intensity for batch ``x`` through ``cell``'s (mean) head."""
        name = _head_name(cell)
        if name not in self.heads:
            raise KeyError(f"no head for cell {name!r}; known: {list(self.heads)}")
        return self.heads[name](self.trunk(x))

    def forward_quantiles(self, x: torch.Tensor, cell: Cell | str) -> torch.Tensor:
        """Predict the monotone quantile vector ``[B, K]`` for ``x`` through ``cell``'s quantile head.

        Only valid in distributional mode (``quantile_spec`` set). The columns follow
        ``quantile_spec.levels`` order; column ``quantile_spec.median_index`` is the p50 point estimate.
        """
        if self.quantile_spec is None:
            raise RuntimeError("forward_quantiles requires a quantile_spec (point-mode net)")
        name = _head_name(cell)
        if name not in self.quantile_heads:
            raise KeyError(
                f"no quantile head for cell {name!r}; known: {list(self.quantile_heads)}"
            )
        feats = self.trunk(x)
        if self.quantile_detach_trunk:
            # Pinball gradients stop here: the trunk is shaped only by the mean head's MSE.
            feats = feats.detach()
        return raw_to_quantiles(self.quantile_heads[name](feats))

    def forward_gamma(self, x: torch.Tensor, cell: Cell | str) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the gamma ``(mu, phi)`` for ``x`` through ``cell``'s location + the shared dispersion.

        Only valid in gamma mode (``distribution == "gamma"``). ``mu`` ``[B, 1]`` is the mean (per-cell
        location head), ``phi`` ``[B, 1]`` the relative dispersion (one shared, feature-conditioned
        head). The gamma heads train over a DETACHED trunk, so the NLL never reshapes the trunk or the
        MSE mean head -- the point/deliverable path stays exactly as in point mode.
        """
        if self.distribution != "gamma":
            raise RuntimeError("forward_gamma requires distribution='gamma' (not a gamma net)")
        name = _head_name(cell)
        if name not in self.gamma_loc_heads:
            raise KeyError(
                f"no gamma location head for cell {name!r}; known: {list(self.gamma_loc_heads)}"
            )
        assert self.dispersion_head is not None  # built whenever distribution == "gamma"
        feats = self.trunk(x).detach()
        raw_mu = self.gamma_loc_heads[name](feats)
        raw_phi = self.dispersion_head(feats)
        return raw_to_gamma_params(raw_mu, raw_phi)

    def dispersion_param_names(self) -> set[str]:
        """Parameter names of the shared dispersion head -- EWC must NOT anchor these (§ EWC).

        Post-drift uncertainty should inflate-then-shrink, the opposite of an anchor; the location
        head is anchored instead. Empty outside gamma mode.
        """
        if self.dispersion_head is None:
            return set()
        return {f"dispersion_head.{n}" for n, _ in self.dispersion_head.named_parameters()}

    def distributional_parameters(self) -> list[torch.nn.Parameter]:
        """Parameters of the distributional heads ONLY -- quantile heads, gamma-location heads, and
        the shared dispersion head. Empty in point mode.

        Remark 3.1 (isolation): the runaway-guard gradient clip must be applied to THIS group alone.
        A single ``clip_grad_norm_`` over trunk + mean head + distributional heads couples the point
        path to the distributional gradient -- a large NLL/pinball gradient then scales the mean
        head's (and, at warm-start, the trunk's) MSE gradient down with it, damaging the deliverable.
        Clipping this group by its own norm leaves the mean head + trunk exactly as in point mode.
        """
        params: list[torch.nn.Parameter] = []
        for head in self.quantile_heads.values():
            params.extend(head.parameters())
        for head in self.gamma_loc_heads.values():
            params.extend(head.parameters())
        if self.dispersion_head is not None:
            params.extend(self.dispersion_head.parameters())
        return params

    def graft_mean_into_gamma_loc(self, cell: Cell | str) -> None:
        """Initialize ``cell``'s gamma-location head from its converged MSE mean head (gamma mode).

        The gamma NLL's mu-score is unbiased for the *conditional mean* -- the same estimand the MSE
        mean head targets -- so MSE-optimal weights are a near-optimal (not merely warm) init for the
        gamma-mu head. Grafting lets the NLL warm-start spend its budget on DISPERSION instead of
        relearning the mean from random init through the slower NLL gradients (which is what made the
        pooled blind head fail its convergence gate).

        The copy is sound only because both heads share the SAME input (the detached trunk features),
        the SAME architecture + Softplus output, and the SAME target scaler (scale-only in gamma mode).
        This hard-asserts identical parameter names + shapes and fails loudly otherwise -- a future
        architecture divergence must never silently embed a shape mismatch. The scaler-kind precondition
        is asserted at the call site (which holds the target scaler).
        """
        if self.distribution != "gamma":
            raise RuntimeError("graft_mean_into_gamma_loc requires distribution='gamma'")
        name = _head_name(cell)
        if name not in self.heads or name not in self.gamma_loc_heads:
            raise KeyError(f"graft: no mean/gamma-loc head pair for cell {name!r}")
        mean_sd = self.heads[name].state_dict()
        gamma_sd = self.gamma_loc_heads[name].state_dict()
        if mean_sd.keys() != gamma_sd.keys():
            raise RuntimeError(
                f"graft: parameter-name mismatch for {name}: {list(mean_sd)} vs {list(gamma_sd)}"
            )
        for k in mean_sd:
            if mean_sd[k].shape != gamma_sd[k].shape:
                raise RuntimeError(
                    f"graft: shape mismatch {name}.{k}: "
                    f"{tuple(mean_sd[k].shape)} vs {tuple(gamma_sd[k].shape)}"
                )
        self.gamma_loc_heads[name].load_state_dict({k: v.clone() for k, v in mean_sd.items()})
