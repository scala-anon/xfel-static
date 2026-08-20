"""Pydantic configuration schema -- the single source of truth for a pipeline run.

Adapted from lume-continual-learning; the fork's deployment/workflow/monitor
orchestration is intentionally dropped.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from xfel.core import paths as _paths
from xfel.core.beamlines import HXR
from xfel.core.defaults import DEFAULT_DELIVERY_FLOOR, DEFAULT_HEAD_DIMS, DEFAULT_TRUNK_DIMS

__all__ = [
    "PathsConfig",
    "FilterBounds",
    "PVGroupConfig",
    "OutputPVConfig",
    "DataConfig",
    "ModelConfig",
    "TrainingConfig",
    "EvaluationConfig",
    "TrackingConfig",
    "FullConfig",
]


# --- Paths -------------------------------------------------------------------
class PathsConfig(BaseModel):
    """Where the external (unpackaged) data tree lives; unset fields resolve under ``data_root``."""

    data_root: Optional[Path] = None
    calendar_dir: Optional[Path] = None
    census_out: Optional[Path] = None
    census_dataset_dir: Optional[Path] = None

    @model_validator(mode="after")
    def _resolve(self) -> "PathsConfig":
        if self.data_root is None:
            self.data_root = _paths.data_root()
        # Sub-paths derive from the resolved (possibly overridden) root via the core.paths
        # helpers, so the layout's suffixes live in exactly one place.
        if self.calendar_dir is None:
            self.calendar_dir = _paths.calendar_dir_under(self.data_root)
        if self.census_out is None:
            self.census_out = _paths.census_out_under(self.data_root)
        if self.census_dataset_dir is None:
            self.census_dataset_dir = _paths.census_dataset_dir()
        return self


# --- Data --------------------------------------------------------------------
class FilterBounds(BaseModel):
    """Physics-based filter bounds for a single column."""

    column: str
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    description: str = ""


class PVGroupConfig(BaseModel):
    """A group of input PVs (quadrupoles, correctors, ...)."""

    name: str
    pvs: list[str] = Field(default_factory=list)
    csv_file: Optional[str] = None
    csv_column: Optional[str] = "device_name"
    suffix: Optional[str] = None


class OutputPVConfig(BaseModel):
    """A target/filter-only PV: ``pv`` fetched, renamed to ``name`` after fetch."""

    pv: str
    name: Optional[str] = None
    filter_only: bool = False


# Earliest trustworthy archiver date. The beamline was reconstructed in 2019 and PVs
# were renamed, so pre-2020 data is partially corrupted (name reused, device/units changed).
MIN_PULL_DATE = "2020-01-01"


class DataConfig(BaseModel):
    """Data source, fetching, filtering, and preprocessing configuration."""

    source: Literal["archiver", "pickle"] = "pickle"
    pickle_dir: Optional[str] = None
    pickle_pattern: str = "hxr_archiver_*.pkl"

    start_date: Optional[str] = None
    end_date: Optional[str] = None
    lookback_weeks: int = 4

    @field_validator("start_date", "end_date", mode="before")
    @classmethod
    def _coerce_dates(cls, v: Any) -> Optional[str]:
        """YAML turns unquoted ``2026-01-01`` into a date; keep it a string."""
        if v is None:
            return None
        if isinstance(v, (date, datetime)):
            return v.isoformat()
        return str(v)

    archiver_timeout: int = 5000
    timezone: str = "US/Pacific"

    pv_groups: list[PVGroupConfig] = Field(default_factory=list)
    # Default target = the HXR gas detector, read from the ``Beamline`` registry (SSOT).
    output_pvs: list[OutputPVConfig] = Field(
        default_factory=lambda: [OutputPVConfig(pv=HXR.target_pv)]
    )
    additional_pvs: list[OutputPVConfig] = Field(default_factory=list)

    @field_validator("output_pvs", "additional_pvs", mode="before")
    @classmethod
    def _normalize_pv_list(cls, v: Any) -> list:
        """Accept plain PV strings or ``{pv, name}`` dicts interchangeably."""
        result = []
        for item in v:
            result.append({"pv": item, "name": None} if isinstance(item, str) else item)
        return result

    delivery_floor: float = DEFAULT_DELIVERY_FLOOR  # mJ threshold: a row counts as lasing above it
    # Fix the machine tag to the corpus identity (the cells' shared machine) at label time, so the
    # calendar supplies MODE only and can never veto rows via a mis-tagged/absent machine (A4). A
    # single-line pull is one machine by construction; the calendar's NC/SC prefix is unreliable
    # (2026 SXR shifts are 100% NC-tagged though physically SC) and gaps leave rows "unknown", both
    # of which select_cell_rows silently drops. Off by default -> legacy v1 calendar-derived tag.
    pin_machine: bool = False
    use_taper: bool = False
    # Gamma mode only: the scale-only target divisor is this percentile of the train block (100 = max).
    # A pinned high percentile (p99) is robust to a single extreme shot that would otherwise set the
    # divisor and cram the bulk of the distribution into a narrow scaled range; the gamma likelihood is
    # scale-invariant (Prop 3.2) so the fit is unaffected, this only improves conditioning. Physical-
    # unit reporting/criteria are divisor-invariant, so the choice does not move any registered constant.
    gamma_scale_percentile: float = 99.0
    use_mode_pv: bool = False  # reconstruct delivered mode from the undulator mode PVs
    # Re-pulled MPS device-PV frame (scripts/data/repull_mode_pvs.py) to inject before labelling.
    # None -> no injection; use_mode_pv then stays a no-op unless the mbbi is already present.
    mode_pv_pickle: Optional[str] = None
    mode_pv_tolerance: str = "15min"  # max backward-fill gap when injecting the device PVs

    filter_bounds: list[FilterBounds] = Field(default_factory=list)
    exclusion_windows: list[tuple[str, str]] = Field(default_factory=list)
    validation_windows: list[tuple[str, str]] = Field(default_factory=list)

    low_variance_percentile_threshold: float = 0.01
    low_variance_absolute_threshold: float = 1e-6
    outlier_iqr_multiplier: float = 3.0
    subsample_step: int = 1

    # --- Target censoring controls (2026-08-09 audit addendum) -------------------------------
    # Tukey fences are computed on the FULL frame (train+holdout) before the split, and the
    # default clip list includes the TARGET -> every y_true is winsorized at Q75+3*IQR of the
    # union (0.859267 mJ on the SXR v2 corpus: 24.15% of the sase holdout, 40.1% post-shutdown,
    # 0% in era 0). A level-tracker earns exact zero error on censored rows, which inflates
    # precisely the arms under comparison. Both knobs default to the historical behaviour so the
    # golden test stays byte-identical; a rerun opts in explicitly.
    #
    # clip_targets=False excludes output_cols from the Tukey clip. target_validity_cap sets a
    # FIXED ABSOLUTE upper bound instead, applied identically to train and holdout.
    # WARNING: never substitute a quantile fit on a block. The train block is pre-shutdown, so
    # train-only p99.9 = 3.11 mJ and drops 9.3% of the sase holdout -- the restart regime is
    # out-of-range of the fit block BY CONSTRUCTION, so any block-fit fence censors the restart.
    # That is the original bug in a new costume.
    clip_targets: bool = True
    target_validity_cap: Optional[float] = None
    # U1 (2026-08-09 audit): feature SELECTION is fit on the combined frame too, so *which columns
    # exist* is informed by holdout data -- same leakage family as the target clip. True fits
    # detect_low_variability_pvs on the earliest (1 - test_fraction) block only (the same block the
    # scalers fit on). Defaults to the historical combined fit so the golden test stays pinned; a
    # rerun opts in explicitly. Measured on a regime-shifted synthetic frame, the combined fit both
    # leaks columns IN (holdout-era movement rescues a near-static PV) and pushes columns OUT
    # (holdout range inflation drops the relative IQR below threshold).
    # 2026-08-18 (static conversion): flipped False -> True. CLAUDE.md invariant 2 states
    # "Never fit on holdout. Selection, scalers, and Tukey fences fit on the train block", so the
    # historical combined fit was a violation, not a choice -- it existed only to keep a superseded
    # continual-learning experiment's numbers reproducible, and that experiment no longer lives in
    # this repo. Verified free: with all three knobs True the golden ablation RMSEs are byte-
    # identical (the fences move on all 7 columns but bind nothing on the fixture, 0 clipped either
    # way), so this required no rebaseline. On real data with genuine outliers it WILL change which
    # rows are clipped -- that is the point.
    fit_selection_on_train: bool = True
    # U2 (2026-08-09 audit): the input Tukey fences are fit on the combined frame too. True fits
    # them on the earliest (1 - test_fraction) block only and applies them frame-wide -- fences
    # still CLIP (never drop), so no new censoring mechanism is introduced. Same default-off
    # discipline as the knobs above. NOTE: train-only TUKEY fences on INPUTS are sanctioned; a
    # train-only QUANTILE cap on the TARGET is not (train-only p99.9 = 3.11 mJ drops 9.3% of the
    # sase holdout -- the restart regime is out of the fit block's range by construction).
    # 2026-08-18 (static conversion): flipped False -> True with fit_selection_on_train; see above.
    fit_fences_on_train: bool = True
    # Multi-cell residual of the same family (2026-08-09 audit follow-up). prep fits on the UNION
    # frame but splits PER CELL by each cell's own row count, so those boundaries diverge whenever
    # cells deliver at different densities and a SPARSE cell's holdout lands inside the shared fit
    # block. On the SXR corpus that is the whole of xleap era 0 -- the uncensored slice the one
    # surviving positive claim rests on (sase train + xleap train = 1,306,407 rows against a union
    # cut at ~1,306,645, so the block runs to ~2025-12-04 while xleap's holdout starts ~2025-10-30).
    # True takes the EARLIEST cell's holdout start as the boundary for every fitted statistic --
    # feature selection, Tukey fences AND both scalers. Strictly conservative: it can only shrink
    # the fit block.
    # 2026-08-18 (static conversion): flipped False -> True with the two knobs above; see above.
    cell_safe_fit_block: bool = True

    # --- Curation retention (2026-08-11): can the models see the machine CONFIGURATION? ------
    # Curation drops 42 of 280 candidate features on the SXR v2 corpus, and every one of them goes
    # by the RELATIVE-IQR rule, not the constant rule: 37 quadrupoles, 2 accelerating structures,
    # 2 correctors and the beam-momentum PV BEND:DMPS:400:BACT, all with IQR/range ~= 0.0000. That
    # is the signature of a quantity that is constant WITHIN a machine configuration and steps
    # BETWEEN configurations -- exactly the state that identifies Cu vs SC, and the corpus runs
    # Cu -> SC -> Cu. If the models cannot see it, that one fact would explain the inert mode flag,
    # the cross-shutdown failure and sase's in-era null together. These knobs make it testable.
    # All four default to the historical behaviour so the golden test stays byte-identical.
    #
    # retain_configuration_features keeps columns flagged ONLY by the relative-IQR rule and still
    # drops genuinely constant ones -- the rule-level version of the experiment, needing no name
    # list. curation_exempt names exact columns to keep regardless of either rule (the escape hatch,
    # and the way to test ONE column such as the momentum PV on its own).
    retain_configuration_features: bool = False
    curation_exempt: list[str] = Field(default_factory=list)
    # add_machine_indicator appends a DERIVED binary configuration feature (1.0 where final-beam
    # momentum exceeds the superconducting linac's ceiling, i.e. provably copper; 0.0 otherwise;
    # NaN where momentum is missing) and exempts it from curation -- it is near-constant by
    # construction and the relative-IQR rule would drop it immediately. This is the FAIRER arm: the
    # holdout's copper momenta (8-10 GeV) sit outside the training block's range (the 2022 copper
    # rows run 4-6.2 GeV), so no tree can extrapolate on the raw column, while a binary flag is
    # in-range by construction and costs one dimension instead of 42.
    add_machine_indicator: bool = False
    # SSOT is xfel.core.beamlines.SXR.momentum_pv; duplicated as a literal only because this module
    # is on the stdlib-only import path. A test pins the two together.
    machine_indicator_pv: str = "BEND:DMPS:400:BACT"

    save_pickle: bool = False
    pickle_output_dir: Optional[str] = None

    # Split is time-based (xfel.preprocess.split); random_seed shuffles the train block, NOT the split.
    test_fraction: float = 0.2
    # Fraction of the TRAIN block held out chronologically as VALIDATION. 0.0 (default) = the
    # historical two-way train/test split, byte-identical to before this field existed.
    #
    # Set it whenever a hyperparameter -- above all the epoch count -- will be chosen by looking at
    # a curve. Choosing an epoch off the TEST curve is selection on the test set, and the number
    # you then quote is optimistically biased: you picked the point that happened to look best on
    # the block you are reporting. That is the same family of error as fitting fences on the
    # holdout (invariant 2); selection counts as fitting.
    #
    # The cut is chronological and taken from the END of the train block, so validation sits
    # between train and test in time and the scaler is fit on train-proper only.
    val_fraction: float = 0.0
    split_embargo: str = "0s"
    random_seed: int = 39
    kfolds: int = 5

    @model_validator(mode="after")
    def _resolve_date_range(self) -> "DataConfig":
        """Fill start_date from lookback_weeks when fetching from the archiver.

        Rejects any window reaching before ``MIN_PULL_DATE``: the beamline was
        physically reconstructed in 2019 and many PVs were renamed, so pre-2020
        archiver data is partially corrupted (same PV name, different device/units).
        """
        if self.source == "archiver":
            if self.end_date is None:
                self.end_date = datetime.now().strftime("%Y-%m-%d")
            if self.start_date is None:
                end = datetime.fromisoformat(self.end_date)
                self.start_date = (end - timedelta(weeks=self.lookback_weeks)).strftime("%Y-%m-%d")
        if self.start_date is not None and self.start_date < MIN_PULL_DATE:
            raise ValueError(
                f"start_date {self.start_date!r} predates MIN_PULL_DATE {MIN_PULL_DATE!r}: "
                "pre-2020 archiver data is corrupted by the 2019 beamline rebuild / PV renames. "
                "Pull from 2020-01-01 or later."
            )
        return self


# --- Model -------------------------------------------------------------------
class ModelConfig(BaseModel):
    """Surrogate architecture: shared trunk (``trunk_dims``) + one Softplus head (``head_dims``)."""

    name: str = "multitask_fel_net"
    output_size: int = 1
    trunk_dims: list[int] = Field(default_factory=lambda: list(DEFAULT_TRUNK_DIMS))
    head_dims: list[int] = Field(default_factory=lambda: list(DEFAULT_HEAD_DIMS))
    dropout: float = 0.05
    activation: str = "elu"
    output_activation: Literal["softplus", "none"] = "softplus"
    # Distributional mode: name of a quantile grid in xfel.model.quantile.GRIDS ("decile" /
    # "tail_weighted"). None -> point (MSE) surrogate. When set, each cell gets a pinball-trained
    # quantile head ALONGSIDE the mean head (C8/C12); the warm-start gate switches to pinball-skill.
    quantile_grid: Optional[str] = None
    # Distributional-mode ONLY tilt of pinball vs the mean-head MSE in the combined training loss.
    # The two terms live on different scales (MSE ~ error^2, pinball ~ tau*|error|); the loss rescales
    # pinball to MSE's magnitude each batch, then multiplies by this weight. 1.0 = equal contribution;
    # >1 favours calibration (wider, better-covered bands) over the mean fit. No effect in point mode
    # (quantile_grid None) -> golden untouched.
    quantile_pinball_weight: float = 1.0
    # Decouple the quantile heads from the shared trunk (train them on a detached trunk output). When
    # True (default) pinball gradients never reach the trunk, so the trunk + mean head train on MSE
    # exactly as in point mode -- the point/deliverable path is protected and can't be dragged to a
    # constant by the quantile loss, while the quantile heads are a pure add-on. False = old coupling
    # (mean and quantile heads share the trunk and tug against each other on a skewed target).
    quantile_detach_trunk: bool = True
    # Distributional family for the predictive head (the converged design). None -> point (MSE)
    # surrogate (golden path, byte-identical). "gamma" -> each cell gets a gamma NLL head emitting
    # (mean, dispersion): a per-cell location head + ONE shared, feature-conditioned dispersion head,
    # over a DETACHED trunk (the MSE mean head stays the point predictor). Orthogonal to
    # quantile_grid (the legacy pinball path); at most one may be set. In gamma mode the target is
    # normalized SCALE-ONLY (support anchored at 0, gamma-closed) instead of min-max.
    distribution: Optional[Literal["gamma"]] = None

    @model_validator(mode="after")
    def _one_distributional_mode(self) -> "ModelConfig":
        if self.quantile_grid is not None and self.distribution is not None:
            raise ValueError(
                "set at most one of model.quantile_grid (legacy pinball) and model.distribution "
                f"(gamma); got quantile_grid={self.quantile_grid!r}, distribution={self.distribution!r}"
            )
        return self

    pretrained_path: Optional[str] = None
    input_scaler_path: Optional[str] = None
    output_scaler_path: Optional[str] = None

    checkpoint_dir: Optional[str] = None
    max_checkpoints: int = 5
    save_every_n_epochs: int = 30


# --- Training ----------------------------------------------------------------
class TrainingConfig(BaseModel):
    """Training-loop hyperparameters."""

    mode: Literal["retrain", "continual"] = "retrain"
    epochs: int = 50
    batch_size: int = 512
    learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    num_workers: int = 0
    optimizer: str = "adam"
    scheduler: str = "reduce_lr_on_plateau"
    scheduler_factor: float = 0.8
    scheduler_patience: int = 4
    loss_function: str = "mse"
    device: str = "auto"
    seed: int = 42
    # Freeze the shared trunk when fine-tuning a new cell's head (train XLEAP-SXR, transfer to HXR).
    freeze_trunk: bool = False
    # Max grad-norm for the quantile/gamma head+trunk update, applied ONLY in distributional mode
    # (the net carries a quantile_spec or a gamma distribution head) via ``train_cell(grad_clip_norm=)``.
    # The cumsum(softplus) quantile parameterization (and the gamma dispersion head) can otherwise run
    # away; clipping the gradient keeps it bounded. Point mode (golden / v1) never clips -> byte-identical.
    quantile_grad_clip: float = 1.0


# --- Evaluation ----------------------------------------------------------------
class EvaluationConfig(BaseModel):
    """Evaluation-stage settings shared across static training/ablation runs."""

    # GBT yardstick (gamma mode): compute the feature-aware rolling-GBT CRPS-skill baseline. Default
    # False -- it is model-INDEPENDENT (a function of the fixed holdout only), so a run can enable it
    # to get the yardstick inline. Needs the [baselines] extra (else a LOUD null). See
    # :mod:`xfel.evaluate.gbt_baseline` and the ``gbt`` parameter of
    # :func:`xfel.evaluate.metrics.gamma_cell_metrics`.
    gbt_yardstick: bool = False


# --- Tracking ----------------------------------------------------------------
class TrackingConfig(BaseModel):
    """MLflow experiment tracking / model registry."""

    enabled: bool = False
    tracking_uri: str = "https://ard-mlflow.slac.stanford.edu/"
    experiment_name: str = "xfel-mode-aware"
    model_name: str = "lcls-fel-surrogate"
    run_name: Optional[str] = None
    log_model: bool = True
    register_model: bool = False


# --- Root --------------------------------------------------------------------
class FullConfig(BaseModel):
    """Root config combining every stage's sub-config."""

    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
