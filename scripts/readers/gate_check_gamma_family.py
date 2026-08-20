#!/usr/bin/env python
"""STEP 0 gate check: does the CONDITIONAL per-cell target distribution favour gamma?

The converged gamma-NLL design ([[gamma-nll-convergence]]) rests on ONE claim that decides the
head parameterization: window-normalized (conditional, physical units) BOTH cells are gamma at
every window length -- xleap's *marginal* lognormality was drift-induced. This script confirms or
refutes that on the recorded holdout, on as many seeds as are present, BEFORE any head is built.

Method (heteroscedastic-PIT / standardized-residual estimator):
  1. Order the holdout by time.
  2. Estimate a slowly-varying per-cell scale m(t) = rolling median of y over a window W (removes
     the drift the detector chases; leaves the *conditional* spread). Several W -> a sensitivity
     bracket, not a single window bin.
  3. Standardized residual r = y / m(t) (multiplicative: gamma with drifting SCALE and fixed SHAPE
     M has y/E[y] ~ Gamma(M, 1/M), a scale-family so the ratio is the natural standardization).
  4. Fit candidate positive families to r by MLE (loc pinned at 0): gamma, lognormal, weibull,
     inverse-gaussian. Rank by AIC and by the KS distance of each family's PIT to Uniform(0,1)
     (the "heteroscedastic-PIT" reading: right family => flat PIT).
  5. Estimate the gamma shape M (MLE `a`) with a bracket over {window length} x {winsorize on/off}.
     Report method-of-moments 1/CV^2 alongside MLE (they disagree when within-window drift leaks;
     that gap is a bracket, not a contradiction -- see the design note).
  6. Operating-point dependence: bin residuals by m(t) quantile, fit M per bin, report the trend
     (shape physically -> exponential/M->1 near the lasing threshold, narrower toward saturation).

PASS to proceed to the gamma head: BOTH cells favour gamma (AIC winner or within a small margin)
on >= 2 seeds. Otherwise STOP -- the head parameterization changes.

Caveat (reported, not silently assumed): the recorded npz target is on the pinned [0,1] min-max
scale. Min-max is affine; gamma/lognormal SHAPE is scale-invariant and the additive shift is
negligible here (observed min ~ 8e-5 ~ 0), so family/shape determination is valid on this scale.
Fitting the eventual NLL likelihood still happens in physical/log units (STEP 2), not here.

Run locally under .venv (read-only over plots/*.npz):
    .venv/bin/python scripts/readers/gate_check_gamma_family.py \
        --seeds-dir plots/continual_sxr_v2_qdecile_seeds
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

CELLS = ("sase_SXR_SC", "xleap_SXR_SC")
# Robustness variants of the operating-point sequence; mode-aware is the primary read.
REGIMES = ("mode-aware", "frozen", "mode-blind")
# 5 s cadence (sub=5): 60/120/240/480 samples ~= 5/10/20/40 min slowly-varying scales.
WINDOWS = (60, 120, 240, 480)
FAMILIES = ("gamma", "lognorm", "weibull_min", "invgauss")
# Gamma is declared the winner if it is the AIC minimum, or within this margin of it (a lognormal
# a hair below gamma on a 100k-sample fit is not a family change).
AIC_MARGIN = 4.0


@dataclass
class FamilyFit:
    name: str
    loglik: float
    aic: float
    pit_ks: float  # KS distance of this family's PIT to Uniform(0,1)
    params: tuple[float, ...]


@dataclass
class CellVerdict:
    cell: str
    n: int
    winner: str
    gamma_is_ok: bool
    fits: dict[str, FamilyFit]
    m_mle: float
    m_mom: float
    m_bracket: tuple[float, float]
    op_trend: list[float] = field(default_factory=list)  # per-intensity-bin gamma shape
    win_family: dict[int, str] = field(default_factory=dict)  # AIC winner per window length
    # Per-intensity-bin family verdict (the test a FEATURE-CONDITIONED gamma head actually needs):
    # list of (winner, dAIC(gamma - lognorm)) per operating-point bin.
    bin_family: list[tuple[str, float]] = field(default_factory=list)

    @property
    def gamma_ok_binned(self) -> bool:
        """Conditional verdict: gamma wins (dAIC <= margin) in a MAJORITY of populated bins.

        This is the gate that matters -- a feature-conditioned gamma head is asked to match the
        WITHIN-operating-point family, not the pooled residual (which a varying-shape gamma mixture
        makes look lognormal). The lowest bin sits near the lasing threshold where gamma -> M~1
        (exponential), a gamma special case, so a lognormal vote there is not disqualifying.
        """
        if not self.bin_family:
            return False
        n_gamma = sum(1 for fam, d in self.bin_family if d <= AIC_MARGIN)
        return n_gamma > len(self.bin_family) / 2


def _rolling_scale(y: np.ndarray, window: int) -> np.ndarray:
    """Slowly-varying scale m(t): centered rolling median, min_periods=1 so the ends stay defined."""
    s = pd.Series(y)
    return (
        s.rolling(window=window, center=True, min_periods=max(2, window // 4)).median().to_numpy()
    )


def _fit_family(name: str, r: np.ndarray) -> FamilyFit:
    dist = getattr(stats, name)
    # loc pinned at 0: all candidates are strictly-positive support anchored at the origin, matching
    # a pulse-intensity target. Free loc would let lognormal cheat a shift the physics forbids.
    params = dist.fit(r, floc=0.0)
    loglik = float(np.sum(dist.logpdf(r, *params)))
    k = len([p for p in params if p != 0.0])  # non-fixed parameters
    aic = 2 * k - 2 * loglik
    pit = dist.cdf(r, *params)
    pit_ks = float(stats.kstest(pit, "uniform").statistic)
    return FamilyFit(name=name, loglik=loglik, aic=aic, pit_ks=pit_ks, params=tuple(params))


def _gamma_shape_mle(r: np.ndarray) -> float:
    a, _, _ = stats.gamma.fit(r, floc=0.0)
    return float(a)


def _gamma_shape_mom(r: np.ndarray) -> float:
    """Method-of-moments gamma shape 1/CV^2 = mean^2 / var (drift-sensitive; reported as a bracket)."""
    m, v = float(np.mean(r)), float(np.var(r))
    return m * m / v if v > 0 else float("nan")


def _winsorize(r: np.ndarray, lo: float = 0.5, hi: float = 99.5) -> np.ndarray:
    a, b = np.percentile(r, [lo, hi])
    return np.clip(r, a, b)


def _residuals(y: np.ndarray, window: int) -> np.ndarray:
    m = _rolling_scale(y, window)
    r = y / m
    r = r[np.isfinite(r) & (r > 0)]
    return r


def analyze_cell(npz_path: str, window: int) -> CellVerdict:
    d = np.load(npz_path)
    order = np.argsort(d["ts_ns"])
    y = np.asarray(d["y_true"], dtype=float)[order]
    y = np.clip(y, 1e-9, None)  # guard the affine-scaled min against exact-zero log/ratio issues

    r = _residuals(y, window)
    fits = {name: _fit_family(name, r) for name in FAMILIES}
    best = min(fits.values(), key=lambda f: f.aic)
    gamma_aic = fits["gamma"].aic
    gamma_ok = gamma_aic <= best.aic + AIC_MARGIN

    # M bracket over {window} x {winsorize}.
    m_vals: list[float] = []
    for w in WINDOWS:
        rw = _residuals(y, w)
        m_vals.append(_gamma_shape_mle(rw))
        m_vals.append(_gamma_shape_mle(_winsorize(rw)))
    m_bracket = (float(np.min(m_vals)), float(np.max(m_vals)))

    # Operating-point dependence: bin residuals by the local scale m(t), fit M per bin.
    m_series = _rolling_scale(y, window)
    ok = np.isfinite(m_series) & (m_series > 0)
    r_full = (y / m_series)[ok]
    scale_full = m_series[ok]
    r_full = r_full[np.isfinite(r_full) & (r_full > 0)]
    scale_full = scale_full[: r_full.size]
    op_trend: list[float] = []
    bin_family: list[tuple[str, float]] = []
    edges = np.quantile(scale_full, np.linspace(0, 1, 6))
    for i in range(5):
        sel = (scale_full >= edges[i]) & (scale_full <= edges[i + 1])
        if sel.sum() > 500:
            rb = r_full[sel]
            op_trend.append(_gamma_shape_mle(rb))
            # Within a narrow operating-point band the residual is ~single-shape: THIS is the family
            # the feature-conditioned gamma head must match (pooling mixes shapes -> false lognormal).
            g, ln = _fit_family("gamma", rb), _fit_family("lognorm", rb)
            bin_family.append(("gamma" if g.aic <= ln.aic else "lognorm", g.aic - ln.aic))

    # Family winner AS A FUNCTION OF WINDOW LENGTH -- the direct test of the design memo's
    # "gamma at EVERY window length" claim and the control for within-window drift (short window
    # = less residual drift; if xleap only looks lognormal at long windows, it is a drift artifact).
    win_family: dict[int, str] = {}
    for w in WINDOWS:
        rw = _residuals(y, w)
        fw = {name: _fit_family(name, rw) for name in ("gamma", "lognorm")}
        win_family[w] = min(fw.values(), key=lambda f: f.aic).name

    return CellVerdict(
        cell=os.path.basename(npz_path),
        n=int(r.size),
        winner=best.name,
        gamma_is_ok=gamma_ok,
        fits=fits,
        m_mle=_gamma_shape_mle(r),
        m_mom=_gamma_shape_mom(r),
        m_bracket=m_bracket,
        op_trend=op_trend,
        win_family=win_family,
        bin_family=bin_family,
    )


def _print_cell(seed: str, regime: str, v: CellVerdict) -> None:
    print(f"\n  [{seed} | {regime} | {v.cell}]  n={v.n}")
    ranked = sorted(v.fits.values(), key=lambda f: f.aic)
    base = ranked[0].aic
    for f in ranked:
        star = " <-- gamma" if f.name == "gamma" else ""
        print(
            f"    {f.name:12s} AIC={f.aic:14.1f}  dAIC={f.aic - base:9.2f}  "
            f"PIT-KS={f.pit_ks:.4f}{star}"
        )
    print(
        f"    winner={v.winner}  gamma_ok={v.gamma_is_ok}  "
        f"M(mle)={v.m_mle:.2f}  M(mom)={v.m_mom:.2f}  "
        f"M-bracket=[{v.m_bracket[0]:.2f},{v.m_bracket[1]:.2f}]"
    )
    if v.op_trend:
        trend = ", ".join(f"{m:.2f}" for m in v.op_trend)
        print(f"    M vs intensity bin (low->high): [{trend}]")
    if v.win_family:
        wf = ", ".join(f"W{w}:{fam}" for w, fam in v.win_family.items())
        print(f"    family winner vs window (pooled): [{wf}]")
    if v.bin_family:
        bf = ", ".join(f"{fam}(d{d:+.0f})" for fam, d in v.bin_family)
        n_g = sum(1 for fam, _ in v.bin_family if fam == "gamma")
        print(
            f"    family winner per intensity bin (low->high): [{bf}]  "
            f"gamma wins {n_g}/{len(v.bin_family)} bins -> CONDITIONAL gamma_ok={v.gamma_ok_binned}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds-dir", default="plots/continual_sxr_v2_qdecile_seeds")
    ap.add_argument(
        "--window", type=int, default=120, help="primary rolling-scale window (samples)"
    )
    ap.add_argument("--regime", default="mode-aware", choices=REGIMES + ("all",))
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    seed_dirs = sorted(glob.glob(os.path.join(args.seeds_dir, "seed_*")))
    if not seed_dirs:
        print(f"NO seed dirs under {args.seeds_dir}")
        return 2
    regimes = REGIMES if args.regime == "all" else (args.regime,)

    print(
        f"STEP 0 gate check over {len(seed_dirs)} seed dir(s): {[os.path.basename(s) for s in seed_dirs]}"
    )
    print(f"primary window={args.window}, regime(s)={regimes}, AIC margin={AIC_MARGIN}")

    # per (cell) -> list of (seed passed gamma?) using the primary regime only for the gate decision.
    gate: dict[str, list[bool]] = {c: [] for c in CELLS}
    report: dict = {"seeds": {}, "gate": {}}

    for sd in seed_dirs:
        seed = os.path.basename(sd)
        report["seeds"][seed] = {}
        for regime in regimes:
            for cell in CELLS:
                path = os.path.join(sd, f"{regime}__{cell}.npz")
                if not os.path.exists(path):
                    continue
                v = analyze_cell(path, args.window)
                _print_cell(seed, regime, v)
                report["seeds"][seed].setdefault(regime, {})[cell] = {
                    "n": v.n,
                    "winner_pooled": v.winner,
                    "gamma_ok_pooled": v.gamma_is_ok,
                    "gamma_ok_conditional": v.gamma_ok_binned,
                    "m_mle": v.m_mle,
                    "m_mom": v.m_mom,
                    "m_bracket": list(v.m_bracket),
                    "op_trend": v.op_trend,
                    "win_family": v.win_family,
                    "bin_family": [[fam, d] for fam, d in v.bin_family],
                    "aic": {n: f.aic for n, f in v.fits.items()},
                    "pit_ks": {n: f.pit_ks for n, f in v.fits.items()},
                }
                if regime == args.regime or (args.regime == "all" and regime == "mode-aware"):
                    gate[cell].append(v.gamma_ok_binned)

    print("\n" + "=" * 72)
    print("GATE SUMMARY (primary regime = mode-aware; verdict = CONDITIONAL per-bin gamma_ok)")
    n_seeds_needed = 2
    all_pass = True
    for cell in CELLS:
        votes = gate[cell]
        n_pass = sum(votes)
        cell_pass = len(votes) >= n_seeds_needed and n_pass == len(votes)
        all_pass &= cell_pass
        print(
            f"  {cell:14s} gamma_ok on {n_pass}/{len(votes)} seed(s)  "
            f"-> {'PASS' if cell_pass else 'INSUFFICIENT/FAIL'}"
        )
        report["gate"][cell] = {"n_pass": n_pass, "n_seeds": len(votes), "pass": cell_pass}

    n_seeds = len(seed_dirs)
    verdict = "PASS" if all_pass else ("BLOCKED-need-2nd-seed" if n_seeds < 2 else "FAIL")
    report["gate"]["verdict"] = verdict
    print("=" * 72)
    if n_seeds < 2:
        print(
            f"VERDICT: {verdict}\n"
            f"  Only {n_seeds} seed of the corrected quantile holdout is present locally.\n"
            f"  The >=2-seed gate CANNOT be satisfied until a 2nd seed is run on the cluster:\n"
            f"    sbatch --array=1 scripts/continual_sxr_v2_qdecile_seeds_array.sbatch\n"
            f"  then xsync pull and re-run this script."
        )
    else:
        print(f"VERDICT: {verdict}")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"wrote {args.json_out}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
