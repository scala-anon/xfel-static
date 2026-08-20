"""Read out P0-0a-i -- our network on the GBT's schedule -- and render the verdict figure.

⚠ C-6 IS WHY THIS FILE IS SHAPED THIS WAY. Three readers on the 2026-08-11 runs silently evaluated
something other than their job header's pre-stated text, and each one changed an emitted verdict.
A pre-stated reading is this project's defence against adjudicating after seeing the numbers, and a
reader that honours it only in appearance removes that defence while looking like it kept it.

So the reading lives HERE, once, as :data:`READING` -- copied verbatim from the sbatch header -- and
:func:`verdict` consumes those constants and nothing else. The reader PRINTS the reading text above
its own verdict, so the two can be compared by eye in the log without opening the sbatch. If you
change a threshold, change it in both places and say so in the ledger.

Usage:
    python scripts/readers/plot_walkforward_nn.py --dir plots/walkforward_nn
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# --- THE PRE-STATED READING, verbatim from scripts/probe_walkforward_nn.sbatch ------------------
D_CAD_CONFIRM = 1.0  # D_cad >= +1.0
D_CAD_REFUTE = 0.2  # D_cad <= +0.2
D_FRESH_CONFIRM = 0.05  # D_fresh >= +0.05
BLOCKS = (200, 500, 1000)  # CI must exclude zero at ALL THREE
SD_FRACTION = 0.5  # seed sd >= 0.5*|D| => unmeasurable
LEAK_R2 = 0.90  # T2: any controls-only era-0 R^2 >= 0.90 is a leak
# T6: a refit block predicting beyond this multiple of the cell's observed target max is a diverged
# retrain, not a prediction. Added 2026-08-15 after the first run: sase seed 43 reached 7.94 mJ
# against an era-0 truth range of 0.050-0.565 mJ, and 95.3% of its squared error came from the worst
# 1% of rows. The run could not flag itself, which is a gap in the tripwire set, not bad luck.
DIVERGENCE_FACTOR = 2.0

READING = f"""\
PRE-STATED READING (from probe_walkforward_nn.sbatch, reproduced verbatim)
  Statistic: era-0 R^2 on the common mask, per cell, 3-seed mean paired by seed.
             Block bootstrap b in {{200, 500, 1000}}; a claim must hold at ALL THREE.
    D_cad   = nn_walkforward - nn_frozen        the cadence effect (the E-008 analogue)
    D_fresh = nn_walkforward - blocked_level    is the gain SKILL, or just fresher labels?
  CONFIRMS (sase era 0, BOTH required):
    D_cad   >= +{D_CAD_CONFIRM} with CI excluding zero at all three blocks, AND nn_walkforward R^2 >= 0
    D_fresh >= +{D_FRESH_CONFIRM} with CI excluding zero at all three blocks
  REFUTES:
    D_cad <= +{D_CAD_REFUTE}, OR nn_walkforward era-0 R^2 < 0
  PARTIAL (report as such, do not round to either verdict):
    D_cad >= +{D_CAD_CONFIRM} but D_fresh <= +{D_FRESH_CONFIRM} => the schedule bought FRESHNESS, not skill.
    This is the E-006 failure mode and must be named that way in any write-up.
  UNMEASURABLE (report unresolved + seeds needed; do NOT quote a number):
    seed sd >= {SD_FRACTION}*|D|, or any CI spans zero at any block size.
"""

ARMS = ("nn_walkforward", "nn_frozen", "blocked_level", "persistence")


@dataclass(frozen=True)
class Leg:
    """One quantity's evidence: the paired-seed mean, its spread, and its bootstrap CIs."""

    name: str
    mean: float
    sd: float
    cis: dict[int, dict[str, float]]  # block -> {delta, lo, hi, p_le_zero, n}

    @property
    def all_cis_exclude_zero(self) -> bool:
        """Every block size must exclude zero -- the rule fixed before the run, not after."""
        return bool(self.cis) and all(
            np.isfinite(c["lo"]) and np.isfinite(c["hi"]) and (c["lo"] > 0.0 or c["hi"] < 0.0)
            for c in self.cis.values()
        )

    @property
    def unmeasurable(self) -> bool:
        """Spread swamps the effect, or a CI spans zero anywhere."""
        if not np.isfinite(self.mean) or not np.isfinite(self.sd):
            return True
        return self.sd >= SD_FRACTION * abs(self.mean) or not self.all_cis_exclude_zero


def verdict(*, d_cad: Leg, d_fresh: Leg, wf_r2: float) -> tuple[str, str]:
    """Apply the pre-stated reading. Returns ``(verdict, the sentence that justifies it)``.

    Precedence is fixed by the header and implemented in this order deliberately:
      1. UNMEASURABLE on the cadence leg -- if D_cad cannot be resolved nothing downstream can be.
      2. REFUTES -- an explicit refute condition beats a confirm on the other leg.
      3. CONFIRMS -- needs BOTH legs.
      4. PARTIAL -- cadence effect real, freshness leg fails => freshness, not skill.
    """
    if d_cad.unmeasurable:
        return "UNMEASURABLE", (
            f"D_cad = {d_cad.mean:+.4f} with seed sd {d_cad.sd:.4f} "
            f"(>= {SD_FRACTION}*|D|) or a CI spanning zero. Report unresolved and the seeds needed; "
            "do not quote the mean."
        )
    if not np.isfinite(wf_r2) or wf_r2 < 0.0:
        return "REFUTES", (
            f"nn_walkforward era-0 R^2 = {wf_r2:.4f} < 0 -- worse than predicting one number, so "
            "the schedule did not make the network usable regardless of the delta."
        )
    if d_cad.mean <= D_CAD_REFUTE:
        return "REFUTES", (
            f"D_cad = {d_cad.mean:+.4f} <= +{D_CAD_REFUTE}: the cadence benefit E-008 measured with "
            "sklearn stand-ins does NOT transfer to this architecture as implemented."
        )
    if d_cad.mean >= D_CAD_CONFIRM and d_cad.all_cis_exclude_zero:
        if (
            d_fresh.mean >= D_FRESH_CONFIRM
            and d_fresh.all_cis_exclude_zero
            and not d_fresh.unmeasurable
        ):
            return "CONFIRMS", (
                f"D_cad = {d_cad.mean:+.4f} (>= +{D_CAD_CONFIRM}, CI excludes zero at "
                f"{sorted(d_cad.cis)}) and D_fresh = {d_fresh.mean:+.4f} "
                f"(>= +{D_FRESH_CONFIRM}); the gain survives a matched-freshness reference, so it "
                "is skill the controls supplied."
            )
        return "PARTIAL", (
            f"D_cad = {d_cad.mean:+.4f} clears +{D_CAD_CONFIRM}, but D_fresh = {d_fresh.mean:+.4f} "
            f"fails +{D_FRESH_CONFIRM}. THE SCHEDULE BOUGHT FRESHNESS, NOT SKILL -- this is the "
            "E-006 failure mode and must be named that way in any write-up."
        )
    return "INCONCLUSIVE", (
        f"D_cad = {d_cad.mean:+.4f} sits between the refute bar (+{D_CAD_REFUTE}) and the confirm "
        f"bar (+{D_CAD_CONFIRM}); the pre-stated reading claims nothing in this range."
    )


def tripwires(*, per_cell: dict, expected_refits: dict[str, int]) -> list[str]:
    """T1-T5 from the sbatch header. Returns the firings; empty means clean."""
    fired: list[str] = []
    for cell, d in per_cell.items():
        for seed, n in d["n_refits"].items():
            want = expected_refits.get(cell)
            if want is not None and abs(n - want) > 1:
                fired.append(
                    f"T1 SCHEDULE {cell} s{seed}: {n:,} refits, expected {want:,}. This is NOT the "
                    "GBT's schedule and the comparison to E-008 is void."
                )
        for arm, r2 in d["era0_r2"].items():
            if arm in ("nn_walkforward", "nn_frozen") and np.isfinite(r2) and r2 >= LEAK_R2:
                fired.append(
                    f"T2 LEAK {cell} {arm}: era-0 R^2 = {r2:.4f} >= {LEAK_R2}. A holdout label "
                    "reached the prediction of its own row; persistence sits at 0.95-0.97 BECAUSE "
                    "it is the readback (E-022), and a controls-only arm must not approach it."
                )
        if not d["cold_start_ok"]:
            fired.append(
                f"T3 COLD START {cell}: blocked_level is not NaN exactly on [0, 500) / finite on "
                "every scored row."
            )
        for seed, frac in d.get("diverged_frac", {}).items():
            if frac > 0.0:
                fired.append(
                    f"T6 DIVERGED REFIT {cell} s{seed}: {frac * 100:.2f}% of refit blocks predict "
                    f"beyond {DIVERGENCE_FACTOR}x the cell's observed target max. A diverged retrain "
                    "is an instability, NOT a cadence result -- the selection gate (E-015) exists to "
                    "reject exactly this and must be checked before the delta is interpreted."
                )
    return fired


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    var = float(np.var(y))
    return float(1.0 - np.mean((p - y) ** 2) / var) if var > 0 else float("nan")


def cohort_bootstrap(
    y: np.ndarray,
    a_by_seed: list[np.ndarray],
    b_by_seed: list[np.ndarray],
    *,
    block: int,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Moving-block bootstrap on the SEED-MEAN of ``R^2(a) - R^2(b)``.

    ⚠ Why this exists rather than calling ``bootstrap_delta_r2`` per seed. That helper resamples one
    arm pair, so using it here would produce a CI describing a SINGLE seed while the point estimate
    reported beside it is a 3-seed mean. On this run those are wildly different quantities -- sase
    D_fresh is -1.318 as a cohort mean and -0.043 on seed 42 alone -- and quoting one against the
    other would be a category error of exactly the kind C-6 is about.

    Every seed is scored on the SAME rows, so one set of block indices is drawn per replicate and
    applied to all seeds. That keeps two things at once: the row autocorrelation the block bootstrap
    is for, and the seed pairing the statistic is defined by.
    """
    n = len(y)
    if n <= block or not a_by_seed:
        return {
            "delta": float("nan"),
            "lo": float("nan"),
            "hi": float("nan"),
            "p_le_zero": float("nan"),
            "n": int(n),
            "block": int(block),
        }

    def _mean_delta(idx: np.ndarray) -> float:
        yy = y[idx]
        return float(
            np.mean([_r2(yy, a[idx]) - _r2(yy, b[idx]) for a, b in zip(a_by_seed, b_by_seed)])
        )

    observed = _mean_delta(np.arange(n))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts_pool = n - block + 1
    deltas = np.empty(n_boot)
    offs = np.arange(block)[None, :]
    for i in range(n_boot):
        starts = rng.integers(0, starts_pool, size=n_blocks)
        deltas[i] = _mean_delta((starts[:, None] + offs).ravel()[:n])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "delta": observed,
        "lo": float(lo),
        "hi": float(hi),
        "p_le_zero": float(np.mean(deltas <= 0.0)),
        "n": int(n),
        "block": int(block),
    }


def read_run(directory: Path, *, window: int = 500, refit_every: int = 200) -> dict:
    """Load every (cell, seed) dump and compute the pre-stated statistics."""
    from xfel.evaluate.freshness import common_mask, format_era_windows

    files = sorted(directory.glob("walkforward__*.npz"))
    if not files:
        raise SystemExit(f"no walkforward__*.npz in {directory}")

    # The refit count lives in the per-seed JSON summary, not in the npz (the probe writes it there).
    # T1 is only meaningful if it reads the real count, so pick it up here rather than defaulting to
    # a sentinel -- a tripwire that fires on missing data instead of bad data is worse than useless.
    refits_by_stem: dict[str, int] = {}
    for jf in sorted(directory.glob("walkforward_nn_result_s*.json")):
        for stem, entry in json.loads(jf.read_text()).get("results", {}).items():
            refits_by_stem[stem] = int(entry.get("n_refits", -1))

    by_cell: dict[str, dict[int, dict]] = {}
    for f in files:
        # walkforward__<cell>__s<seed>.npz
        stem = f.stem.split("__")
        cell, seed = stem[1], int(stem[2].lstrip("s"))
        by_cell.setdefault(cell, {})[seed] = dict(np.load(f))

    out: dict[str, dict] = {}
    for cell, seeds in sorted(by_cell.items()):
        era0_r2: dict[str, list[float]] = {a: [] for a in ARMS}
        d_cad_seeds: list[float] = []
        d_fresh_seeds: list[float] = []
        n_refits: dict[int, int] = {}
        cold_ok = True
        era_line = ""
        pooled = None
        stack: list[dict] = []
        diverged: dict[int, float] = {}
        for seed, z in sorted(seeds.items()):
            y, era, ts = z["y_true"], z["era"], z["ts_ns"]
            mask = common_mask(*(z[a] for a in ARMS)) & (era == 0)
            if not mask.any():
                continue
            era_line = format_era_windows(ts)
            lvl = z["blocked_level"]
            cold_ok &= bool(np.isnan(lvl[:window]).all() and np.isfinite(lvl[mask]).all())
            for a in ARMS:
                era0_r2[a].append(_r2(y[mask], z[a][mask]))
            d_cad_seeds.append(
                _r2(y[mask], z["nn_walkforward"][mask]) - _r2(y[mask], z["nn_frozen"][mask])
            )
            d_fresh_seeds.append(
                _r2(y[mask], z["nn_walkforward"][mask]) - _r2(y[mask], z["blocked_level"][mask])
            )
            n_refits[seed] = (
                int(z["n_refits"])
                if "n_refits" in z
                else refits_by_stem.get(f"walkforward__{cell}__s{seed}", -1)
            )
            # T6: count refit blocks whose predictions leave the physical range entirely. Scored on
            # the FULL series, not era 0 -- a retrain that diverges anywhere is unstable everywhere.
            p_all, y_all = z["nn_walkforward"], z["y_true"]
            limit = DIVERGENCE_FACTOR * float(np.nanmax(y_all))
            blocks = [p_all[t : t + refit_every] for t in range(window, len(p_all), refit_every)]
            bad = sum(
                1 for blk in blocks if np.isfinite(blk).any() and float(np.nanmax(blk)) > limit
            )
            diverged[seed] = bad / len(blocks) if blocks else 0.0
            pooled = (y, mask) if pooled is None else pooled
            stack.append(z)

        # Cohort bootstrap: the CI must describe the SAME 3-seed mean the point estimate reports.
        # All seeds share the holdout rows and the cold-start pattern, so one mask serves them all.
        cis_cad: dict[int, dict[str, float]] = {}
        cis_fresh: dict[int, dict[str, float]] = {}
        if pooled is not None and stack:
            y, mask = pooled
            yv = y[mask]
            wf = [z["nn_walkforward"][mask] for z in stack]
            fr = [z["nn_frozen"][mask] for z in stack]
            lv = [z["blocked_level"][mask] for z in stack]
            for b in BLOCKS:
                cis_cad[b] = cohort_bootstrap(yv, wf, fr, block=b)
                cis_fresh[b] = cohort_bootstrap(yv, wf, lv, block=b)

        out[cell] = {
            "era0_r2": {a: float(np.mean(v)) if v else float("nan") for a, v in era0_r2.items()},
            "era0_r2_by_seed": {a: [float(x) for x in v] for a, v in era0_r2.items()},
            "d_cad": Leg("D_cad", float(np.mean(d_cad_seeds)), float(np.std(d_cad_seeds)), cis_cad),
            "d_fresh": Leg(
                "D_fresh", float(np.mean(d_fresh_seeds)), float(np.std(d_fresh_seeds)), cis_fresh
            ),
            "n_refits": n_refits,
            "n_seeds": len(seeds),
            "cold_start_ok": cold_ok,
            "era_windows": era_line,
            "diverged_frac": diverged,
        }
    return out


def render(results: dict, out_path: Path) -> None:
    """Two panels -- one per cell: per-seed era-0 R^2 by arm, with the two deltas annotated."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = sorted(results)
    fig, axes = plt.subplots(1, len(cells), figsize=(6.2 * len(cells), 4.8), squeeze=False)
    colors = {
        "nn_walkforward": "#1b6ca8",
        "nn_frozen": "#9aa0a6",
        "blocked_level": "#c8553d",
        "persistence": "#3f7d20",
    }
    for ax, cell in zip(axes[0], cells):
        d = results[cell]
        xs = np.arange(len(ARMS))
        for i, arm in enumerate(ARMS):
            seedvals = d["era0_r2_by_seed"][arm]
            ax.bar(i, d["era0_r2"][arm], color=colors[arm], alpha=0.75, width=0.62)
            ax.scatter([i] * len(seedvals), seedvals, color="black", s=16, zorder=3)
        # A single catastrophic arm (xleap frozen reached -146) flattens every other bar to the
        # axis and hides the result the figure exists to show. Scale to the arms that are on a
        # readable scale and ANNOTATE whatever falls off, rather than letting an outlier set the
        # axis or silently cropping it.
        onscale = [d["era0_r2"][a] for a in ("nn_walkforward", "blocked_level", "persistence")] + [
            v for a in ARMS for v in d["era0_r2_by_seed"][a] if v > -3.0
        ]
        lo, hi = min(onscale), max(onscale)
        pad = 0.25 * max(hi - lo, 0.1)
        ax.set_ylim(lo - pad * 3, hi + pad)
        ybot = ax.get_ylim()[0]
        for i, arm in enumerate(ARMS):
            notes: list[str] = []
            v = d["era0_r2"][arm]
            if v < ybot:
                notes.append(f"mean {v:.1f}")
            # Off-scale SEED points must be named too. Otherwise a bar whose mean is dragged down by
            # one diverged seed shows a single healthy dot and reads as a healthy arm -- which is
            # exactly what sase looked like before this was added.
            off = [s for s in d["era0_r2_by_seed"][arm] if s < ybot]
            if off:
                notes.append("seed " + ", ".join(f"{s:.1f}" for s in sorted(off)))
            if notes:
                ax.annotate(
                    "\n".join(notes) + "\n(off scale)",
                    xy=(i, ybot),
                    xytext=(i, ybot + pad * 0.4),
                    ha="center",
                    fontsize=8,
                    color="#b00020",
                    fontweight="bold",
                )
        ax.axhline(0.0, color="black", lw=0.9)
        ax.set_xticks(xs)
        ax.set_xticklabels([a.replace("nn_", "").replace("_", "\n") for a in ARMS], fontsize=9)
        ax.set_ylabel("era-0 $R^2$ (mJ)")
        cad, fresh = d["d_cad"], d["d_fresh"]
        ax.set_title(
            f"{cell}  ({d['n_seeds']} seeds)\n"
            f"$D_{{cad}}$ = {cad.mean:+.3f} ± {cad.sd:.3f}   "
            f"$D_{{fresh}}$ = {fresh.mean:+.3f} ± {fresh.sd:.3f}",
            fontsize=10,
        )
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(
        "Our network on the GBT's schedule (refit every 200 rows on trailing 500), era 0",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    print(f"[wf-read] wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="plots/walkforward_nn")
    ap.add_argument("--window", type=int, default=500)
    ap.add_argument("--out", default=None, help="figure path (default: <dir>/walkforward_nn.png)")
    args = ap.parse_args()

    directory = Path(args.dir)
    results = read_run(directory, window=args.window)

    print(READING)
    print("=" * 79)

    expected = {"sase_SXR_SC": 1494, "xleap_SXR_SC": 136}
    fired = tripwires(per_cell=results, expected_refits=expected)
    if fired:
        print("⚠ TRIPWIRES FIRED -- the run is invalid until each is explained:")
        for f in fired:
            print(f"  {f}")
    else:
        print("tripwires: none fired (T1 schedule, T2 leak, T3 cold start)")
    print("=" * 79)

    payload: dict[str, dict] = {}
    for cell, d in sorted(results.items()):
        print(f"\n{cell}   seeds={d['n_seeds']}   refits={d['n_refits']}")
        print(f"  era windows: {d['era_windows']}")
        for arm in ARMS:
            per_seed = ", ".join(f"{v:+.4f}" for v in d["era0_r2_by_seed"][arm])
            print(f"    {arm:16s} era-0 R^2 {d['era0_r2'][arm]:+.4f}   [{per_seed}]")
        for leg in (d["d_cad"], d["d_fresh"]):
            print(f"    {leg.name}: {leg.mean:+.4f}  seed sd {leg.sd:.4f}")
            for b in sorted(leg.cis):
                c = leg.cis[b]
                print(
                    f"      block {b:5d}: delta {c['delta']:+.4f} "
                    f"CI [{c['lo']:+.4f}, {c['hi']:+.4f}] P(<=0) {c['p_le_zero']:.3f} n={c['n']:,}"
                )
        v, why = verdict(
            d_cad=d["d_cad"], d_fresh=d["d_fresh"], wf_r2=d["era0_r2"]["nn_walkforward"]
        )
        print(f"  VERDICT [{cell}]: {v}\n    {why}")
        payload[cell] = {
            "era0_r2": d["era0_r2"],
            "era0_r2_by_seed": d["era0_r2_by_seed"],
            "d_cad": {"mean": d["d_cad"].mean, "sd": d["d_cad"].sd, "cis": d["d_cad"].cis},
            "d_fresh": {"mean": d["d_fresh"].mean, "sd": d["d_fresh"].sd, "cis": d["d_fresh"].cis},
            "verdict": v,
            "why": why,
            "n_refits": d["n_refits"],
            "era_windows": d["era_windows"],
        }

    (directory / "walkforward_nn_readings.json").write_text(
        json.dumps(
            {"reading": READING, "tripwires": fired, "cells": payload}, indent=2, default=str
        )
    )
    render(results, Path(args.out) if args.out else directory / "walkforward_nn.png")


if __name__ == "__main__":
    main()
