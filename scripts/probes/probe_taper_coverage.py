"""Is it SAFE to enable ``use_taper`` on the SXR v2 corpus -- and what would it change?

THE DECISION THIS SERVES. `use_taper` was lost in a 2026-07-27 revert done for an unrelated reason
and never reinstated, so every SXR xleap number to date is ``scheduled AND delivered > 0.05 mJ``
with NO beam confirmation. Nicholas decided on 2026-08-09 to turn it back on -- the gated-XLEAP
conjunction ``xleap <=> scheduled AND taper-confirmed`` stands as originally designed.

⚠ BUT IT MUST NOT BE FLIPPED BLIND. The taper detector reads the undulator-K matrix
(``USEG:UNDS:<seg>:KAct``). If those columns are dark for part of the span, every scheduled-xleap
row in that stretch fails confirmation and is DEMOTED TO SASE -- silently manufacturing the exact
inverse of the error we are trying to fix, and doing it worst wherever the archiver was thinnest.
So: measure coverage first, decide second.

WHAT IT REPORTS, per month and per era:
  1. K-matrix coverage      -- how many segment columns exist, and what fraction of rows are finite.
  2. The relabel preview    -- scheduled / delivered / taper-confirmed / would-be-demoted counts,
                               i.e. exactly what enabling the flag would do to the cell population.
  3. Confirmed vs demoted intensity -- published SXR XLEAP is ~20 uJ typical, and our delivery floor
                               is 0.05 mJ = 50 uJ, at or ABOVE that. If the confirmed rows are the
                               dim ones and the demoted rows are the bright ones, the cell's referent
                               was never "the XLEAP mode" and the write-up must say so.
  4. Beam momentum per era  -- ``BEND:DMPS:400:BACT``. CONFIRMED 2026-08-10: the SC linac was OFF for
                               May-June 2026 (copper only), and SC was running Oct-Dec 2025. This
                               checks the remaining ambiguity: whether SXR delivery in era 0 was
                               SC-ONLY, or whether both linacs served it -- our labels assume one
                               machine per row, so a bimodal era-0 momentum would break that.

PRE-STATED READINGS, fixed before the run:
  * Coverage >= 95% of DELIVERED rows in every populated month  => safe to enable outright.
  * Any populated month below that                              => enable, but with that span in
    ``DataConfig.exclusion_windows``, and report the excluded rows in every table.
  * Demotion rate on scheduled-xleap rows is the headline: it IS the change in cell population.
  * Era-0 momentum unimodal near 3.5-4.0 GeV                    => era 0 is single-machine (SC).
    Bimodal / a high-GeV lobe                                   => era 0 mixes machines and
    ``pin_machine`` is wrong there too, not only post-restart.

CHANGES NOTHING. Read-only: it computes the taper flag on a copy and reports. No relabel, no fit,
no write to any registered directory.

Run on S3DF (needs the corpus):
    sbatch scripts/jobs/probe_taper_coverage.sbatch
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

CELLS = ("sase|SXR|SC", "xleap|SXR|SC")
MOMENTUM_PV = "BEND:DMPS:400:BACT"
# Above this the beam cannot be the superconducting linac (SC LCLS-II tops out ~4 GeV; the copper
# linac runs far higher). Used only to LABEL a distribution, never to relabel a row.
SC_CEILING_GEV = 5.0
COVERAGE_TARGET = 0.95


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default="continual-sxr-v2")
    ap.add_argument("--env", default="s3df")
    ap.add_argument("--out", default="plots/taper_coverage")
    ap.add_argument("--check", action="store_true", help="resolve imports then exit")
    args = ap.parse_args()

    import pandas as pd

    from xfel.core.cell import Cell
    from xfel.core.config import load_recipe
    from xfel.core.provenance import git_describe
    from xfel.evaluate.census.common import calendar_csv_for
    from xfel.preprocess.features import target_for
    from xfel.preprocess.label.taper_label import (
        N_LASING_UND,
        XLEAP_DETECTED,
        add_taper_flag,
        kmatrix_from_frame,
    )
    from xfel.train.loading import load_and_label

    if args.check:
        print("[taper] imports resolve -- safe to sbatch")
        return

    xfel_home = os.environ.get("XFEL_HOME", ".")
    _meta, cfg = load_recipe(
        args.recipe,
        env=args.env,
        overrides=[
            f"data.pickle_dir={os.environ.get('XFEL_DATA_ROOT', '')}",
            "model.distribution=gamma",
            "data.subsample_step=5",
            "data.save_pickle=true",
            f"data.pickle_output_dir={xfel_home}/cache",
        ],
    )
    cells = [Cell.from_key(k) for k in CELLS]
    calendar = str(calendar_csv_for(cfg.paths.calendar_dir, cells[0].line))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Label EXACTLY as the deliverable does today (use_taper stays off), then add the taper flag
    # alongside so the two labelings can be compared row-for-row.
    labeled = load_and_label(cfg, cells, calendar)
    target = target_for(cells[0].line)
    print(f"[taper] labeled corpus: {len(labeled):,} rows", flush=True)

    kvals = kmatrix_from_frame(labeled, cells[0].line)
    print(f"[taper] K matrix: {kvals.shape[1]} undulator segments", flush=True)
    flagged = add_taper_flag(labeled, line=cells[0].line)

    delivered = flagged["delivered"].to_numpy()
    scheduled = (flagged["scheduled_mode"] == "xleap").to_numpy()
    detected = flagged[XLEAP_DETECTED].to_numpy()
    k_finite = kvals.notna().mean(axis=1).to_numpy()  # fraction of segments finite, per row
    month = flagged.index.to_period("M").astype(str)

    # --- 1 + 2: coverage and the relabel preview, per month --------------------------------
    rows = []
    for m in sorted(set(month)):
        sel = month == m
        deliv = sel & delivered
        sch = sel & scheduled & delivered
        conf = sch & detected
        rows.append(
            {
                "month": m,
                "n_rows": int(sel.sum()),
                "n_delivered": int(deliv.sum()),
                "k_coverage_delivered": float(k_finite[deliv].mean())
                if deliv.any()
                else float("nan"),
                "n_sched_xleap_delivered": int(sch.sum()),
                "n_taper_confirmed": int(conf.sum()),
                "n_would_demote": int((sch & ~detected).sum()),
            }
        )
    table = pd.DataFrame(rows)
    populated = table[table["n_delivered"] > 0]
    thin = populated[populated["k_coverage_delivered"] < COVERAGE_TARGET]

    print("\n=== K-matrix coverage + relabel preview, per month ===")
    print(
        f"  {'month':<9}{'rows':>10}{'deliv':>10}{'K cov':>8}"
        f"{'sch xleap':>11}{'confirmed':>11}{'demoted':>9}"
    )
    for r in table.itertuples():
        if r.n_delivered == 0:
            continue
        flag = "  <- THIN" if r.k_coverage_delivered < COVERAGE_TARGET else ""
        print(
            f"  {r.month:<9}{r.n_rows:>10,}{r.n_delivered:>10,}"
            f"{r.k_coverage_delivered:>8.3f}{r.n_sched_xleap_delivered:>11,}"
            f"{r.n_taper_confirmed:>11,}{r.n_would_demote:>9,}{flag}"
        )

    tot_sched = int(table["n_sched_xleap_delivered"].sum())
    tot_conf = int(table["n_taper_confirmed"].sum())
    print(
        f"\n  TOTAL scheduled+delivered xleap {tot_sched:,} -> taper-confirmed {tot_conf:,} "
        f"({100.0 * tot_conf / tot_sched:.1f}%), demoted {tot_sched - tot_conf:,}"
    )
    print(
        "  VERDICT: "
        + (
            f"SAFE to enable -- every populated month >= {COVERAGE_TARGET:.0%} K coverage."
            if thin.empty
            else f"⚠ {len(thin)} populated month(s) below {COVERAGE_TARGET:.0%} K coverage: "
            f"{list(thin['month'])}. Enable WITH those spans in exclusion_windows, and report them."
        )
    )

    # --- 3: does the confirmed subset look like XLEAP? --------------------------------------
    y = pd.to_numeric(flagged[target], errors="coerce").to_numpy()
    sch_all = scheduled & delivered
    stats = {}
    for name, sel in (("confirmed", sch_all & detected), ("demoted", sch_all & ~detected)):
        vals = y[sel]
        vals = vals[np.isfinite(vals)]
        stats[name] = (
            {
                "n": int(vals.size),
                "median_mJ": float(np.median(vals)),
                "mean_mJ": float(np.mean(vals)),
                "frac_below_0.10mJ": float(np.mean(vals < 0.10)),
            }
            if vals.size
            else {"n": 0}
        )
    print("\n=== intensity of the confirmed vs demoted populations (published XLEAP ~0.02 mJ) ===")
    for name, st in stats.items():
        if st["n"]:
            print(
                f"  {name:<10} n={st['n']:>9,}  median={st['median_mJ']:.4f} mJ  "
                f"mean={st['mean_mJ']:.4f} mJ  {100 * st['frac_below_0.10mJ']:.1f}% below 0.10 mJ"
            )
    print(
        "  READING: if the CONFIRMED rows are the dim ones and the DEMOTED rows the bright ones,\n"
        "  the surviving cell is closer to real XLEAP and the old label was diluted by tuning rows."
    )

    # --- 4: is era 0 single-machine? ---------------------------------------------------------
    mom_stats = {}
    if MOMENTUM_PV in flagged.columns:
        mom = pd.to_numeric(flagged[MOMENTUM_PV], errors="coerce")
        print(f"\n=== {MOMENTUM_PV} per month -- is any window MIXED-machine? ===")
        print(f"  {'month':<9}{'n':>10}{'p10':>8}{'median':>8}{'p90':>8}{'>5 GeV':>9}")
        for m in sorted(set(month)):
            sel = (month == m) & delivered
            s = mom[sel].dropna()
            if s.empty:
                continue
            frac_hi = float((s > SC_CEILING_GEV).mean())
            mom_stats[m] = {
                "n": int(s.size),
                "p10": float(s.quantile(0.10)),
                "median": float(s.median()),
                "p90": float(s.quantile(0.90)),
                "frac_above_sc_ceiling": frac_hi,
            }
            mark = "  <- MIXED?" if 0.02 < frac_hi < 0.98 else ""
            print(
                f"  {m:<9}{s.size:>10,}{s.quantile(0.10):>8.2f}{s.median():>8.2f}"
                f"{s.quantile(0.90):>8.2f}{100 * frac_hi:>8.1f}%{mark}"
            )
        print(
            "  READING: a month with a MIDDLING fraction above 5 GeV is serving BOTH machines, and\n"
            "  pin_machine is wrong there too -- not only post-restart. Near 0% = SC, near 100% = Cu."
        )

    # --- 5: per-row dump for the xleap CELL, so era-0 survival is EXACT, not estimated ----------
    # The monthly rates above cannot answer the question that actually gates the relabel: xleap
    # era 0 is 2025-10-30..12-04, i.e. two days of October (71% confirmed) plus essentially all of
    # November (0.9%), so a monthly average can only bracket survival at ~30-50%. That is not good
    # enough to plan on, because if too few rows survive the +0.315 becomes UNMEASURABLE on the
    # confirmed cell -- which is NOT the same as refuted, and must be decided before the run.
    # This dump is a few MB and makes the answer exact and reusable forever: the reader can rebuild
    # the per-cell 80/20 split and the era cut from ts alone.
    cell_rows = (flagged["primary_class"] == "xleap").to_numpy()
    np.savez_compressed(
        out_dir / "xleap_cell_taper.npz",
        ts_ns=np.asarray(flagged.index.values, dtype="datetime64[ns]").astype("int64")[cell_rows],
        detected=detected[cell_rows],
        delivered=delivered[cell_rows],
        scheduled_xleap=scheduled[cell_rows],
        y_true=y[cell_rows],
        n_lasing_und=flagged[N_LASING_UND].to_numpy()[cell_rows],
    )
    print(
        f"\n[taper] dumped {int(cell_rows.sum()):,} xleap-cell rows -> "
        f"{out_dir / 'xleap_cell_taper.npz'} (exact era-0 survival is now a reader question)"
    )

    payload = {
        "code": {"git_describe": git_describe()},
        "coverage_target": COVERAGE_TARGET,
        "n_xleap_cell_rows": int(cell_rows.sum()),
        "per_month": table.to_dict(orient="records"),
        "thin_months": list(thin["month"]),
        "totals": {"scheduled_delivered": tot_sched, "taper_confirmed": tot_conf},
        "intensity": stats,
        "momentum_per_month": mom_stats,
        "n_undulator_segments": int(kvals.shape[1]),
        "median_lasing_und": float(np.median(flagged[N_LASING_UND].to_numpy())),
    }
    (out_dir / "taper_coverage.json").write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nwrote {out_dir / 'taper_coverage.json'}")


if __name__ == "__main__":
    main()
