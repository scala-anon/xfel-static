#!/bin/bash
# THE TAPER RELABEL (2026-08-11) -- is the xleap cell actually XLEAP?
#
# WHY IT EXISTS. `continual_sxr_v2.yaml` never set `use_taper`, so the K-taper detector has never run
# on this corpus: every SXR "xleap" row is `scheduled AND delivered > 0.05 mJ` -- a calendar
# intention plus a photon count, with no confirmation the undulator was tapered. The project's sole
# surviving positive claim (the controls bridge target-history staleness on xleap; era-0 dR^2 +0.315,
# P <= 0.003) is conditioned on that unchecked label. This job is the check.
#
# WHAT CHANGES vs probe_class_vs_cadence_raw.sbatch:  --recipe continual-sxr-v2-taper (use_taper:true)
# and --arms taper. Target handling is IDENTICAL to the raw rerun (--raw, no validity cap), so the
# only moving part is the label. One variable.
#
# ⚠ THIS MOVES BOTH CELLS. fuse.py:162 demotes an unconfirmed scheduled-xleap row TO SASE, so sase is
# not an unaffected control:
#     xleap  138,430 -> 85,401 rows   (61.7% confirmed; probe_taper_coverage.py, job 34627566)
#     sase   +53,029 demoted rows     (2025-06: 16,868 | 2025-10: 13,278 | post-restart: 7,377)
# Only 591 of the demoted rows (0.50% of 117,273) land in the sase era-0 holdout.
#
# ⚠ COST TO THE CLAIM UNDER TEST, priced in advance. Confirmed xleap era 0 is 6,877 -> 3,648 rows
# (3,148 usable after the w=500 cold start) and shrinks in TIME 35.4 d -> 16.8 d: November confirms
# at 0.9% and December at 0%, so the era cut moves 2025-12-04 -> 2025-11-16. Power roughly halves and
# the bootstrap CI widens ~sqrt(2). The existing CI [+0.147, +0.577] has margin, but the population
# changed, so the point estimate can move on its own.
#
# ARMS -- three per cell, not seventeen. The window / dose / seed questions were ANSWERED by the raw
# rerun; re-asking them on a cell with half the era-0 rows adds noise, not power.
#     gbt_once     the fit-once anchor that makes the cadence axis readable
#     gbt_w500     the arm under test, at the registered point (w=500, refit=200)
#     mlp_tuned    lbfgs + strong L2 -- the untuned MLP was MISCONFIGURED, not losing
# The matched-freshness references (blocked level, tuned rolling mean, persistence) are computed
# READER-SIDE from the dumps, so they cost nothing here.
#
# ⚠ w=500 ONLY. At 3,648 confirmed era-0 rows, w=2000 leaves 1,648 usable and w=10000 leaves ZERO --
# an unpruned sweep produces empty era-0 arms silently rather than failing.
#
# PRE-STATED READINGS (fixed here, before any number is visible):
#   T1  xleap era-0 dR^2 (gbt_rolling - blocked level) >= +0.15 with CI excluding zero at every block
#       size {200,500,1000}  => THE CLAIM SURVIVES on a physically confirmed cell, and the label
#       caveat that has conditioned it since 2026-08-09 is discharged.
#   T2  point estimate holds but the CI now spans zero => UNMEASURABLE, NOT REFUTED. Say exactly
#       that. Halved power was priced above; a wider CI is the predicted cost, not a new finding.
#   T3  dR^2 collapses toward zero or flips sign => the margin was carried by rows that were NOT
#       XLEAP. That is a genuine negative and it gets REPORTED, not tuned away.
#   T4  sase era-0 stays ~ +0.004 and non-significant. It MUST: 0.50% of era-0 rows cannot move it.
#       ⚠ If it moves materially that is a BUG SIGNAL in the relabel, not a result -- stop and
#       diagnose before reading anything else in the run.
#   T5  every conclusion cap-invariant across {none, 10, 15, 20} mJ, as in the raw rerun.
#   ⚠ S1a  the confirmed era 0 is a DIFFERENT CALENDAR WINDOW (2025-10-30..11-16), not a subsample of
#       the old one. Never read a shift between the two as a change in the science.
#
# FREE SANITY LINES (prep runs anyway -- check these BEFORE the metrics):
#   1. confirmed xleap cell row count must be 85,401. If it differs, the relabel is not the one
#      previewed by probe_taper_coverage.py and nothing below is comparable.
#   2. era boundaries printed via format_era_windows, so the 16.8-day window is on the record.
#   3. confirmed-vs-demoted median intensity should reproduce 0.114 vs 0.153 mJ.
#
# NOT REGISTERED: own output dir. A different label is a different experiment; this does NOT touch
# the registered 0/20 verdict, and it must never overwrite plots/class_vs_cadence_raw.
#
# ⚠ BEFORE SUBMITTING run the one-second import + arm-list check:
#     .venv/bin/python scripts/probes/probe_class_vs_cadence.py --check --arms taper
#
# Submit:  sbatch scripts/jobs/probe_class_vs_cadence_taper.sbatch
# Read:    .venv/bin/python scripts/readers/plot_class_vs_cadence_raw.py --dir plots/class_vs_cadence_taper
#
#SBATCH --job-name=xfel-class-vs-cadence-taper
#SBATCH --partition=milano
#SBATCH --account=ad:ard-online
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.log
set -euo pipefail

export XFEL_HOME=/sdf/group/cds/sw/epics/users/mamais/xfel
export XFEL_DATA_ROOT=/sdf/group/cds/sw/epics/users/mamais/data_samples
export PYTHONUNBUFFERED=1
# Each joblib worker would otherwise grab every core for BLAS and thrash against the others.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

source "$XFEL_HOME/xfel_venv/bin/activate"
cd "$XFEL_HOME"

echo "=== $(date '+%F %T') | host=$(hostname) | cpus=${SLURM_CPUS_PER_TASK:-?} | TAPER relabel ==="

python scripts/probes/probe_class_vs_cadence.py \
  --recipe continual-sxr-v2-taper \
  --env s3df \
  --arms taper \
  --raw \
  --out "$XFEL_HOME/plots/class_vs_cadence_taper"

echo "=== $(date '+%F %T') | taper relabel complete ==="
