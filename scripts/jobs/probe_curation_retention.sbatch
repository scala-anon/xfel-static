#!/bin/bash
# THE CURATION RETENTION TEST (2026-08-11) -- can the models see the machine CONFIGURATION?
#
# WHY IT EXISTS. Curation keeps 238 of 280 candidate features. All 42 drops go by the RELATIVE-IQR
# rule (IQR/range < 0.01), none by the constant rule, and they are 37 quadrupoles, 2 accelerating
# structures, 2 correctors and the beam-momentum PV BEND:DMPS:400:BACT -- every one with
# IQR/range ~= 0.0000, i.e. wide overall range and no movement inside an operating period. That is
# the signature of machine CONFIGURATION state. The corpus runs Cu -> SC -> Cu (human-confirmed) and
# the PV that would reveal it is in the dropped list.
#
# THE HYPOTHESIS: the models cannot see which configuration the machine is in. If true, one fact
# explains three separate negatives at once -- the byte-inert mode flag in a GBT (D-10), the
# cross-shutdown failure (D-8), and sase's in-era null (D-13). It is the last untested hypothesis in
# the project (project-history.md section 13) and it is cheap.
#
# THE DESIGN. Four feature variants on IDENTICAL rows, identical holdout, identical target handling:
#     base        238 features                     the historical set -- the control
#     retain      238 + the 42 raw relative-IQR drops
#     momentum    238 + BEND:DMPS:400:BACT only    one column, the one the hypothesis names
#     indicator   238 + a derived Cu / not-provably-Cu flag (machine_check's one-sided rule)
# crossed with three arms (gbt_once, gbt_rolling w=500/refit=200, mlp_tuned_rolling) on two cells
# = 24 fits. The window / dose / seed axes were answered by the raw rerun and are NOT re-asked.
#
# ⚠⚠ THE LADDER IS THE POINT, because "the model cannot use these features" and "these features
# carry no information" are DIFFERENT findings and a two-arm run cannot separate them:
#     retain null + momentum/indicator positive  => DILUTION (42 near-constant columns among 280)
#     momentum null + indicator positive         => REPRESENTATION. Holdout copper momenta run
#         8-10 GeV; the training block's copper rows (2022, pre-upgrade) run 4-6.2 GeV, so a tree
#         cannot extrapolate on the RAW column past a split it never saw, while a binary flag is
#         in-range by construction. The probe MEASURES that range overlap
#         (frac_holdout_outside_train_range) rather than assuming it.
#     everything null WHERE THE GATE SAYS THE COLUMNS VARY => a genuine negative.
#
# ⚠⚠ THE USABILITY GATE COMES FIRST -- configuration_diagnostics.json, before any accuracy number.
# A rolling refit trains on 500 trailing rows. If a configuration column does not MOVE inside those
# rows, a tree has no split to make and a standardized MLP input is a constant bias: the arm cannot
# use the feature whatever the metric says, and its null is UNINFORMATIVE rather than evidential.
# On this corpus that fraction is expected near 1.0, which is exactly why gbt_once is carried -- its
# training block spans Cu -> SC, so it is the arm that actually tests the hypothesis. Same logic for
# a slice with ONE configuration state: its null is REQUIRED, not evidence.
#
# ⛔ THE CONFOUND, FIXED BEFORE THE RUN. A feature that steps only at configuration boundaries is
# also a coarse CLOCK. A positive result licenses "the model can condition on configuration
# IDENTITY". It does not license "the model learned the machine change". Nothing in this design can
# separate the two -- write the weaker sentence.
#
# TARGET HANDLING is the raw rerun's (--raw: data.clip_targets=false, no validity cap), because the
# slice this hypothesis is ABOUT -- across the configuration boundary -- is exactly the slice the
# winsorization destroyed (40.1% of post-shutdown sase rows pinned). Era 0 keeps zero censored rows.
#
# ================================ PRE-STATED READINGS ==================================
# Fixed here, before any number is visible. Thresholds: CONFIRM = ΔR² >= +0.05, NULL = |ΔR²| <= 0.02,
# "clearly" = the moving-block bootstrap CI excludes zero at EVERY block size {200, 500, 1000}.
# Deltas are always variant MINUS base, on the same rows.
#
#  C0  GATE. Read configuration_diagnostics.json first. If median frac_windows_constant >= 0.95 for
#      a variant, the ROLLING arms could not use its columns -- their nulls are UNINFORMATIVE and
#      only gbt_once is read. If a slice is single-state for every retained column, its null is
#      REQUIRED. Reporting a forced null as a refutation is the specific error this gate prevents.
#
#  C1  CONFIRM. gbt_once improves by ΔR² >= +0.05 with the CI excluding zero at every block size, in
#      at least one variant on at least one cell => CURATION WAS DELETING USABLE CONFIGURATION
#      STATE. That re-opens the three negatives it would explain, and the write-up says
#      "conditions on configuration identity", never "learned the machine change".
#
#  C2  REFUTE (information). Every variant within ±0.02 R² of base on every arm and slice the gate
#      marks usable, CIs spanning zero => the configuration state carries no usable signal for this
#      target. A genuine negative; it gets REPORTED, and the suspicion in project-history section 13
#      is closed rather than left open.
#
#  C3  REFUTE (representation) -- the split C1/C2 cannot make alone. `retain` null but `momentum` or
#      `indicator` >= +0.05 => the information was present and DILUTED or un-extrapolable. That is a
#      curation-DESIGN finding: the fix is a derived configuration feature, not a threshold change.
#      Cross-check it against frac_holdout_outside_train_range, which predicts it mechanically.
#
#  C4  THE ASYMMETRY -- the shape the hypothesis actually predicts, and a DIFFERENT claim from C1.
#      post-restart Δ >= +0.05 while |era-0 Δ| <= 0.02 => the controls can bridge a machine change
#      once they can see it, and nothing changes within a configuration. ⚠ era 0 is the
#      zero-censoring slice AND the one most likely to be single-state; if C0 says single-state, its
#      null is required and C4 must be reported as HALF-MEASURED, not as a confirmed asymmetry.
#
#  C5  TRIPWIRE, not a result. The `base` variant is the SAME fit on the SAME rows as the raw rerun
#      (same recipe, same seed 42, same --raw, same w/refit), so it MUST reproduce these R² exactly
#      (from plots/class_vs_cadence_raw/class_vs_cadence_result.json):
#                              gbt_once   gbt_rolling   mlp_tuned_rolling
#          sase                 -0.0373       0.7765             0.7352
#          xleap                -0.0929       0.3823            -0.1712
#      Any difference means the retention plumbing perturbed the CONTROL and nothing else in the run
#      is readable -- stop and diagnose. (Note the sign: gbt_once is BELOW zero on both cells, so a
#      +0.05 confirm threshold is a real move, not noise on a large number.)
#
#  C6  CAP INVARIANCE. Every conclusion holds across {none, 0.859267, 4.3, 10, 20} mJ, recomputed
#      reader-side with no refits. If it does not, THAT is the finding and it is reported, not tuned.
#
#  S1  SCOPE. The retained columns are PIECEWISE constant, so any effect is a configuration/era
#      identity effect, never shot-to-shot signal. Retention cannot improve within-window
#      prediction and no reading may claim it does.
#
# FREE SANITY LINES (prep runs anyway -- check these BEFORE the metrics):
#   1. base must select 238 features and `retain` must select 280. A different pair means the
#      corpus or the thresholds moved and the 42-column finding no longer describes this run.
#   2. `indicator` prints its population split (n_cu / n_not_provably_cu). An indicator that is
#      >99% one class is uninformative regardless of what the metrics do.
#   3. The probe RAISES if a retained column was not exempted from the Tukey input clip. A
#      piecewise-constant column has IQR ~ 0, so the fence collapses onto its modal value and clips
#      every other-configuration row back onto the dominant one -- the column would survive curation
#      and arrive carrying nothing. That failure would look healthy and answer the wrong question.
#   4. era windows are printed via format_era_windows, so era 0's calendar span is on the record.
#
# NOT REGISTERED: own output dir. This does NOT touch the registered 0/20 verdict, and it must never
# write into plots/class_vs_cadence_raw or plots/class_vs_cadence_taper.
#
# ⚠ BEFORE SUBMITTING run the one-second import + variant check:
#     .venv/bin/python scripts/probes/probe_curation_retention.py --check
#
# Submit:  sbatch scripts/jobs/probe_curation_retention.sbatch
# Read:    .venv/bin/python scripts/readers/plot_curation_retention.py --dir plots/curation_retention
#
#SBATCH --job-name=xfel-curation-retention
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
# Suppress sklearn's ConvergenceWarning. It is raised inside joblib WORKER PROCESSES, which do not
# inherit a filter set in the script, so this has to be an env var. It prints SIX lines per
# occurrence and produced ~300 of them (2,000 lines) that buried the results.
# ⚠ SUPPRESSED, NOT DISCARDED. The information it carries -- did the fit stop because it converged
# or because it ran out of iterations -- is now read from the fitted model's n_iter_ and printed
# per arm as "[N/M fits hit max_iter]", which is strictly more informative than the same sentence
# repeated 300 times. An arm that hit the cap is a real caveat; quote it in any write-up.
export PYTHONWARNINGS="ignore::UserWarning"

source "$XFEL_HOME/xfel_venv/bin/activate"
cd "$XFEL_HOME"

echo "=== $(date '+%F %T') | host=$(hostname) | cpus=${SLURM_CPUS_PER_TASK:-?} | CURATION RETENTION ==="

python scripts/probes/probe_curation_retention.py \
  --recipe continual-sxr-v2 \
  --env s3df \
  --variants base,retain,momentum,indicator \
  --raw \
  --out "$XFEL_HOME/plots/curation_retention"

echo "=== $(date '+%F %T') | curation retention complete ==="
