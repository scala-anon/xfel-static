#!/bin/bash
# P0-0a-i, SECOND PASS -- the same walk-forward with the D-6 SELECTION GATE ON.
#
# WHY. The ungated run (plots/walkforward_nn, array job of 2026-08-14, 3 seeds, read out 2026-08-15)
# returned UNMEASURABLE on both cells, and the reason was instability, not a null:
#   * sase era 0: seeds +0.6824 / -3.1647 / +0.7044 -- mean -0.5926, seed sd 1.7699.
#   * The -3.1647 seed predicts up to 7.94 mJ against an era-0 truth range of 0.050-0.565 mJ, and
#     95.3% of its squared error comes from the worst 1% of rows. It is a diverged retrain, not a
#     bad fit.
#   * Refit blocks predicting beyond 2x the observed target max: 0.27% (s42) / 1.74% (s43) /
#     1.20% (s44) of 1,494. The instability is SYSTEMIC across seeds, not one unlucky seed.
#   * lcl.selection.enabled was FALSE, so nothing rejected those retrains.
#
# E-015 records the out-of-era selection gate taking the worst cell from 5.67 to 0.421 -- it exists
# to reject exactly this failure. This run turns it on and changes NOTHING else.
#
# THE ONE VARIABLE: lcl.selection.enabled false -> true. Same recipe, same seeds (42/43/44), same
# schedule (w=500, refit every 200), same features, same gamma scale-only target handling, same
# uncensored scoring. The ungated run in plots/walkforward_nn IS the control -- do not re-run it.
#
# ⚠ SCOPE GUARDS, unchanged and still binding:
#   * CONTROLS-ONLY regime, where cadence still dominates (E-008). E-030 ("with a measured-energy
#     readback present, refit cadence is HARMFUL") is the MONITORING configuration and does not
#     apply here.
#   * Every result remains a Delta t = 0 nowcast; nothing here measures counterfactual response
#     (E-022). Persistence scored 0.8042 (sase) / 0.9587 (xleap) in era 0 of the ungated run and
#     will again -- it is seed-independent. Report it; do not bury it.
#
# =============================== PRE-STATED READING ===============================
# Fixed BEFORE submission. C-6: the reader must implement this verbatim.
# scripts/readers/plot_walkforward_nn.py already encodes these thresholds as constants and prints them
# above its verdict; run it with --dir plots/walkforward_nn_gated.
#
# Statistic: era-0 R^2 on the common mask, per cell, 3-seed mean paired by seed.
#            COHORT block bootstrap b in {200, 500, 1000} -- one set of block indices per replicate
#            applied to every seed, so the CI describes the same 3-seed mean as the point estimate.
#            (The first readout bootstrapped seed 42 alone; that was a defect, fixed 2026-08-15.)
#
# PRIMARY -- does the gate remove the instability?
#   G1 CONFIRMS if diverged refit blocks fall to <= 0.1% on EVERY sase seed (from 0.27/1.74/1.20%)
#      AND sase seed sd of nn_walkforward era-0 R^2 falls below 0.15 (from 1.7699).
#   G1 REFUTES if any sase seed still exceeds 1.0% diverged blocks.
#
# SECONDARY -- with the instability gone, is the cadence question finally answerable?
#   Re-read D_cad and D_fresh under the ORIGINAL thresholds (D_cad >= +1.0 confirm / <= +0.2 refute;
#   D_fresh >= +0.05), which plot_walkforward_nn.py applies unchanged. If G1 confirms and D_cad is
#   still UNMEASURABLE, the honest conclusion is that this architecture cannot be stabilised enough
#   on sase to answer the cadence question at 3 seeds -- report that, do not raise the seed count
#   and fish.
#
# ⚠ PRE-STATED, so it cannot be claimed afterwards: the xleap D_fresh margin from the UNGATED run
# was +0.2668, seed sd 0.0184, cohort CI [+0.0907,+0.4764] / [+0.0574,+0.5470] / [+0.1225,+0.6071],
# P <= 0.009. If the gated run moves that margin by more than its own CI width, the two runs
# disagree and BOTH go to results-auditor before either is quoted.
#
# TRIPWIRES (T1-T3 unchanged; T6 is the new one this failure taught us):
#   T1 n_refits must be sase 1,494 / xleap 136 (+/-1). The gate rejects retrains, it does not skip
#      scheduled refits -- a changed COUNT means the schedule moved, which voids the comparison.
#      ⚠ A rejected retrain still counts as a refit. Do not read a drop here as "the gate worked".
#   T2 any controls-only era-0 R^2 >= 0.90 => a holdout label reached its own row's prediction.
#   T3 blocked_level NaN exactly on [0,500), finite on every scored row.
#   T6 diverged refit blocks > 0 on any seed => the gate did not do its job; report the rate rather
#      than interpreting any delta.
# ==================================================================================
#
# COST. The gate adds a reference scoring + snapshot/restore per retrain, so per-refit cost RISES by
# an unmeasured amount over the 2.93 s/refit measured at 4 threads. The ungated array took ~3 h per
# task. --time=20:00:00 gives room for a substantial slowdown.
# ⚠ READ THE FIRST "s/refit" LINE IN THE LOG before trusting that budget. Two cost estimates for
# this probe have already been wrong (a 7x-underpriced first attempt, then thread contention).
#
# OUTPUT: plots/walkforward_nn_gated/ -- a NEW directory. The ungated run is the control and must
# not be written into.

#SBATCH --job-name=xfel-walkforward-nn-gated
#SBATCH --partition=milano
#SBATCH --account=ad:ard-online
#SBATCH --array=0-2
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=20:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%A_%a.log
set -euo pipefail

export XFEL_HOME=/sdf/group/cds/sw/epics/users/mamais/xfel
export XFEL_DATA_ROOT=/sdf/group/cds/sw/epics/users/mamais/data_samples
export PYTHONUNBUFFERED=1
# Thread cap -- see probe_walkforward_nn.sbatch for the measurement. 500-row batches do not
# parallelise; 32 threads cost ~2x what 4 do. Do not raise these to match --cpus-per-task.
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

source "$XFEL_HOME/xfel_venv/bin/activate"
cd "$XFEL_HOME"

SEEDS=(42 43 44)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
echo "[wf-gated] array task $SLURM_ARRAY_TASK_ID -> seed $SEED (selection gate ON)"

python scripts/probe_walkforward_nn.py \
  --recipe continual-sxr-v2 \
  --env s3df \
  --seeds "$SEED" \
  --cohort-size 3 \
  --window 500 \
  --refit-every 200 \
  --selection \
  --out "$XFEL_HOME/plots/walkforward_nn_gated"
