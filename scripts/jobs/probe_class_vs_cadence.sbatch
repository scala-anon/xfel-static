#!/bin/bash
# D-11: is the winning ingredient the MODEL CLASS, or the REFIT CADENCE?
#
# WHY THIS IS THE MOST IMPORTANT RUN ON THE BOARD. In mJ, a causally-refit GBT reaches R^2 0.81
# (sase) / 0.54 (xleap) and beats a 42-min rolling mean on xleap, while EVERY neural regime we have
# sits BELOW ZERO in the deployment era (-1.4 / -2.4 -- worse than predicting one number forever).
# That has been read as "the limit is model class". It is not established, because the two setups
# differ in TWO ways at once and only one has ever been varied:
#
#     GBT : refits every 200 rows on the trailing 500 rows  <- constantly sees recent (x, y)
#     NN  : warm-starts ONCE on the training block          <- never sees a holdout target
#
# This fills the missing corners of a 2x2 (class x cadence) on identical rows and features.
#
# PRE-STATED READINGS, so nothing can be rationalised afterwards:
#   mlp_rolling ~ gbt_rolling      -> CADENCE is the story. The network was never the problem and the
#                                     repair is operational (refit often), not architectural. This
#                                     would REWRITE the headline and much of the diagnosis.
#   mlp_rolling << gbt_rolling     -> genuine CLASS effect: trees beat nets on this tabular, drifting
#                                     problem. "Use a boosted surrogate" becomes a real recommendation.
#   gbt_once ~ gbt_rolling         -> cadence is irrelevant and the GBT is simply a better fit
#   gbt_once << gbt_rolling        -> confirms cadence carries most of it, independent of class
#
# ⚠ NOT LEAKAGE, and worth saying plainly since it looks like it: the rolling arms train on PAST
# holdout rows only -- row t is predicted from rows < t, never t or later. That is ordinary online
# learning and what an operational surrogate would do. It does mean the rolling arms see recent
# MEASURED intensity as training labels while the fit-once arms never see any holdout target. That
# asymmetry IS the thing under test, not a flaw in it.
#
# ⚠ BEFORE SUBMITTING run the one-second import check -- a mistyped deferred import killed a previous
# job instantly:
#     .venv/bin/python scripts/probes/probe_class_vs_cadence.py --check
#
# CPU-only. Both classes parallelise over independent refit blocks via joblib ($SLURM_CPUS_PER_TASK).
# Passes model.distribution=gamma so the target transform matches the registered path -- prepare_cells
# picks it from that flag and neither boosting nor an MLP is scale-invariant.
#
# NOT REGISTERED: own output dir. Dumps per-row predictions per arm per cell, so era-splitting is free.
#
# Submit:  sbatch scripts/jobs/probe_class_vs_cadence.sbatch
#
#SBATCH --job-name=xfel-class-vs-cadence
#SBATCH --partition=milano
#SBATCH --account=ad:ard-online
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=12:00:00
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

echo "=== $(date '+%F %T') | host=$(hostname) | cpus=${SLURM_CPUS_PER_TASK:-?} | D-11 class vs cadence ==="

python scripts/probes/probe_class_vs_cadence.py \
  --recipe continual-sxr-v2 \
  --env s3df \
  --out "$XFEL_HOME/plots/class_vs_cadence"

echo "=== $(date '+%F %T') | D-11 complete ==="
