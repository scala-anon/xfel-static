#!/bin/bash
# D-10: does the MODE earn its keep in a model class that can actually fit this data?
#
# WHY THIS RUN. D-9 settled the conditioning question inside our NN and the answer was that the NN is
# the problem: all three conditioning arms (split heads, mode flag, fully separate model) land 39-78%
# WORSE than a constant predictor on xleap, while a per-cell GBT on the SAME controls-only features
# beats a TARGET-HISTORY climatology by +0.151. So the binding constraint on the rare mode is model
# class, and the next step is a boosted surrogate rather than more NN conditioning.
#
# THE HOLE THIS FILLS, and it is the reason the run is worth GPU-free CPU time. The existing GBT is
# per-cell ONLY, so +0.151 is equally consistent with "a GBT beats our NN" and with "per-mode
# conditioning helps" -- the experiment separating them has never been run. Three arms, identical rows:
#   pooled     one model over both cells, NO mode information      <- the control
#   flag       one model + mode one-hot in the features            <- cheap conditioning
#   per_mode   one model per cell, that cell's rows only           <- the methodology claim
# **per_mode minus pooled IS the mode-aware methodology result.** Nothing else in this project has
# measured it in a model class capable of extracting the signal at all.
#
# PRE-STATED EXPECTATIONS, so nothing can be rationalised afterwards:
#   per_mode > pooled on xleap   -> per-mode conditioning earns its keep; THIS is the paper's claim,
#                                   and it is the first positive methodology result in the project
#   per_mode ~ pooled on xleap   -> the +0.151 was "GBT beats NN", NOT "mode-aware helps". The
#                                   methodology claim does NOT survive and must be dropped, not
#                                   softened. The honest paper is then about the diagnosis.
#   flag ~ per_mode              -> consistent with D-4/D-9: mode is worth delivering cheaply; prefer
#                                   the single model on operational grounds (one artifact to serve)
#   per_mode < pooled on sase    -> EXPECTED, not a failure: sase is the dominant mode, so splitting
#                                   only costs it the pooled rows it was already benefiting from
#
# ⚠ STATE THIS WITH THE RESULT. The rolling window is a fixed number of ROWS, and xleap is ~8% of
# them, so per_mode's xleap window spans ~12x more wall-clock time than pooled's. That is inherent to
# per-mode modelling of a rare mode (same structural fact as D-4's "separate heads get fewer
# batches") -- part of what is measured, not a confound to be removed.
#
# CPU-ONLY: no GPU is requested. HistGradientBoosting parallelises over refit blocks via joblib and
# reads $SLURM_CPUS_PER_TASK. Needs the [baselines] extra (the script exits LOUDLY if it is absent).
#
# Per-row predictions are dumped per arm per cell, so every era-aware analysis afterwards is free --
# the ablation persisted only summary RMSE and can therefore never be era-split. Not repeating that.
#
# NOT REGISTERED: own output dir; touches nothing the grid or the ablation produced.
#
# ⚠ BEFORE SUBMITTING, run the one-second local import check:
#     .venv/bin/python scripts/probes/probe_gbt_surrogate.py --check
# The probe's imports are deferred into main() so the compute core stays unit-testable without the
# heavy stack, and the cost of that is that a mistyped module path is invisible until a job is
# already on a node. That is not hypothetical -- the first submission of this job died instantly on
# exactly that (calendar_csv_for imported from xfel.preprocess.label instead of
# xfel.evaluate.census.common). `--check` resolves every import + the [baselines] extra and exits.
#
# Submit:  sbatch scripts/jobs/probe_gbt_surrogate.sbatch
# Then:    .venv/bin/python scripts/plot_gbt_surrogate.py
#
#SBATCH --job-name=xfel-gbt-surrogate
#SBATCH --partition=milano
#SBATCH --account=ad:ard-online
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.log
set -euo pipefail

export XFEL_HOME=/sdf/group/cds/sw/epics/users/mamais/xfel
export XFEL_DATA_ROOT=/sdf/group/cds/sw/epics/users/mamais/data_samples
export PYTHONUNBUFFERED=1

source "$XFEL_HOME/xfel_venv/bin/activate"
cd "$XFEL_HOME"

echo "=== $(date '+%F %T') | host=$(hostname) | cpus=${SLURM_CPUS_PER_TASK:-?} | GBT surrogate, 3 conditioning arms (D-10) ==="

python scripts/probes/probe_gbt_surrogate.py \
  --recipe continual-sxr-v2 \
  --env s3df \
  --out "$XFEL_HOME/plots/gbt_surrogate"

echo "=== $(date '+%F %T') | GBT surrogate complete ==="
