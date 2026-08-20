#!/bin/bash
# Static capacity ablation on the HXR corpus -- per-cell heads (arm A) vs one head +
# mode-as-feature (arm B). Both arms train on the SAME pooled/curated/single-scaler-scaled rows
# for the same epochs/optimizer; the only difference is the architecture. If B matches A on
# static diagonal RMSE, per-cell heads earn their keep through update locality (the continual
# stage's claim), not representational capacity -- this run is that control.
#
# Reads the SAME cache the SASE-HXR / continual-HXR runs built (cache key = pickle_pattern +
# subsample_step, so hxr_archiver_*.pkl + subsample_step=10 hits
# cache_hxr_archiver_x_pkl_sub10.pkl in ~3s). BUILD THE CACHE FIRST if it isn't there:
# sbatch scripts/jobs/build_cache.sbatch.
#
# Two arms x 15 seeds run in a few minutes -- well inside the ~44-min preemption window -- so
# this needs no checkpoint/resume: a preempted run just restarts (--requeue) and re-reads the
# cache in seconds. It IS a GPU job (MultiTaskFELNet trains), so it goes on ampere.
#
# Submit:   sbatch scripts/jobs/ablation_hxr.sbatch
# Watch:    myjobs ;  tail -f xfel-ablation-hxr_<jobid>.log
#
#SBATCH --job-name=xfel-ablation-hxr
#SBATCH --partition=ampere
#SBATCH --account=ad:default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.log
set -euo pipefail

export XFEL_HOME=/sdf/group/cds/sw/epics/users/mamais/xfel
export XFEL_DATA_ROOT=/sdf/group/cds/sw/epics/users/mamais/data_samples

source "$XFEL_HOME/xfel_venv/bin/activate"
cd "$XFEL_HOME"

echo "=== $(date '+%F %T') | host=$(hostname) | requeue #${SLURM_RESTART_COUNT:-0} | ablation HXR ==="

# Same cache flags as the k-fold / continual runs so this reuses cache_hxr_archiver_x_pkl_sub10.pkl
# instead of the ~55-min cold read. If the cache is missing this rebuilds it (slow -- prefer
# running build_cache.sbatch on milano first).
# --seeds 15 repeats both arms over seeds {training.seed+0..+14} and reports arm-A vs arm-B diag
# RMSE mean +/- std per cell -- the error bar that makes the capacity verdict figure-worthy
# (data is prepared once and reused). Still well inside the preemption window; a preempted run
# just restarts and re-reads the cache.
xfel ablation ablation-hxr --env s3df \
  --seeds 15 \
  --set data.subsample_step=10 \
  --set data.save_pickle=true \
  --set data.pickle_output_dir="$XFEL_HOME/cache"

echo "=== $(date '+%F %T') | ablation complete ==="
