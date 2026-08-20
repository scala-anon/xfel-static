#!/bin/bash
# Static capacity ablation on the MARCH HXR pull -- per-cell heads (arm A) vs one head +
# mode-as-feature (arm B). The control that keeps the mode-aware-CL argument honest, run on the
# same March pull + SASE-complement labels as continual_hxr_march.
#
# Reuses the cache continual_hxr_march built (cache key = pickle_pattern + subsample_step, so
# hxr_pull_2026-03.pkl + subsample_step=1 hits cache_hxr_pull_2026-03_pkl_sub1.pkl). Run the
# continual job FIRST, or this builds the cache itself (a cold read of the 627k-row pull).
# use_taper=true is inherited from the recipe (load-bearing for the xleap cell).
#
# Submit:   sbatch scripts/jobs/ablation_hxr_march.sbatch
# Watch:    myjobs ;  tail -f xfel-ablation-hxr-march_<jobid>.log
#
#SBATCH --job-name=xfel-ablation-hxr-march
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

echo "=== $(date '+%F %T') | host=$(hostname) | requeue #${SLURM_RESTART_COUNT:-0} | ablation HXR (March pull) ==="

# Same March-pull data overrides as continual_hxr_march so the (pattern, step) cache key matches
# and this reads the labeled cache instead of re-curating. --seeds 15 as in ablation_hxr.
xfel ablation ablation-hxr --env s3df \
  --seeds 15 \
  --set data.pickle_dir="$XFEL_DATA_ROOT/pull_hxr_mar" \
  --set data.pickle_pattern="hxr_pull_2026-03.pkl" \
  --set data.subsample_step=1 \
  --set data.save_pickle=true \
  --set data.pickle_output_dir="$XFEL_HOME/cache"

echo "=== $(date '+%F %T') | ablation (March pull) complete ==="
