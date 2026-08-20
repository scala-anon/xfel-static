#!/bin/bash
# Build the consolidated data cache on a CPU node -- NO GPU.
#
# The 33-month cold read (~55 min) is longer than the ampere queue's preemption window, so it
# can never finish there. This runs the read on `milano` (CPU, uncontended -> unlikely to be
# preempted) and writes the resumable per-file cache. Once it prints "cache ready", submit the
# GPU training job (train_sase_hxr.sbatch) -- it reads the cache in seconds.
#
# Submit:   sbatch scripts/jobs/build_cache.sbatch
# Then:     sbatch scripts/jobs/train_sase_hxr.sbatch
# The cache build is resumable: if preempted, just resubmit -- it skips months already done.
#
#SBATCH --job-name=xfel-cache
#SBATCH --partition=milano
#SBATCH --account=ad:default
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.log
set -euo pipefail

export XFEL_HOME=/sdf/group/cds/sw/epics/users/mamais/xfel
export XFEL_DATA_ROOT=/sdf/group/cds/sw/epics/users/mamais/data_samples

source "$XFEL_HOME/xfel_venv/bin/activate"
cd "$XFEL_HOME"

echo "=== $(date '+%F %T') | host=$(hostname) | requeue #${SLURM_RESTART_COUNT:-0} | building cache ==="

xfel cache sase-hxr --env s3df \
  --set data.subsample_step=10 \
  --set data.save_pickle=true \
  --set data.pickle_output_dir="$XFEL_HOME/cache"

echo "=== $(date '+%F %T') | cache build complete ==="
