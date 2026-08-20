#!/bin/bash
# D-4: does a mode FLAG on the inputs do the job that per-mode HEADS do?
# Static ablation on the v2 SXR substrate -- arm A (one head per cell) vs arm B (one shared head
# whose input carries a mode one-hot). NOT a registered run; writes to its own output dir and
# touches nothing the grid produced.
#
# subsample_step=5 matches the registered grid AND hits the ingest cache the grid already built,
# so this loads in seconds rather than re-reading the corpus.
#
# Submit:  sbatch scripts/jobs/ablation_sxr_v2.sbatch
#
#SBATCH --job-name=xfel-ablation-sxr-v2
#SBATCH --partition=ampere
#SBATCH --account=ad:ard-online
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.log
set -euo pipefail

export XFEL_HOME=/sdf/group/cds/sw/epics/users/mamais/xfel
export XFEL_DATA_ROOT=/sdf/group/cds/sw/epics/users/mamais/data_samples
export PYTHONUNBUFFERED=1

source "$XFEL_HOME/xfel_venv/bin/activate"
cd "$XFEL_HOME"

echo "=== $(date '+%F %T') | host=$(hostname) | mode-as-feature ablation (D-4) ==="

xfel ablation ablation-sxr-v2 --env s3df \
  --seeds 5 \
  --plots "$XFEL_HOME/plots/ablation_sxr_v2" \
  --set data.pickle_dir="$XFEL_DATA_ROOT" \
  --set data.subsample_step=5 \
  --set data.save_pickle=true \
  --set data.pickle_output_dir="$XFEL_HOME/cache"

echo "=== $(date '+%F %T') | ablation complete ==="
