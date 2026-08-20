#!/bin/bash
# Full-corpus SASE-HXR k-fold as a requeueable batch job -- survives preemption.
#
# All S3DF GPU access is ad:default = preemptable, so an interactive srun gets killed
# mid-run. --requeue makes SLURM auto-resubmit on preemption; the checkpoint dir (below)
# persists across requeues so `xfel train --ckpt` resumes at worst one epoch back instead
# of restarting. The retained job id keeps one appended log across every requeue.
#
# Submit:   sbatch scripts/jobs/train_sase_hxr.sbatch
# Watch:    myjobs ;  tail -f xfel-sase-hxr_<jobid>.log
# Restart clean: delete the checkpoint dir before submitting.
#
#SBATCH --job-name=xfel-sase-hxr
#SBATCH --partition=ampere
#SBATCH --account=ad:default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.log
set -euo pipefail

export XFEL_HOME=/sdf/group/cds/sw/epics/users/mamais/xfel
export XFEL_DATA_ROOT=/sdf/group/cds/sw/epics/users/mamais/data_samples
CKPT="$XFEL_HOME/checkpoints/sase_hxr_full"

source "$XFEL_HOME/xfel_venv/bin/activate"
cd "$XFEL_HOME"

echo "=== $(date '+%F %T') | host=$(hostname) | requeue #${SLURM_RESTART_COUNT:-0} | ckpt=$CKPT ==="

# Full corpus (recipe's hxr_archiver_*.pkl = all 33 months). subsample_step=10 strides the
# ~1 Hz autocorrelated rows so the whole corpus loads in one frame without OOM. save_pickle +
# pickle_output_dir consolidate the subsampled frame to one cache file on the FIRST run; every
# later run/requeue reads that in seconds instead of the ~15-min 112 GB cold read.
# Lower subsample_step to 5 for ~2x the samples if memory allows (delete the cache to rebuild).
# --plots stitches each fold's held-out predictions into one truth-vs-prediction timeline PNG
# (the temporal-instability figure to send collaborators) under $XFEL_HOME/plots/sase_hxr.
xfel train sase-hxr --env s3df --kfold \
  --ckpt "$CKPT" \
  --plots "$XFEL_HOME/plots/sase_hxr" \
  --set data.subsample_step=10 \
  --set data.save_pickle=true \
  --set data.pickle_output_dir="$XFEL_HOME/cache" \
  --set training.learning_rate=1e-3

echo "=== $(date '+%F %T') | k-fold complete ==="
