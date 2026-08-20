#!/bin/bash
# SASE-HXR SINGLE train -> log (+optionally register) the model to MLflow.
#
# Distinct from train_sase_hxr.sbatch (which runs --kfold to EVALUATE with error bars and logs
# nothing): this trains ONE model on the corpus and logs it to ard-mlflow. Tracking fires only
# on a single train (run_training), never on k-fold -- k-fold's fold models are throwaway.
#
# PREREQS (one-time, in the iana venv): pip install mlflow-skinny ; and confirm the server is
# reachable BEFORE submitting (a logging failure at the end would waste the GPU run):
#   python -c "import mlflow; mlflow.set_tracking_uri('https://ard-mlflow.slac.stanford.edu/'); print(len(mlflow.search_experiments()))"
#
# Submit:   sbatch scripts/jobs/train_sase_hxr_tracked.sbatch
# Watch:    myjobs ;  tail -f xfel-sase-hxr-tracked_<jobid>.log   (ends with 'logged to MLflow ... run=<id>')
# Register too: add  --set tracking.register_model=true  to the xfel train line below.
#
#SBATCH --job-name=xfel-sase-hxr-tracked
#SBATCH --partition=ampere
#SBATCH --account=ad:default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.log
set -euo pipefail

export XFEL_HOME=/sdf/group/cds/sw/epics/users/mamais/xfel
export XFEL_DATA_ROOT=/sdf/group/cds/sw/epics/users/mamais/data_samples
CKPT="$XFEL_HOME/checkpoints/sase_hxr_tracked"

source "$XFEL_HOME/xfel_venv/bin/activate"
cd "$XFEL_HOME"

echo "=== $(date '+%F %T') | host=$(hostname) | requeue #${SLURM_RESTART_COUNT:-0} | tracked single train ==="

# Same cache + subsample as the k-fold job (reuses cache_hxr_archiver_x_pkl_sub10.pkl). No --kfold:
# a single time-blocked train/holdout, then run_training logs params+metrics+model to MLflow.
# tracking.enabled=true is the only knob needed; tracking_uri/model_name default to ard-mlflow.
xfel train sase-hxr --env s3df \
  --ckpt "$CKPT" \
  --plots "$XFEL_HOME/plots/sase_hxr_tracked" \
  --set data.subsample_step=10 \
  --set data.save_pickle=true \
  --set data.pickle_output_dir="$XFEL_HOME/cache" \
  --set training.learning_rate=1e-3 \
  --set tracking.enabled=true

echo "=== $(date '+%F %T') | tracked train complete ==="
