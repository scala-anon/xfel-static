#!/bin/bash
# ARM B on SXR -- one shared head, mode as a one-hot on the INPUT, both cells pooled.
#
# WHY THIS ARM. The recorded 5-seed SXR ablation (~/xfel/plots/ablation_sxr_v2_armc, code
# prereg-dist-v1-3-gfda0bd6) put arm B AHEAD of arm A on both cells -- paired per seed, B beat A
# on 5/5 seeds for sase and 4/5 for xleap, and arm C beat A on 5/5 for xleap. The ordering was
# B < C < A. ⚠ That is a CONTINUAL-LEARNING-project artifact on different code; CLAUDE.md says its
# claims are not this repo's claims until reproduced here. Treat it as the reason to run arm B,
# not as a result this run may assume.
#
# WHAT ARM B IS. prepare_cells union-curates across both cells, fits ONE shared scaler, splits each
# cell by time; every cell's frames gain mode__<mode> one-hot columns; all rows are POOLED and
# trained through a single `all` head. Input width = input_dim + n_modes. Unlike arm A there is no
# per-cell head and no update locality -- every row updates every parameter.
#
# ⚠ TWO UNIT SYSTEMS IN THE OUTPUT. prepare_cells min-max scales the TARGET, so the model scores in
# SCALED space -- that is the space the ablation's arm_b_rmse lives in. Physical mJ is also
# reported. Compare scaled to the ablation; compare mJ to the single-cell `xfel train` run.
# NEVER compare one to the other (CLAUDE.md unit-mismatch trap).
#
# ⚠ VALIDATION, not test, drives the epoch curve (data.val_fraction=0.2). Choosing an epoch off the
# TEST curve is selection on the block being reported.
#
# ⚠ WALL CLOCK. The allocation's MAXIMUM is 100:00:00. --requeue covers preemption and node
# failure but NOT timeout, so size --time to the job: at ~9.6 s/epoch on the pooled block,
# 500 epochs ~= 1.5 h, 5,000 ~= 13 h, 10,000 ~= 27 h. A timeout is recoverable (train_cell
# checkpoints every epoch and the validation curve resumes from its sidecar) -- resubmitting the
# same command picks up at worst one epoch back -- but sizing it right avoids the round trip.
#
# Submit:  sbatch scripts/jobs/mode_feature_sxr.sbatch
# Longer:  EPOCHS=5000 sbatch --time=24:00:00 scripts/jobs/mode_feature_sxr.sbatch
#          EPOCHS=10000 EVAL_EVERY=10 sbatch --time=48:00:00 scripts/jobs/mode_feature_sxr.sbatch
# Watch:   myjobs ;  tail -f xfel-armb-sxr_<jobid>.log
# Read:    .venv/bin/python scripts/readers/plot_epoch_sweep.py --dir <MEASURE> --no-figure
# Live:    cat <CKPT>/armb__all__SXR__SC_holdout.json
# Restart clean: delete $CKPT before submitting, or the run resumes mid-fit.
#
#SBATCH --job-name=xfel-armb-sxr
#SBATCH --partition=ampere
#SBATCH --account=ad:ard-online
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00          # default sized for EPOCHS=500; max allowed is 100:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.log
set -euo pipefail

EPOCHS="${EPOCHS:-500}"
EVAL_EVERY="${EVAL_EVERY:-5}"
VAL_FRACTION="${VAL_FRACTION:-0.2}"

# ⚠⚠ An inherited XFEL_HOME is deliberately ignored -- this account's profile points it at
# .../mamais/xfel, the continual-learning project, and sbatch exports the submitting environment.
XFEL_STATIC_HOME="${XFEL_STATIC_HOME:-/sdf/group/cds/sw/epics/users/mamais/xfel-static}"
export XFEL_HOME="$XFEL_STATIC_HOME"
export XFEL_DATA_ROOT="${XFEL_DATA_ROOT:-/sdf/group/cds/sw/epics/users/mamais/data_samples}"
export PYTHONUNBUFFERED=1

if [ ! -d "$XFEL_HOME" ]; then
  echo "FATAL: XFEL_HOME=$XFEL_HOME does not exist. Set XFEL_STATIC_HOME." >&2
  exit 2
fi
if [ ! -f "$XFEL_HOME/src/xfel/train/mode_feature.py" ] || [ -d "$XFEL_HOME/src/xfel/train/continual" ]; then
  echo "FATAL: $XFEL_HOME is not the xfel-static tree (or predates the arm-B driver)." >&2
  echo "       Refusing to run -- this job must never touch the continual-learning project." >&2
  exit 2
fi
if [ ! -f "$XFEL_HOME/xfel_venv/bin/activate" ]; then
  echo "FATAL: no venv at $XFEL_HOME/xfel_venv (create it on a login node)." >&2
  exit 2
fi

TAG="${TAG:-armb_sxr_e${EPOCHS}}"
CKPT="$XFEL_HOME/checkpoints/mode_feature/$TAG"
MEASURE="$XFEL_HOME/measurements/mode_feature/$TAG"
PLOTS="$XFEL_HOME/plots/mode_feature/$TAG"

source "$XFEL_HOME/xfel_venv/bin/activate"
cd "$XFEL_HOME"

echo "=== $(date '+%F %T') | host=$(hostname) | requeue #${SLURM_RESTART_COUNT:-0} ==="
echo "=== ARM B | home=$XFEL_HOME epochs=$EPOCHS eval_every=$EVAL_EVERY val=$VAL_FRACTION ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# static-sxr-v2 declares cells ["sase|SXR|SC", "xleap|SXR|SC"]; --mode-feature trains BOTH of them
# pooled through one head, instead of the default single-cell path which takes cells[0] only.
xfel train static-sxr-v2 --env s3df --mode-feature \
  --ckpt "$CKPT" \
  --measure "$MEASURE" \
  --eval-every "$EVAL_EVERY" \
  --plots "$PLOTS" \
  --set data.pickle_dir="$XFEL_DATA_ROOT" \
  --set data.val_fraction="$VAL_FRACTION" \
  --set data.subsample_step=5 \
  --set data.save_pickle=true \
  --set data.pickle_output_dir="$XFEL_HOME/cache" \
  --set training.epochs="$EPOCHS"

echo "=== $(date '+%F %T') | arm B complete: $MEASURE ==="
