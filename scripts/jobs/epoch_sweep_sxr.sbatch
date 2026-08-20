#!/bin/bash
# EPOCH SWEEP -- how many epochs does the standard surrogate actually need?
#
# The model is MultiTaskFELNet. Its provenance, as recorded in src/xfel/model/net.py, is
# LCLS_FEL_modeling/train_fel_model.py::FELNeuralNetwork -- ELU, Softplus output and dropout
# placement preserved so a single cell matches the original. ⚠ This repo records the upstream
# REPO/FILE/CLASS, not an author; do not attribute it to a person without checking with them.
# This is the plain static supervised path -- NOT the cadence probe, NOT the GBT surrogate,
# NOT the ablation arms.
# Recipe static-sxr-v2, cell sase|SXR|SC (the recipe's first cell, which is what `xfel train` takes).
#
# THE QUESTION. The shipped default is 50 epochs at lr=1e-5. Accelerator surrogates are commonly
# trained for thousands. Does the holdout error at 1000 / 5000 / 10000 still improve, or does it
# flatten (converged) or turn back up (overfitting)?
#
# Resources mirror scripts/jobs/ablation_sxr_v2.sbatch, which runs the SIBLING recipe on the SAME
# corpus at the same subsample_step -- so ampere / ard-online / 8 cpus / 128G are inherited from a
# job that already works here, not guessed.
#
# ⚠ THREE BLOCKS, AND ONLY ONE OF THEM MAY BE LOOKED AT REPEATEDLY.
#   train | validation | test, chronological and nested. The mid-run curve scores VALIDATION; TEST
#   is scored once at the end, at the weights validation chose. Reporting an epoch count picked off
#   the TEST curve is selection on the block you are reporting -- the same family of error as
#   fitting fences on the holdout. The scaler is fit on train-proper, so validation is clean too.
#   Set VAL_FRACTION=0 to get the old two-way behaviour; the run will then say, in the log and in
#   the dump, that its curve is a diagnostic and must not be selected on.
#
# ⚠ THE REPORTED WEIGHTS ARE THE BEST VALIDATION EPOCH, NOT THE LAST.
#   With a 10,000-epoch budget the final model is whatever running out the budget produced. If
#   validation bottoms at 3,000, the last 7,000 epochs are overfitting and reporting them would
#   understate the model. $CKPT/<cell>_best.pt holds those weights; `best_epoch` names the epoch.
#
# ⚠ ONE RUN ANSWERS ALL THREE BUDGETS EXACTLY -- not approximately.
#   `train_cell` is a plain sequential Adam loop: no LR schedule, no early stopping, no warmup,
#   nothing that reads the total epoch count (verified 2026-08-18). So the model state after epoch
#   1000 is IDENTICAL whether `training.epochs` was set to 1000 or to 10000. Running the budgets
#   separately would cost 16,000 epochs to learn what 10,000 already tells you.
#   `--eval-every` scores the holdout during the run, so the trajectory carries the 1000- and
#   5000-epoch answers as points on the curve.
#   The ONE thing a single run does not give you is a per-row residual table AT epoch 1000 -- the
#   residual dump is for the final model. The checkpoint at that epoch is in $CKPT if you need it.
#
# ⚠ scheduler CONFIG IS DEAD. `training.scheduler = "reduce_lr_on_plateau"` (factor 0.8, patience
#   4) and `training.optimizer` are declared in the schema and read by NOTHING -- `train_cell`
#   builds a bare Adam. The LR is CONSTANT at `training.learning_rate` for the whole run. Do not
#   read the config and believe the LR decays. This is also what makes the one-run argument valid.
#
# ⚠ subsample_step IS SET HERE ON PURPOSE. Neither static_sxr_v2.yaml nor ablation_sxr_v2.yaml
#   sets it, so both fall through to the schema default of 1 -- while CLAUDE.md documents the
#   corpus as sub=5 and quotes its row counts at sub=5. At sub=1 this reads ~5x the rows and misses
#   the ingest cache the sibling jobs built. Same value ablation_sxr_v2.sbatch passes.
#
# ⚠ WALL TIME IS A REAL DEADLINE ON ard-online. --requeue covers preemption and node failure; it
#   does NOT auto-resubmit on TIMEOUT. If the job hits --time it dies, and you resubmit by hand --
#   which is cheap, because $CKPT resumes at worst one epoch back and the holdout curve resumes
#   from its sidecar. Size --time off the probe below rather than hoping.
#   The allocation's MAXIMUM is 100:00:00, so a 10,000-epoch run (~20 h at 7.29 s/epoch on the
#   single-cell block) fits comfortably in ONE job -- there is no need to chain submissions.
#
# Submit:  sbatch scripts/jobs/epoch_sweep_sxr.sbatch
# Probe:   EPOCHS=20 EVAL_EVERY=5 sbatch scripts/jobs/epoch_sweep_sxr.sbatch   # size it FIRST
# Watch:   myjobs ;  tail -f xfel-epoch-sweep_<jobid>.log
# Read:    seconds_per_epoch is in $MEASURE/train/scalars.json
# Restart clean: delete $CKPT before submitting, or the run resumes mid-sweep.
#
#SBATCH --job-name=xfel-epoch-sweep
#SBATCH --partition=ampere
#SBATCH --account=ad:ard-online
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=36:00:00          # ~20 h for 10k epochs + headroom; max allowed is 100:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.log
set -euo pipefail

EPOCHS="${EPOCHS:-10000}"
EVAL_EVERY="${EVAL_EVERY:-25}"
# Chronological validation block carved off the END of the train block. The epoch curve is scored
# on THIS, not on test -- choosing an epoch count off the test curve is selection on the block you
# then report, and the number comes out optimistically biased. 0.2 of train = 16% of the cell.
VAL_FRACTION="${VAL_FRACTION:-0.2}"

# ⚠⚠ AN INHERITED XFEL_HOME IS DELIBERATELY IGNORED.
# `sbatch` exports the submitting shell's environment by default, and this account's profile sets
# XFEL_HOME=.../mamais/xfel -- the CONTINUAL-LEARNING project this repo was forked from, which
# CLAUDE.md says must not be read, cited or written from here. A `${XFEL_HOME:-default}` fallback
# would therefore NEVER fire and this job would silently train the wrong tree's code. So the home
# is taken from XFEL_STATIC_HOME (a name nothing else sets) or the hardcoded path, and the
# inherited value is overwritten rather than consulted.
XFEL_STATIC_HOME="${XFEL_STATIC_HOME:-/sdf/group/cds/sw/epics/users/mamais/xfel-static}"
export XFEL_HOME="$XFEL_STATIC_HOME"
export XFEL_DATA_ROOT="${XFEL_DATA_ROOT:-/sdf/group/cds/sw/epics/users/mamais/data_samples}"
export PYTHONUNBUFFERED=1

if [ ! -d "$XFEL_HOME" ]; then
  echo "FATAL: XFEL_HOME=$XFEL_HOME does not exist." >&2
  echo "       Set XFEL_STATIC_HOME=<path> if this repo's checkout lives elsewhere." >&2
  exit 2
fi
# Prove this is the STATIC tree, not the CL one. `measure/` exists only here (added 2026-08-18)
# and `train/continual/` exists only there (removed by the static conversion). Checking both means
# neither a stale path nor a half-finished sync can put this job on the wrong code.
if [ ! -f "$XFEL_HOME/src/xfel/measure/recorder.py" ] || [ -d "$XFEL_HOME/src/xfel/train/continual" ]; then
  echo "FATAL: $XFEL_HOME is not the xfel-static tree." >&2
  echo "       expected src/xfel/measure/recorder.py to exist and src/xfel/train/continual to be absent." >&2
  echo "       Refusing to run -- this job must never touch the continual-learning project." >&2
  exit 2
fi
if [ ! -f "$XFEL_HOME/xfel_venv/bin/activate" ]; then
  echo "FATAL: no venv at $XFEL_HOME/xfel_venv. Compute nodes have no internet -- create it on a" >&2
  echo "       login node first (pip install -e '.[data,model,viz]' && pip install pytest pyarrow)." >&2
  exit 2
fi

# TAG names the checkpoint + measurement directories. It defaults to the epoch budget, so separate
# budgets are separate independent runs. Override it to SHARE a checkpoint across budgets:
#
#   TAG=sweep EPOCHS=1000  sbatch ...   # trains 1..1000, dumps, stops
#   TAG=sweep EPOCHS=5000  sbatch ...   # RESUMES at 1000, trains to 5000, dumps
#   TAG=sweep EPOCHS=10000 sbatch ...   # RESUMES at 5000, trains to 10000, dumps
#
# That chain costs 10,000 epochs total, not 16,000, and yields three separate dumps. ⚠ Each leg
# overwrites $MEASURE, so copy or rename the dump between legs if you want to keep all three.
# ⚠ A resumed leg does not reproduce an uninterrupted run bit-for-bit: the checkpoint carries
# (model, optimizer, epoch, history) but NOT the RNG state, so the dropout stream restarts. That is
# a different draw from the same distribution, not a different experiment -- but say so if asked.
TAG="${TAG:-sxr_sase_e${EPOCHS}}"
CKPT="$XFEL_HOME/checkpoints/epoch_sweep/$TAG"
MEASURE="$XFEL_HOME/measurements/epoch_sweep/$TAG"
PLOTS="$XFEL_HOME/plots/epoch_sweep/$TAG"

source "$XFEL_HOME/xfel_venv/bin/activate"
cd "$XFEL_HOME"

echo "=== $(date '+%F %T') | host=$(hostname) | requeue #${SLURM_RESTART_COUNT:-0} ==="
echo "=== home=$XFEL_HOME  epochs=$EPOCHS  eval_every=$EVAL_EVERY  ckpt=$CKPT ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# --measure is what makes this job worth running. Without it every per-epoch training loss is
# computed and dropped, and the sweep returns one endpoint instead of a curve.
#   $MEASURE/train/series/train_loss.*                   one row per epoch, all of them
#   $MEASURE/train/series/holdout_{epoch,rmse,mae,r2,..} the holdout curve
#   $MEASURE/train/tables/holdout_residuals.*            every held-out row, with timestamps
#   $MEASURE/train/scalars.json                          aggregates + full provenance
# The dump is written on COMPLETION. Mid-run, the curves live in $CKPT (model checkpoint carries
# the training history; the _holdout.json sidecar carries the holdout curve) -- so an interrupted
# run loses neither, but do not wait for files under $MEASURE to appear as it goes.
xfel train static-sxr-v2 --env s3df \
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

echo "=== $(date '+%F %T') | epoch sweep complete: $MEASURE ==="
