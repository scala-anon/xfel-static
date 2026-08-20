#!/bin/bash
# THE RAW-TARGET RERUN (2026-08-09) -- the whole critical path in one CPU job.
#
# WHY IT EXISTS. Every result in this project was scored against a WINSORIZED target.
# `clip_outliers_iqr` clipped the TARGET with Tukey fences fit on the FULL frame (train+holdout)
# BEFORE the split, so every y_true was capped at 0.859267 mJ:
#
#     holdout rows pinned at the ceiling :  sase 24.15% (72,268)  |  xleap 8.88% (2,459)
#     era 0                              :  sase 0%               |  xleap 0%
#     post-shutdown                      :  sase 40.1%            |  xleap 11.8%
#
# A level-tracking arm earns EXACT ZERO ERROR on a censored row, so the censoring inflated precisely
# the arms under comparison. Era 0 has zero censored rows and is the only clean slice; every
# whole-holdout and post-shutdown number in the project is provisional until this run lands.
#
# WHAT CHANGES vs probe_class_vs_cadence.sbatch:  --raw  (data.clip_targets=false) and --arms full.
# NO validity cap is applied in prep. The cap is made NON-LOAD-BEARING instead: the reader recomputes
# every metric at {none, 0.859267, 4.3, 10, 20} mJ from the dumps with no refits, so a physically
# motivated cap is a reported SENSITIVITY rather than a baked-in assumption. That also keeps this job
# independent of the unresolved "was the 2026 SXR beam the copper linac?" question -- which a human
# must answer before any label, machine tag, or cap is treated as truth.
#
# ⛔ DO NOT substitute a quantile fence fit on a block. Train-only p99.9 = 3.11 mJ and drops 9.35% of
# the sase holdout, because the post-restart regime is out of the fit block's range BY CONSTRUCTION.
# That is the original bug wearing a quantile.
#
# ARMS -- three 1-D sections through the registered point (w=500, refit=200), not the cube:
#   cadence baseline  {gbt,mlp}_once                       the fit-once end of the cadence axis
#   window sweep      {gbt,mlp} x w in {500,2000,10000}    B2: was the xleap class effect small-n?
#   cadence dose      {gbt,mlp} x refit in {50,200,1000}   B4: B predicts monotone decay w/ staleness
#   seed spread       {gbt,mlp} x 3 seeds                  B3: is +0.311 resolvable at one seed?
#   tuned small-n MLP lbfgs + strong L2                    misconfigured, or genuinely losing?
# 17 arms on sase, 15 on xleap (the shared registered point is fitted once).
#
# ⚠ COLD-START CONSTRAINT, the reason xleap stops at w=2000: `fit_rolling` leaves [0, window) NaN and
# xleap era 0 is ~6,877 rows, so w=10000 would leave ZERO era-0 coverage. Era 0 is the uncensored
# slice; losing it defeats the rerun. The reader reports era-0 as N/A for any w >= the era length and
# never lets a whole-holdout number stand in for an era-0 one.
#
# PRE-STATED READINGS (fixed here, evaluated mechanically by the reader, so nothing is adjudicated
# after the numbers are visible):
#   B1  claim B survives iff the cadence effect still dwarfs the class gap at matched cadence on
#       sase, on raw targets, in MAE as well as R^2.
#   B2  MLP within ~0.1 of GBT at w >= 2000 => xleap class effect was a small-n artefact.
#   B3  xleap mlp_rolling seed sd >~ 0.15 => +0.311 is unresolvable at one seed; stop quoting it.
#   B4  monotone degradation over refit {50,200,1000} => B's mechanism holds; flat => it breaks.
#   xleap: the surviving claim is vs the BLOCKED LEVEL (+0.454 all / +0.315 era 0). It survives iff
#       that margin holds on raw targets WITH era-0 coverage intact, CI excluding zero at every
#       block size {200,500,1000}.
#   ⚠⚠ sase: THE RETRACTION CANNOT REVERSE. It rests on two legs and only one is censored --
#       (1) the whole-holdout tie 0.827 vs 0.828, censored, CAN flip; (2) the era-0 loss 0.729 vs
#       0.762 (P=0.995) plus only +0.004 over the blocked level, ZERO censored rows, CANNOT move.
#       Leg 2 IS the retraction. A post-shutdown sase win here is a NEW, DIFFERENT claim ("the
#       controls bridge post-restart staleness on sase too"), NOT a restored deployment-era model.
#
# FREE LABEL-SANITY LOGS (prep runs anyway):
#   1. BEND:DMPS:400:BACT split at the restart -- the row-level test of the machine-swap hypothesis.
#      Predicted in advance: SC values ~3.5-4.0 GeV before, copper values after.
#   2. What actually gates XLEAP: schedule -> K-taper detector -> the 0.05 mJ delivery floor, plus
#      the surviving xleap intensity distribution against the published ~0.02 mJ typical.
#      ⚠ SCOPE CORRECTION vs the job spec: `energy_unsteady` / `energy_implausible` CANNOT fire on
#      this corpus. They live only in taper.service.xleap_timeline (the SnapshotStore path); the
#      labeling path is fuse.label_archiver -> taper_label.add_taper_flag -> detect.lasing_mask,
#      which reads the undulator-K matrix and nothing else. So the worry that an SC-shaped momentum
#      band silently clears Run 26 copper rows to not-XLEAP does not apply to these labels.
#   3. The curation report (dropped columns + reasons), incl. whether the taper label's own PVs
#      survived curation.
#
# ⚠ BEFORE SUBMITTING run the one-second import + arm-list check:
#     .venv/bin/python scripts/probes/probe_class_vs_cadence.py --check --arms full
#
# CPU-only; both classes parallelise over independent refit blocks via joblib. The dominant term is
# the two sase w=10000 MLP arms, not the arm count.
#
# NOT REGISTERED: own output dir (registered dirs are immutable; a different prep is a different
# experiment, and this does NOT touch the registered 0/20 verdict).
#
# Submit:  sbatch scripts/jobs/probe_class_vs_cadence_raw.sbatch
# Read:    .venv/bin/python scripts/readers/plot_class_vs_cadence_raw.py --dir plots/class_vs_cadence_raw
#
#SBATCH --job-name=xfel-class-vs-cadence-raw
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

echo "=== $(date '+%F %T') | host=$(hostname) | cpus=${SLURM_CPUS_PER_TASK:-?} | RAW-TARGET rerun ==="

python scripts/probes/probe_class_vs_cadence.py \
  --recipe continual-sxr-v2 \
  --env s3df \
  --arms full \
  --raw \
  --out "$XFEL_HOME/plots/class_vs_cadence_raw"

echo "=== $(date '+%F %T') | raw-target rerun complete ==="
