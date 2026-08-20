#!/bin/bash
# CAMPAIGN WALK-FORWARD (2026-08-11) -- does one XLEAP campaign's model survive to the next?
#
# WHY. A rare mode is not delivered continuously, so a time percentile and a fixed ROW cadence both
# cut somewhere with no operational meaning: 99.1% of taper-confirmed XLEAP sits in five months, and
# 500 rows spans a median 132 min but a p90 of ~5 days. A CAMPAIGN is a real event -- set up, tune,
# run, tear down -- so "does last campaign's model work on the next one" IS the deployment question,
# and both sides of that split are dense enough to score.
#
# THE CAMPAIGNS ARE MEASURED, NOT ASSUMED. Cut from delivery gaps by `era_labels` (>30 d, the same
# construct as eras -- a second gap rule would be a second unpinned definition of "contiguous").
# Verified locally against the confirmed-xleap timestamps before this job was written:
#
#     campaign 0  2022-02-17..2022-05-30   10,222 rows   Cu
#     campaign 1  2025-05-05..2025-06-23   28,893 rows   SC
#     campaign 2  2025-10-23..2025-11-16   32,597 rows   SC
#     campaign 3  2026-05-14..2026-06-22   13,432 rows   Cu
#
#     pair 0   train 10,222 -> test 28,893   gap 1071 d   ⚠ crosses Cu->SC AND the LCLS-II dark period
#     pair 1   train 39,115 -> test 32,597   gap  122 d   ⭐ SAME MACHINE -- the clean test
#     pair 2   train 71,712 -> test 13,432   gap  180 d   ⚠ crosses SC->Cu
#
# ⭐⭐ READ PAIR 1 FIRST AND ON ITS OWN. It is the ONLY boundary that does not also change the
# accelerator, so it is the only one where a failure can be attributed to the campaign rather than to
# the machine. Pairs 0 and 2 confound the two by construction and must never be averaged with it.
# The gap-based cut also absorbs the thin months into their neighbouring campaign (2025-05 into
# campaign 1, 2025-11 into campaign 2), so nothing is discarded for being sparse.
#
# ARMS -- three per pair, per cell:
#     frozen      fit on campaign i           -> predict i+1     the transfer question
#     cumulative  fit on campaigns 0..i       -> predict i+1     does older history still help?
#     rolling     refit inside campaign i+1   (w=500, r=200)     the within-campaign cadence floor
# Matched-freshness references (blocked level, tuned rolling mean, persistence) are computed
# READER-SIDE from the dumps, so they cost nothing here.
#
# PRE-STATED READINGS:
#   C1  frozen beats the blocked level on campaign i+1  => a campaign model TRANSFERS; the controls
#       carry signal across a setup/teardown boundary. On PAIR 1 this is the headline.
#   C2  frozen collapses while rolling works            => campaigns do NOT transfer; it is cadence
#       again and the operational answer is "refit on arrival", not "train once per campaign".
#   C3  cumulative > frozen  => history accumulates, old campaigns still help.
#       cumulative ~ frozen  => only the most recent campaign carries information.
#   C4  SASE CONTROL, and it is the point of running sase at all: sase is delivered continuously, so
#       if the campaign is specifically the right unit for a RARE mode, the two cells must behave
#       DIFFERENTLY across these cuts. If they behave the same, "campaign" is just another word for
#       "time" and the framing buys nothing -- report that outcome, it is informative either way.
#
# ⚠ NOT paired with drift-triggered retraining, deliberately. That half was measured and lost (D-11:
# fixed cadence beats the drift trigger; D-6: the detector fires on loss spikes and the retrains
# wander). This carries the PARTITION forward, not the trigger.
#
# ⚠ Uses the TAPER recipe, so xleap here means scheduled AND taper-confirmed AND delivered. On the
# calendar-only label the campaign structure is different and the comparison would not be the one
# described above.
#
# ⚠ BEFORE SUBMITTING:
#     .venv/bin/python scripts/probes/probe_campaign_walkforward.py --check
#
# NOT REGISTERED: own output dir. Never overwrite plots/class_vs_cadence_* or a registered dir.
#
# Submit:  sbatch scripts/jobs/probe_campaign_walkforward.sbatch
#
#SBATCH --job-name=xfel-campaign-walkforward
#SBATCH --partition=milano
#SBATCH --account=ad:ard-online
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.log
set -euo pipefail

export XFEL_HOME=/sdf/group/cds/sw/epics/users/mamais/xfel
export XFEL_DATA_ROOT=/sdf/group/cds/sw/epics/users/mamais/data_samples
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

source "$XFEL_HOME/xfel_venv/bin/activate"
cd "$XFEL_HOME"

echo "=== $(date '+%F %T') | host=$(hostname) | cpus=${SLURM_CPUS_PER_TASK:-?} | CAMPAIGN walk-forward ==="

python scripts/probes/probe_campaign_walkforward.py \
  --recipe continual-sxr-v2-taper \
  --env s3df \
  --kind gbt \
  --out "$XFEL_HOME/plots/campaign_walkforward"

echo "=== $(date '+%F %T') | campaign walk-forward complete ==="
