#!/bin/bash
# Is it SAFE to enable use_taper on the SXR v2 corpus -- and what would it change?
#
# WHY. use_taper was lost in a 2026-07-27 revert done for an unrelated reason (protecting v1's
# committed 0.142) and never reinstated when continual_sxr_v2.yaml was created two days later. So
# every SXR xleap number to date -- the registered grid, D-4, D-9, D-10, D-11, D-13, the raw rerun --
# is on a cell labelled `scheduled AND delivered > 0.05 mJ` with NO beam confirmation at all. The
# K-taper detector (dK >= 4*rho over >= 4 consecutive undulators) has never run on this corpus.
#
# Nicholas decided 2026-08-09 to turn it back on: the gated-XLEAP conjunction stands as designed
# (decisions.md 2026-07-21, "if it isn't scheduled it doesn't happen").
#
# ⛔ THIS PROBE MUST RUN FIRST, AND IT CHANGES NOTHING. The detector reads USEG:UNDS:<seg>:KAct. If
# those columns are dark for part of the 19-month span, every scheduled-xleap row in that stretch
# fails confirmation and is DEMOTED TO SASE -- silently manufacturing the inverse of the error we
# are fixing, worst exactly where the archiver was thinnest. Measure, then decide.
#
# PRE-STATED READINGS, fixed before the run:
#   * K coverage >= 95% of DELIVERED rows in every populated month => safe to enable outright.
#   * Any populated month below that => enable, but put that span in DataConfig.exclusion_windows
#     and report the excluded rows in every downstream table.
#   * The demotion rate on scheduled-xleap rows IS the change in cell population -- that number
#     decides whether the relabel is a refinement or a different experiment.
#   * If the CONFIRMED rows are dim and the DEMOTED rows bright, the old cell was diluted by tuning
#     delivery and the write-up's referent changes from "the XLEAP mode" to "sparse-delivery shifts".
#   * Era-0 momentum unimodal at 3.5-4.0 GeV => era 0 is single-machine (SC). A high-GeV lobe =>
#     era 0 mixes machines and pin_machine is wrong there too, not only post-restart.
#
# CONFIRMED BY A HUMAN 2026-08-10: the SC linac was OFF for May-June 2026 (copper only), and SC was
# running Oct-Dec 2025. So the post-restart block IS a different accelerator. This probe settles the
# one remaining ambiguity -- whether SXR delivery in era 0 was SC-ONLY or mixed.
#
# Read-only: no relabel, no fit, no write to any registered directory. CPU-only; one prep pass, so
# minutes not hours -- the cost is dominated by reading the consolidated cache.
#
# ⚠ BEFORE SUBMITTING run the one-second import check:
#     .venv/bin/python scripts/probes/probe_taper_coverage.py --check
#
# Submit:  sbatch scripts/jobs/probe_taper_coverage.sbatch
#
#SBATCH --job-name=xfel-taper-coverage
#SBATCH --partition=milano
#SBATCH --account=ad:ard-online
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=04:00:00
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

echo "=== $(date '+%F %T') | host=$(hostname) | cpus=${SLURM_CPUS_PER_TASK:-?} | taper coverage ==="

python scripts/probes/probe_taper_coverage.py \
  --recipe continual-sxr-v2 \
  --env s3df \
  --out "$XFEL_HOME/plots/taper_coverage"

echo "=== $(date '+%F %T') | taper coverage complete ==="
