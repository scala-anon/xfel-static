#!/bin/bash
# Verify a source=archiver pull can actually reach the MEME appliance from a compute node --
# the gate before building the SXR archiver-pull arm. Runs the live probe on `milano` (the same
# partition the real pull job would use), NOT an interactive login node, since reachability can
# differ between them.
#
# It does a bounded 6h fetch of MPS:UNDS:3500:SXRSS_MODE (the SXR seeding mode PV), so a green
# result also confirms Ernest's PV is archived. Reads nothing from the pickle cache.
#
# Submit:   sbatch scripts/jobs/probe_archiver.sbatch
# Watch:    myjobs ;  tail -f xfel-probe-archiver_<jobid>.log
# Read the result line:  grep -E 'archiver' xfel-probe-archiver_*.log
#
#SBATCH --job-name=xfel-probe-archiver
#SBATCH --partition=milano
#SBATCH --account=ad:default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.log
set -euo pipefail

export XFEL_HOME=/sdf/group/cds/sw/epics/users/mamais/xfel
export XFEL_DATA_ROOT=/sdf/group/cds/sw/epics/users/mamais/data_samples

source "$XFEL_HOME/xfel_venv/bin/activate"
cd "$XFEL_HOME"

echo "=== $(date '+%F %T') | host=$(hostname) | requeue #${SLURM_RESTART_COUNT:-0} | archiver probe ==="

# No recipe on purpose: this job only cares about the `archiver` line. `|| true` keeps the
# unrelated data/calendar checks (e.g. no SXR pickle yet) from failing the job -- read the
# verdict from the printed line: ✓ reachable / ⚠ meme absent / ✗ present-but-unreachable.
xfel doctor --env s3df --probe-archiver || true

echo "=== $(date '+%F %T') | probe complete ==="
