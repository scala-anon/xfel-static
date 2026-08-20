#!/bin/bash
# Print the comma-separated Slurm array task indices whose gamma_grid_result.json is MISSING (task
# preempted / not yet complete), so the gamma grid can be re-submitted with ONLY the failed cells:
#
#   sbatch --array=$(bash scripts/jobs/gamma_grid_missing.sh) scripts/continual_sxr_v2_gamma_grid_array.sbatch
#
# A task writes its JSON atomically at the very end, so a PRESENT json == that (seed, start) cell
# completed; a preempted task leaves none (never a torn file). Prints nothing when the grid is whole
# (an empty --array is a no-op, so the resubmit above is safe to run even when done).
#
# Task index -> cell: seed_idx = task/4, start_idx = task%4  (5 seeds x 4 starts = tasks 0..19),
# matching continual_sxr_v2_gamma_grid_array.sbatch. Root defaults to the grid plots dir.
set -euo pipefail
ROOT="${1:-plots/continual_sxr_v2_gamma_grid}"
STARTS=(0 0.25 0.5 0.75)
missing=()
for t in $(seq 0 19); do
  si=$(( t / 4 )); fi=$(( t % 4 )); f=${STARTS[$fi]}
  [[ -f "$ROOT/s${si}_f${f}/gamma_grid_result.json" ]] || missing+=("$t")
done
(IFS=,; echo "${missing[*]}")
