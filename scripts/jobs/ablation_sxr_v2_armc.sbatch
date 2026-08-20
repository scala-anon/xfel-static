#!/bin/bash
# D-9: does per-mode conditioning WORK -- or does only OUR WAY of delivering it fail?
#
# THE QUESTION THIS SETTLES. The project's claim is that mode-aware conditioning is a viable
# methodology for an FEL surrogate, and the test case is xleap, which nobody has modelled. Three
# separate measurements say our SHARED-TRUNK realisation of it does not work, while a FULLY SEPARATE
# per-mode model does:
#   frozen-aware probe (5 seeds x 2 starts) -- per-mode HEADS over a shared trunk are WORSE than one
#     pooled head: sase +11.4%, xleap +0.9% (winning 6/10 = a coin flip). Not "architecture cleared".
#   D-4 -- the mode FLAG on the input beats per-mode heads on both cells (-13% / -21%).
#   GBT yardstick -- ONE REGRESSOR PER CELL, causally refit, on the SAME controls-only features,
#     beats a TARGET-HISTORY climatology on xleap by +0.151 CRPS while tying on sase (-0.043).
# So: full separation works, full pooling with a flag works, and split-heads-on-a-shared-trunk --
# precisely what we shipped -- is the worst of the three. On an imbalanced corpus (xleap ~8% of rows)
# the rare head is starved of rows AND gradient steps while the trunk is dominated by sase.
#
# ARM C is the NN analogue of that per-cell GBT: own trunk, own head, that cell's rows only. If it
# recovers the GBT's xleap advantage, the methodology claim is demonstrated with our own model class
# and the negative becomes properly located -- conditioning is sound, our delivery of it was not.
#
# THE CONFOUND THIS CONTROLS, and it is the whole reason the arm is worth running. A separate model
# sees only its cell's rows, so at equal EPOCHS xleap would take ~8% of the optimizer steps arms A/B
# get -- and "separation is worse" would really mean "separation was trained 12x less". Arm C
# therefore matches STEPS, not epochs (each cell's epoch count scaled by how much smaller its block
# is). D-3 hit this same trap on the learning curve; same fix.
#
# PRE-STATED EXPECTATIONS, so nothing can be rationalised afterwards:
#   arm C beats A and B on xleap  -> full separation is the right delivery for a rare mode; this is
#                                    the positive result and the paper's methods claim
#   arm C ~ A and B on xleap      -> the NN cannot reach what the GBT reaches on these features; the
#                                    gap is MODEL CLASS, not conditioning, and the honest next step
#                                    is a tabular/boosted surrogate, not more NN conditioning
#   arm C worse on sase           -> EXPECTED and not a failure: sase is data-limited (GBT -0.043),
#                                    so separation only costs it the pooled rows it was benefiting from
#
# NOT REGISTERED: own output dir. Arms A and B are appended-to, not changed -- arm C reseeds per cell
# and runs last, and a test pins that A/B come back bit-for-bit (the golden test depends on it).
#
# subsample_step=5 matches the registered grid AND hits the ingest cache it already built.
#
# Submit:  sbatch scripts/jobs/ablation_sxr_v2_armc.sbatch
# Then:    .venv/bin/python scripts/readers/plot_mode_ablation.py
#
#SBATCH --job-name=xfel-ablation-armc
#SBATCH --partition=ampere
#SBATCH --account=ad:ard-online
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.log
set -euo pipefail

export XFEL_HOME=/sdf/group/cds/sw/epics/users/mamais/xfel
export XFEL_DATA_ROOT=/sdf/group/cds/sw/epics/users/mamais/data_samples
export PYTHONUNBUFFERED=1

source "$XFEL_HOME/xfel_venv/bin/activate"
cd "$XFEL_HOME"

echo "=== $(date '+%F %T') | host=$(hostname) | arm C: fully separate per-mode models (D-9) ==="

xfel ablation ablation-sxr-v2 --env s3df \
  --seeds 5 \
  --plots "$XFEL_HOME/plots/ablation_sxr_v2_armc" \
  --set data.pickle_dir="$XFEL_DATA_ROOT" \
  --set data.subsample_step=5 \
  --set data.save_pickle=true \
  --set data.pickle_output_dir="$XFEL_HOME/cache"

echo "=== $(date '+%F %T') | arm C ablation complete ==="
