#!/bin/bash
# Scheduled(calendar) vs delivered(beam) mode cross-tab on the HXR corpus -- the label-fusion
# "why single-source tags fail" figure (plan step 2). CPU-only (label + taper + crosstab, no
# training), so it runs on milano, not the contended GPU queue.
#
# Reuses the SAME cache the training jobs built (cache_hxr_archiver_x_pkl_sub10.pkl); labels every
# row with calendar mode + delivery gate + taper (use_taper is forced on inside run_fusion), then
# cross-tabs scheduled vs beam-truth mode and writes an annotated heatmap.
#
# Submit:   sbatch scripts/jobs/fusion_hxr.sbatch
# Watch:    myjobs ;  tail -f xfel-fusion-hxr_<jobid>.log
# Pull the heatmap back to the laptop:  xpull   (-> ~/xfel/plots/fusion_hxr/fusion_hxr.png)
#
#SBATCH --job-name=xfel-fusion-hxr
#SBATCH --partition=milano
#SBATCH --account=ad:default
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.log
set -euo pipefail

export XFEL_HOME=/sdf/group/cds/sw/epics/users/mamais/xfel
export XFEL_DATA_ROOT=/sdf/group/cds/sw/epics/users/mamais/data_samples

source "$XFEL_HOME/xfel_venv/bin/activate"
cd "$XFEL_HOME"

echo "=== $(date '+%F %T') | host=$(hostname) | requeue #${SLURM_RESTART_COUNT:-0} | fusion HXR ==="

# Same cache flags as the k-fold/continual jobs so this reads cache_hxr_archiver_x_pkl_sub10.pkl
# in seconds. --plots writes the heatmap under $XFEL_HOME/plots/fusion_hxr.
xfel fusion sase-hxr --env s3df \
  --plots "$XFEL_HOME/plots/fusion_hxr" \
  --set data.subsample_step=10 \
  --set data.save_pickle=true \
  --set data.pickle_output_dir="$XFEL_HOME/cache"

echo "=== $(date '+%F %T') | fusion complete ==="
