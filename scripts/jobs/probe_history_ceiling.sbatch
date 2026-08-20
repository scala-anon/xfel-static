#!/bin/bash
# THE CEILING RUN (built 2026-08-11) -- what is achievable WITH recent pulse energy and the mode?
#
# ⚠⚠ THIS IS A MONITORING CONFIGURATION, NOT A CONTROL SURROGATE. Every arm with a history block
# consumes recently MEASURED pulse energy as an input. Such a model answers "what is the machine
# delivering next, given what it just delivered". It CANNOT answer "what happens if I set X to this
# other value" -- the setting has not been tried, so no recent measurement of it exists. This run
# establishes an UPPER BOUND and a REFERENCE POINT for the controls-only work in this project. It
# does not replace it and must not be written up as if it did. Say this in the caption of every
# figure that shows these numbers.
#
# WHY. Every arm in this project predicts intensity from machine CONTROL SETTINGS at the same
# instant as the target, and trivial references that consume recent measured energy beat all of them
# on both cells (persistence R^2 ~0.95-0.97 whole-holdout, a 200-row rolling mean 0.682/0.754 on
# xleap). The configuration the field actually deploys -- including the LUME continual-learning
# setup this repo forked from -- fits TO ENERGY, i.e. it has the readback. So a model given recent
# energy plus the mode should fit very well. This measures that, as a demonstration that the
# field-standard configuration produces a strong fit on this corpus.
#
# ARMS -- six feature sets x 2 cadences x 2 history scopes (+ a second model class on the primary
# pair). Mode has its OWN CONTROL; the project has already quoted one number with no control (the
# "GBT reframe", killed by D-10 the next day) and will not do it twice:
#     1 controls                machine settings only            <- the current project baseline
#     2 history                 recent energy only
#     3 history_controls        recent energy + settings
#     4 history_controls_mode   recent energy + settings + mode  <- 4 MINUS 3 IS THE MODE TEST
#     5 history_mode            recent energy + mode
#     6 controls_mode           settings + mode                  <- integrity, D-10 found it inert
# Arms 3 and 4 are fitted on IDENTICAL ROWS with IDENTICAL CODE and feature blocks that differ in
# exactly the two mode one-hot columns. Anything less and the comparison is unusable.
#
# HISTORY SCOPES, because scope is itself a confound for 4-vs-3:
#     hpool  history over the interleaved beamline stream (the last EM1K0 reading, any mode) --
#            physically what a monitor has.
#     hcell  history over that cell's own rows only -- stronger on the rare mode, but it encodes
#            mode identity into the features by construction.
#
# CAUSALITY. Every history feature at row t is built only from rows strictly earlier IN TIME, and no
# holdout label ever reaches a training row's features (the per-cell split cuts each cell at its own
# row-count boundary, so the xleap holdout opens ~5 weeks before the sase one -- a union-wide build
# would leak while still looking causal). Guaranteed in xfel.evaluate.history, pinned by
# tests/test_history_features.py, and re-asserted by --check on the submitting machine.
#
# TARGET: raw / uncensored (data.clip_targets=false, no validity cap), as in the 2026-08-09 rerun.
# RECIPE: continual-sxr-v2-taper, so the xleap cell is BEAM-CONFIRMED rather than calendar-only.
#
# ============================ PRE-STATED READINGS (fixed before any number is visible) ===========
# H1  CEILING EXISTS. gbt_rolling_history_controls_hpool era-0 R^2 exceeds gbt_rolling_controls by
#     >= +0.30 on both cells => recent energy is the dominant input and the field-standard
#     configuration fits this corpus well. If it does NOT, stop: suspect the feature construction
#     (check the causality self-check and the dt_prev_min spans) before reading anything else.
#
# H2  ***THE HEADLINE: 4 vs 3.*** delta R^2 = history_controls_mode - history_controls, era 0, per
#     cell, moving-block bootstrap at blocks {200, 500, 1000}.
#     H2a  delta >= +0.02 AND the CI excludes zero at EVERY block size  => mode conditioning earns
#          its keep once history is present. That would be the FIRST configuration in this project
#          where it does, and it must be reported as holding IN A MONITORING CONFIGURATION ONLY.
#     H2b  |delta| < 0.02, or the CI spans zero at any block size       => mode is inert here too,
#          consistent with D-4 / D-9 / D-10. REPORT THIS AS A FINDING, not as an omission, and do
#          not present the ceiling number as if mode had contributed to it.
#     H2c  delta <= -0.02 with the CI excluding zero                    => mode actively HURTS, as
#          per_mode did in D-10 (-0.058 on xleap). Also a finding; report it.
#     ⚠ The 0.02 floor is a MATERIALITY threshold, not a significance one. A significant delta below
#     it is "detectable but operationally negligible" and must be described in exactly those words.
#
# H3  CORROBORATION: 5 vs 2 (history_mode - history) points the same way as H2 => the verdict is
#     about mode, not about an interaction with the controls block. Opposite directions => report
#     both and claim neither.
#
# H4  SCOPE CONTROL, and it bounds H2. XLEAP is ~8% of delivery, so a pooled lag at an xleap row is
#     usually a SASE pulse. If H2's margin is large at hpool but ~0 at hcell, the flag was supplying
#     ROUTING ("whose history is this?"), not physics -- say so; never quote the pooled margin alone.
#
# H5  CADENCE vs FEATURES. D-11 established that refit cadence dwarfs model class for controls-only
#     arms. If history features close most of the once<->rolling gap for the same feature set, then
#     feeding the readback SUBSTITUTES for refitting -- an operationally useful result (refit rarely,
#     feed the monitor). If the gap survives, cadence is doing something the readback does not.
#
# H6  REFERENCES IN THE SAME TABLE, always: persistence, tuned rolling means (w = 200, 500) and the
#     matched-freshness blocked level. If the best history arm does not beat persistence, say so
#     plainly -- then the ceiling is a level-tracker and the model adds nothing on top of it. This
#     is the expected outcome on sase and it is not a failure of the run.
#
# H7  TRIPWIRE, NOT A RESULT. gbt_rolling_controls is the controls-only baseline refitted here on
#     the POOLED stream, so it will NOT equal the per-cell raw-rerun number exactly. If era-0 R^2
#     differs from that run by more than ~0.2, stop and diagnose the pooled fitting path -- that is
#     a plumbing signal, not science.
#
# H8  CAP INVARIANCE, free from the dumps: every conclusion above must hold at caps
#     {none, 0.859267, 4.3, 10, 20} mJ. If it does not, THAT is the finding and it gets reported,
#     not tuned away.
#
# FREE SANITY LINES (check these BEFORE any metric):
#   1. the taper relabel must reproduce 85,401 confirmed xleap rows; anything else means this is not
#      the relabel probe_taper_coverage.py previewed and nothing below is comparable.
#   2. every row window is printed in WALL-CLOCK MINUTES per cell (median / p90 / max). A row window
#      is not a time window -- 500 rows is ~46 min on sase and median ~2 h / p90 ~5 d on xleap.
#   3. holdout rows with non-finite history must be 0 (the job hard-fails otherwise).
#   4. the causality self-check line must read PASSED.
#
# NOT REGISTERED: own output dir, plots/history_ceiling. This does NOT touch the registered 0/20
# verdict and must never overwrite plots/class_vs_cadence*, plots/gbt_surrogate or any other run.
#
# ⚠ BEFORE SUBMITTING run the local preflight (one second, no corpus needed):
#     .venv/bin/python scripts/probes/probe_history_ceiling.py --check
#
# Submit:  sbatch scripts/jobs/probe_history_ceiling.sbatch
# Read:    .venv/bin/python scripts/readers/plot_history_ceiling.py --dir plots/history_ceiling
#
#SBATCH --job-name=xfel-history-ceiling
#SBATCH --partition=milano
#SBATCH --account=ad:ard-online
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=08:00:00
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
# Suppress sklearn's ConvergenceWarning. It is raised inside joblib WORKER PROCESSES, which do not
# inherit a filter set in the script, so this has to be an env var. It prints SIX lines per
# occurrence and produced ~300 of them (2,000 lines) that buried the results.
# ⚠ SUPPRESSED, NOT DISCARDED. The information it carries -- did the fit stop because it converged
# or because it ran out of iterations -- is now read from the fitted model's n_iter_ and printed
# per arm as "[N/M fits hit max_iter]", which is strictly more informative than the same sentence
# repeated 300 times. An arm that hit the cap is a real caveat; quote it in any write-up.
export PYTHONWARNINGS="ignore::UserWarning"

source "$XFEL_HOME/xfel_venv/bin/activate"
cd "$XFEL_HOME"

echo "=== $(date '+%F %T') | host=$(hostname) | cpus=${SLURM_CPUS_PER_TASK:-?} | CEILING run ==="

python scripts/probes/probe_history_ceiling.py \
  --recipe continual-sxr-v2-taper \
  --env s3df \
  --scopes hpool,hcell \
  --cadences once,rolling \
  --with-mlp \
  --out "$XFEL_HOME/plots/history_ceiling"

echo "=== $(date '+%F %T') | ceiling run complete ==="
