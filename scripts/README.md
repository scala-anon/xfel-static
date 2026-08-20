# scripts/ — index

Standalone scripts, not part of the importable `xfel` package. **Organized by kind**; the
investigation an entry belongs to is carried by its *stem*, so `probes/probe_history_ceiling.py`
and `readers/plot_history_ceiling.py` are the two halves of one thing.

| directory | n | what it holds |
|---|---|---|
| `jobs/` | 19 | `*.sbatch`, `*.sh` — the things you `sbatch` |
| `probes/` | 14 | `probe_*.py` — measurement logic; a job runs one of these |
| `readers/` | 24 | `plot_* print_* aggregate_* build_* converge_* gate_check_* interactive_*` — read a completed run out |
| `data/` | 6 | `pull_* repull_* validate_* inspect_*` + the PV list — corpus pulls and their validation |

Two run contexts:

- **`jobs/*.sbatch`** → SLURM on SLAC, inside `xfel_venv` (the `xa` env). Heavy/long/GPU work.
  Submit with `sbatch scripts/jobs/<job>.sbatch`; watch with `myjobs` / `tail -f xfel-*_<jobid>.log`.
- **`data/*.py` pulls and `probes/*.py`** → run interactively on **dev-epicsgw**
  (`ssh dev-epics` + `sourceepics`), the only host with the HTTP archiver. Analysis `.py`
  (`readers/`, `data/validate_*`, `data/inspect_*`) run under `xa`.

Nothing here runs locally against SLAC data.

⚠ **Tests load these by name, not by path.** `tests/conftest.py` exposes `script_path(name)` and
`load_script(name)`, which search the four directories. Add a script anywhere under `scripts/` and
a test can reach it; move one between directories and no test needs editing.

⚠ **Three probes import each other** (`probe_class_vs_cadence` is imported by
`probe_curation_retention`, `probe_history_ceiling` and `probe_campaign_walkforward`, so the
fitting code has exactly one definition). That works because every probe is in `probes/`. Keep it
that way.

---

## jobs/ — the things you sbatch

| Script | What it does |
|---|---|
| `build_cache.sbatch` | Builds the shared ingest cache on a CPU node. **Run FIRST**; the training jobs then read it in seconds. |
| `epoch_sweep_sxr.sbatch` | **Epoch sweep on the standard surrogate** (MultiTaskFELNet, recipe `static-sxr-v2`, cell `sase\|SXR\|SC`). Does the holdout still improve at 1000 / 5000 / 10000 epochs, or has it converged or turned back up? ⚠ **One run answers all three exactly** — `train_cell` is a plain sequential Adam loop with no LR schedule and no early stopping, so the model at epoch 1000 is identical whether `epochs` was 1000 or 10000; `--eval-every` puts the intermediate answers on the curve. ⚠ `training.scheduler` is declared in the schema and read by nothing — the LR is **constant**. Probe it first with `EPOCHS=20 EVAL_EVERY=5` to get `seconds_per_epoch` before sizing `--time`. |
| `ablation_sxr_v2.sbatch` | **D-4**: static mode-as-feature ablation on the v2 substrate (`ablation-sxr-v2`, 5 seeds) — arm A per-cell heads vs arm B one shared head + mode one-hot. Writes `ablation_result.json` (per-seed arm RMSEs) into `--plots`. |
| `ablation_sxr_v2_armc.sbatch` | **⭐ D-9 — the methodology test.** Adds **arm C: a completely separate model per cell** (own trunk, own head, that cell's rows only), so all three deliveries of "mode" are compared on identical rows. ⚠ Matches optimizer **STEPS, not epochs** — xleap is ~8% of rows, so at equal epochs a separate model gets ~8% of the updates and "separation is worse" would really mean "trained 12× less". Arms A/B come back bit-for-bit; a test pins it and the golden depends on them. |
| `probe_class_vs_cadence.sbatch` | **⭐ D-11 — model class vs refit cadence**, a 2×2 (GBT/MLP × fit-once/rolling) on identical rows. Verdict: **CADENCE** — an MLP on the GBT's schedule reaches 0.809 vs 0.827 (sase); a GBT fit once collapses to 0.094. CPU-only, ~11 min on 32 cores. |
| `probe_class_vs_cadence_raw.sbatch` | **⭐⭐ The raw-target rerun.** Same probe, `--arms full --raw`. Earlier results were scored against a **winsorized** target (24.15% of the sase holdout, 8.88% of xleap pinned at 0.859267 mJ; **0% in era 0**) — a level-tracker earns exact-zero error on a censored row, so the censoring inflated precisely the arms under comparison. `--raw` sets `data.clip_targets=false` and applies no validity cap in prep; the cap is made non-load-bearing by reader-side sensitivity instead. |
| `probe_class_vs_cadence_taper.sbatch` | The taper-labelled arm of the same probe. |
| `probe_history_ceiling.sbatch` | **⭐ The ceiling run.** ⚠⚠ **A monitoring configuration, not a control surrogate** — every arm with a history block consumes recently *measured* pulse energy at inference time, so it bounds what is achievable here and does not replace the controls-only work. Readings H1–H8 are pre-stated in the sbatch header. |
| `probe_curation_retention.sbatch` | The configuration-retention experiment: does keeping relative-IQR ("machine state") columns change the fit? Four variants — base / retain / momentum / indicator. |
| `probe_gbt_surrogate.sbatch` | **D-10** — promotes the GBT from yardstick to surrogate and tests whether the MODE earns its keep: pooled / flag / per_mode on identical rows. **`per_mode − pooled` IS the methodology result.** Needs the `[baselines]` extra. |
| `probe_campaign_walkforward.sbatch` | Walk-forward over campaigns: train on `[0..i]`, test on `i+1`. |
| `probe_taper_coverage.sbatch` | Taper-coverage probe — is it safe to enable `use_taper`? |
| `probe_walkforward_nn_gated.sbatch` | The gated walk-forward NN job. ⚠ **Its `python` line calls `probes/probe_walkforward_nn.py`, which is not in this repo** (see *Dangling references* below). |
| `probe_archiver.sbatch` | Archiver reachability/coverage probe as a batch job. |
| `train_sase_hxr.sbatch`, `train_sase_hxr_tracked.sbatch` | The HXR single-cell training runs (tracked = MLflow). |
| `ablation_hxr.sbatch`, `ablation_hxr_march.sbatch` | HXR-line ablations. |
| `fusion_hxr.sbatch` | Scheduled (calendar) vs delivered (beam) cross-tab on HXR. |
| `gamma_grid_missing.sh` | Emits the `--array` list of grid cells that have no output yet. ⚠ Names a `continual_*` array job that is not in this repo. |

**SXR is the deliverable; HXR is background.**

## probes/ — measurement logic

| Script | What it does |
|---|---|
| `probe_class_vs_cadence.py` | The 2×2 fit engine (GBT/MLP × fit-once/rolling) plus the free label-sanity logs. **Imported by three sibling probes** so the fitting code has one definition — never copy `fit_once` / `fit_rolling`. ⚠ The rolling arms train on PAST holdout rows only (row *t* from rows < *t*): ordinary online learning, and the asymmetry vs the fit-once arms IS the thing under test. |
| `probe_history_ceiling.py` | Six feature sets × 2 cadences × 2 history scopes, plus a tuned lbfgs MLP. **Mode has its own control** (`history_controls_mode` minus `history_controls` on identical rows, blocks differing in exactly the two mode one-hot columns). **Strict causality**: every feature at row *t* comes from strictly earlier rows, and no holdout label reaches a training row's features — both guarantees live in `xfel.evaluate.history`, are pinned by `tests/test_history_features.py`, and are re-asserted by `--check`. |
| `probe_curation_retention.py` | Runs the four retention variants and dumps per-row results. Imports `probe_class_vs_cadence` for the fitting code. |
| `probe_gbt_surrogate.py` | D-10's three arms. Dumps **per-row predictions** per arm per cell, so era-splitting afterwards is free. ⚠ The rolling window is a fixed number of ROWS, so per_mode's xleap window spans ~12× more wall-clock than pooled's — inherent to per-mode modelling of a rare mode; report it with the result. |
| `probe_campaign_walkforward.py` | Campaign-level walk-forward pairs. Imports `probe_class_vs_cadence`. |
| `probe_taper_coverage.py` | Per-row taper-flag coverage for the xleap cell. |
| `probe_prepare_stages.py` | Row counts at every prepare stage — the probe that root-caused the calendar-coverage bug (the machine tag dropped calendar-uncovered rows). |
| `probe_curation_columns.py` | Which input columns survive curation, and why (low-variance drops). |
| `probe_v2_data_span.py` | Confirm the time span actually reaching training for a recipe. |
| `probe_target_trajectory.py` | Full 2022→2026 target trajectory per cell + the holdout boundary (npz per cell) — the substrate for the timeline figures. |
| `probe_sxr_features.py` | Archiver-verify every PV in `FEATURE_SETS["SXR"]`. The source of the asserted 280-PV set. |
| `probe_sxr_beamcode_pvs.py` | Verify the corrected beam-code-2 RF/BLEN PVs across the real xleap months (GMD as beam witness). |
| `probe_em1k0_target.py` | Pin the SXR **target** `EM1K0:GMD:HPS:milliJoulesPerPulse` archiver timeline month-by-month — first-archived boundary + interior gaps. Answers "which months have a usable label". |
| `probe_gamma_tol.py` | Convert the registered RMSE tolerance between scaled and physical units. |

## readers/ — read a completed run out

| Script | What it does |
|---|---|
| `print_metrics_table.py` | **⭐ The plain metrics table — R², MSE, RMSE, MAE per model, in mJ.** Numbers in this repo live in three unit systems (grid = mJ, ablation + GBT probe = min-max, baselines = gamma scale-only) and have been compared as if they were one. This converts everything to mJ first, fitting the scaled→mJ map against a dump rather than assuming it. Reports whole-holdout **and era-0** (the deployment case). |
| `plot_class_vs_cadence_raw.py` | **Where every slicing decision lives.** All of it is a function of `(ts, y_true)` + a prediction vector, so era split, cap sensitivity, baseline retuning and significance are free and rerunnable without the cluster. Enforces three rules in code: **common mask**, **matched freshness** (the blocked level is the yardstick), and **a window is not a time** (every window reported in wall-clock minutes). Evaluates the pre-stated readings mechanically. Exercised end-to-end by `tests/test_class_vs_cadence_reader.py` against synthetic dumps. |
| `plot_class_vs_cadence.py` | D-11's 2×2 in R² (all / era 0 / post-shutdown) plus RMSE in mJ, as a slopegraph per cell × slice, so the cadence effect is the SLOPE and the class effect is the vertical gap. ⚠ Carries the reference that decides how D-11 reads: a 42-min causal rolling mean of the target on identical rows. |
| `plot_history_ceiling.py` | The ceiling table (every arm × all/era-0/post, R² + MAE in mJ) with persistence, tuned rolling means and the matched-freshness blocked level **in the same table**; the 4-vs-3 mode test as a **difference with a moving-block bootstrap**. Distinguishes **UNMEASURABLE (too few rows to score a block) from INERT (CI spans zero)** — the two must never share words. |
| `build_history_figs.py` | Builds the history-ceiling report figures. |
| `plot_curation_retention.py` | Reads the retention probe's per-row dumps into the readings JSON + figure. |
| `plot_mode_ablation.py` | **D-4** figure + table: per-mode heads vs one head + mode one-hot, trivial baselines drawn. Prefers `ablation_result.json`; falls back to parsing the SLURM log. `XFEL_ABL_DIR` overrides. |
| `plot_walkforward_nn.py` | Implements the walk-forward job header's **pre-stated reading** — `verdict()` is pinned by `tests/test_walkforward_nn_reader.py` against synthetic legs sitting exactly on each boundary. |
| `plot_tuning_screen.py` | Reads a tuning screen's `gamma_grid_result.json` files. A screen is a ranking, not a result: one seed cannot separate an effect from seed noise. |
| `gate_check_gamma_family.py` | Conditional-family check — is the per-cell target conditionally gamma. |
| `plot_calibration_coverage.py` | Coverage of the predictive interval against nominal. |
| `plot_era_aware.py` | Era-split reader. |
| `plot_lag_correlation.py` | **D-2**: prediction-vs-measurement correlation across time offsets, and the per-delivery-stretch correlation distribution. |
| `plot_train_vs_holdout.py` | **D-1**: train-block vs holdout error per regime/cell. |
| `interactive_quantile_plots.py` | npz → zoomable stacked HTML (raw points · rolling mean · model · band). Screenshot for figures. |
| `converge_seed_plots.py` | Faceted per-seed convergence plots. |
| `plot_selection_effect.py`, `plot_retrain_effect.py`, `plot_head_forgetting.py`, `plot_adaptation_dose.py`, `plot_ewc_force.py`, `plot_holdout_trajectory.py`, `plot_learning_curve.py`, `aggregate_seed_diags.py` | **Orphaned readers** — see below. |

## data/ — corpus pulls and their validation

| Script | What it does |
|---|---|
| `pull_sxr_feat.py` | v2 1 Hz single-month feature pull → `sxr_1hz/sxr_1hz_<YYYY-MM>.pkl` + `.manifest.json`. Beam-code-corrected. Reads the PV list from `sxr_feature_pvs.txt` **in its own directory**. |
| `pull_sxr_campaign.py` | Resumable multi-month driver over `pull_sxr_feat.py` (derives xleap months from the calendar). Locates the puller **in its own directory**. |
| `sxr_feature_pvs.txt` | The PV list `pull_sxr_feat.py` reads — features, then the target on the last non-comment line. |
| `repull_mode_pvs.py` | Mode-state PV pull. **Off the critical path** (mode enums dead in the archiver since 2021). |
| `validate_1hz_month.py` | Validate a 1 Hz month pickle: schema/dtype + that both cells survive labeling. `--env` sets `paths.calendar_dir`. |
| `inspect_bsas_h5.py` | Inspect BSAS per-shot h5 layout (dataset names, time fields). |

---

## Dangling references (pre-existing, not introduced by the reorganization)

The 2026-08-18 continual-learning severance deleted the `continual_*` jobs and several probes, but
left the scripts that referenced them in place. A scan for `scripts/<name>` found these names with
no file behind them:

| referenced name | referenced from |
|---|---|
| `probe_walkforward_nn.py` | `jobs/probe_walkforward_nn_gated.sbatch` (its live `python` line) |
| `probe_walkforward_nn.sbatch` | `readers/plot_walkforward_nn.py` (header comment) |
| `plot_gbt_surrogate.py` | `jobs/probe_gbt_surrogate.sbatch`, `probes/probe_gbt_surrogate.py` |
| `probe_learning_curve.py` | `readers/plot_learning_curve.py` |
| `probe_holdout_trajectory_array.sbatch` | `readers/plot_holdout_trajectory.py` |
| `continual_sxr_seeds_array.sbatch` | `readers/aggregate_seed_diags.py` |
| `continual_sxr_v2_gamma_grid_array.sbatch` | `jobs/gamma_grid_missing.sh` |
| `continual_sxr_v2_gamma_grid_trace_array.sbatch` | `readers/plot_ewc_force.py` |
| `continual_sxr_v2_qdecile_seeds_array.sbatch` | `readers/gate_check_gamma_family.py` |
| `pull_sxr.py` | `src/xfel/doctor.py`, `recipes/xleap_sxr.yaml` |

**Orphaned readers.** `plot_selection_effect.py`, `plot_retrain_effect.py`,
`plot_head_forgetting.py`, `plot_adaptation_dose.py`, `plot_ewc_force.py`,
`plot_holdout_trajectory.py`, `plot_learning_curve.py` and `aggregate_seed_diags.py` read the
output of continual-learning runs. Those jobs are gone from this repo. The readers were kept, not
deleted — they still document what was measured and how it was read — but nothing here produces
their input. Treat them as provenance.

Only `jobs/probe_walkforward_nn_gated.sbatch` is *broken* rather than merely unreachable: its
executable `python` line names a file that is not here, so submitting it fails. The rest are
comments and error-message hints.
