# tests/ — suite map

`pytest -q` from the repo root (locally: `.venv/bin/python -m pytest -q`). Flat by convention —
one `test_<unit>.py` per unit; this table groups them by the pillar they exercise so a newcomer
can find the right file without opening all 33.

Subdirs: `data/` + `fixtures/` = test inputs; `golden/` = the bit-for-bit numeric pins.

| Area | Tests |
|---|---|
| **core / config / contracts** | `test_config`, `test_contract`, `test_no_coupling` (the light-import contract — these must never drag in torch/pandas), `test_beamlines`, `test_recipe` |
| **preprocess — label & features** | `test_features`, `test_fuse` (SASE-complement + fusion), `test_taper`, `test_taper_label` (gated XLEAP), `test_split` (time-based, no leakage), `test_curate`, `test_inject`, `test_calendar_classifier`, `test_calendar_csv_integrity`, `test_mode_pv` (decoder; off critical path) |
| **model** | `test_model` (`MultiTaskFELNet` shape/dtype, per-cell heads) |
| **train** | `test_continual`, `test_continual_run`, `test_continual_diagnostics` (the `--diag` reporter), `test_ablation`, `test_kfold`, `test_checkpoint`, `test_dataset` |
| **evaluate** | `test_metrics`, `test_plots`, `test_tracking` (MLflow, lazy), `test_fusion`, `test_census`, `test_freshness` (matched-freshness baselines, era slicing, block bootstrap), `test_history_features` (the causal recent-energy feature block — **the leakage guard for the ceiling run**: no forward read, and no holdout label in a training row), `test_history_ceiling_reader` / `test_class_vs_cadence_reader` (readers driven end-to-end on synthetic dumps, so they never first run on the day results land) |
| **cli / doctor** | `test_cli`, `test_doctor` |
| **end-to-end / wiring** | `test_smoke`, `test_smoke_e2e` (all stages on synthetic data), `test_collaborators` |
| **golden (do not edit the pins)** | `golden/test_golden_numeric` — pins continual + ablation RMSEs bit-for-bit. A drift here is a **bug** (RNG/scaler/split/batch-order change), not a number to update. |

## Gates that matter
- **`test_no_coupling` / `test_contract`** enforce the import contract: `core.config`, `core.beamlines`,
  `core.paths`, `preprocess.label`, `evaluate.census.common|calendar_census` import with **zero**
  scientific deps. Keep heavy imports lazy / in-function or these fail.
- **`golden/`** is the zero-regression contract. Re-baselining is a deliberate, documented act.
- Time-based splits only — never add a random-split test (leaks autocorrelated snapshots).
