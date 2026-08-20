# STEP 0 — gamma-family gate output

Provenance for the distributional-head family decision (`scripts/gate_check_gamma_family.py`).

- **`gate_output_seed01.txt`** — the authoritative 2-seed run log (seed_0 + seed_1, on `/sdf`),
  2026-07-31. VERDICT: **PASS** — conditional per-intensity-bin gamma for both cells (4/5 bins each),
  dispersion predicted (gamma shape M ≈ 1 near the lasing threshold → ≈ 4 mid/high, avg ≈ 2.5–3).
- **`gate_summary_seed0.json`** — the same, as a machine-readable summary regenerated locally from
  `seed_0` (numerically identical to the 2-seed run: the estimator conditions on the deterministic
  time-split holdout **target only**, never the model output, so it is seed-invariant).

Reproduce (on `/sdf`, where both seed dirs live):

    python scripts/gate_check_gamma_family.py \
        --seeds-dir plots/continual_sxr_v2_qdecile_seeds \
        --json-out results/gate_check_gamma_family/gate_summary_seed01.json

The "2/2 seeds PASS" is a robust property of the DATA, not two independent model draws; genuine
model-conditioned confirmation comes from STEP 2's sliced-PIT diagnostics. See
`.claude/docs/preregistration.md` §9 (post-registration deviations).
