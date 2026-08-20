"""Curation RETENTION: the knobs that let a run keep the machine-configuration state.

Curation drops 42 of 280 SXR candidate features, every one by the RELATIVE-IQR rule and none by the
constant rule -- 37 quadrupoles, 2 accelerating structures, 2 correctors and the beam-momentum PV,
all constant within a machine configuration and stepping between configurations. These tests pin the
mechanism that makes "can the models see the configuration?" answerable.

Three things get pinned, and each exists because getting it wrong would produce a run that LOOKS
healthy and answers the wrong question:

 1. **Default-off means byte-identical.** Every knob defaults to the historical behaviour, so the
    golden test cannot move. A retention experiment that silently changed the shipped feature set
    would invalidate every prior number instead of testing one hypothesis.
 2. **Retained means retained, not flattened.** A piecewise-constant column has IQR ~ 0, so the
    Tukey input fence collapses onto its modal value and would clip every other-configuration row
    back onto the dominant one. The column would survive curation and carry nothing.
 3. **The usability gate is real.** ``window_constancy`` must actually report ~1.0 for a column that
    steps between configurations but never moves inside a refit window -- that number is what
    separates "the model could not use it" from "it carries no information".
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from conftest import script_path

from xfel.core.beamlines import SXR
from xfel.core.config.schema import DataConfig
from xfel.preprocess.configuration import (
    CONFIG_INDICATOR_COL,
    SC_MAX_GEV,
    add_machine_indicator,
    machine_indicator,
    window_constancy,
)
from xfel.preprocess.label.machine_check import infer_machine
from xfel.preprocess.preprocessing import (
    detect_low_variability_pvs,
    preprocess_pipeline,
    select_features,
)

TARGET = "y"


def _frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """A frame with one live feature, one genuinely constant column, and one CONFIGURATION column.

    ``config_pv`` is the shape the whole experiment is about: two configurations, each internally
    flat, with a wide overall range. The split is DELIBERATELY IMBALANCED (90/10) because that is
    what drives the relative IQR to zero -- with a balanced two-state column P25 and P75 land on
    opposite states and IQR/range is 1.0, i.e. the rule would never have fired. The real 42 dropped
    PVs are imbalanced in exactly this way (one dominant operating period plus an excursion).
    ``dead_pv`` is the contrast: it carries nothing anywhere and must keep dropping.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq="1min", tz="US/Pacific")
    live = rng.normal(size=n)
    config = np.where(np.arange(n) < int(0.9 * n), 4.0, 9.0)
    return pd.DataFrame(
        {
            "live_pv": live,
            "dead_pv": np.full(n, 2.5),
            "config_pv": config,
            TARGET: live * 0.5 + 0.1 * config + rng.normal(scale=0.05, size=n),
        },
        index=idx,
    )


CANDIDATES = ["live_pv", "dead_pv", "config_pv"]


# --- the detector's machine-readable split ----------------------------------
def test_detector_separates_constant_from_relative_iqr():
    # The two rules mean different things: "carries nothing" vs "wide range, sits still inside each
    # configuration". Retention needs that distinction without parsing the human-readable reason.
    df = _frame()
    detected = detect_low_variability_pvs(df, CANDIDATES)
    assert detected["kinds"]["dead_pv"] == "constant"
    assert detected["kinds"]["config_pv"] == "relative_iqr"
    assert "live_pv" not in detected["kinds"]


# --- default-off: the golden set is untouched -------------------------------
def test_defaults_are_the_historical_behaviour():
    cfg = DataConfig()
    assert cfg.retain_configuration_features is False
    assert cfg.curation_exempt == []
    assert cfg.add_machine_indicator is False


def test_default_curation_drops_both_low_variability_columns():
    df = _frame()
    cols, _out, report = select_features(df, CANDIDATES, [TARGET], DataConfig())
    assert cols == ["live_pv"]
    assert set(report["dropped_low_variability"]) == {"dead_pv", "config_pv"}
    # Retention is recorded even when empty -- "nothing was rescued" is the statement that this run
    # used the historical feature set, and a reader should not have to infer it.
    assert report["retained_low_variability"] == []


# --- the rule-level knob ----------------------------------------------------
def test_retain_configuration_features_keeps_the_stepper_not_the_dead_column():
    cfg = DataConfig(retain_configuration_features=True)
    cols, _out, report = select_features(_frame(), CANDIDATES, [TARGET], cfg)
    assert cols == ["live_pv", "config_pv"]  # candidate order preserved
    assert report["retained_low_variability"] == ["config_pv"]
    assert report["dropped_low_variability"] == ["dead_pv"]


def test_curation_exempt_names_one_column_exactly():
    cfg = DataConfig(curation_exempt=["config_pv"])
    cols, _out, report = select_features(_frame(), CANDIDATES, [TARGET], cfg)
    assert cols == ["live_pv", "config_pv"]
    assert report["retention_policy"]["curation_exempt"] == ["config_pv"]


def test_exemption_cannot_resurrect_an_absent_column():
    # Retention keeps a column; it never invents one. An exempt name that is not in the frame must
    # be a no-op, not a KeyError halfway through a six-hour job.
    cfg = DataConfig(curation_exempt=["never_pulled_pv"])
    cols, _out, _report = select_features(_frame(), CANDIDATES, [TARGET], cfg)
    assert cols == ["live_pv"]


def test_extra_exempt_is_the_internal_channel():
    cols, _out, report = select_features(
        _frame(), CANDIDATES, [TARGET], DataConfig(), extra_exempt=["dead_pv"]
    )
    assert cols == ["live_pv", "dead_pv"]
    assert report["retention_policy"]["extra_exempt"] == ["dead_pv"]


# --- retained means retained, NOT flattened ---------------------------------
def test_retained_column_is_exempt_from_the_tukey_clip():
    """The failure that would look healthy and answer the wrong question.

    ``config_pv`` has IQR 0 across its two states, so the Tukey fence [Q25 - 3*IQR, Q75 + 3*IQR]
    collapses onto a single value. Without the clip exemption the column survives curation and then
    gets clipped to a constant -- present in the feature vector, carrying no configuration
    information at all.

    Pins ``fit_selection_on_train=False`` EXPLICITLY: in this fixture ``config_pv`` is constant
    across the whole train block and only switches state in the holdout, so under the shipped
    train-only default it is dropped as low-variability before the exemption can apply (see
    ``test_holdout_only_configuration_change_is_dropped_under_train_only_selection``). This test
    covers the exemption MECHANISM, which only engages on the combined fit.
    """
    cfg = DataConfig(retain_configuration_features=True, fit_selection_on_train=False)
    res = preprocess_pipeline(_frame(), CANDIDATES, [TARGET], cfg)
    kept = res["df"]["config_pv"]
    assert set(np.unique(kept)) == {4.0, 9.0}
    assert "config_pv" in res["curation_report"]["clip_exempt"]


def test_holdout_only_configuration_change_is_dropped_under_train_only_selection():
    """The cost of the leakage fix, pinned so it is a known trade-off and not a surprise.

    A configuration PV that is CONSTANT for the whole train block and only changes in the holdout
    carries no signal the model could have learned at training time. The pre-2026-08-18 combined
    fit "rescued" such a column precisely BECAUSE it moved in the holdout -- which is the leak
    (``schema.py``: "holdout-era movement rescues a near-static PV"). Train-only selection drops
    it, correctly.

    This matters on the real corpus, where machine configuration moves in discrete eras: a config
    feature whose era boundary falls in the holdout will not reach the feature vector. Correct for
    leakage, possibly inconvenient scientifically -- hence an explicit pin rather than silence.
    """
    cfg = DataConfig(retain_configuration_features=True, fit_selection_on_train=True)
    res = preprocess_pipeline(_frame(), CANDIDATES, [TARGET], cfg)
    report = res["curation_report"]
    assert report["selection_fit_on"] == "train"
    assert "config_pv" in report["dropped_low_variability"]
    assert "config_pv" not in res["input_cols"]
    assert report["clip_exempt"] == []


def test_non_retained_columns_are_still_clipped():
    # The exemption must be narrow: it applies to retained configuration state and nothing else.
    df = _frame()
    df.loc[df.index[0], "live_pv"] = 1e6
    res = preprocess_pipeline(df, CANDIDATES, [TARGET], DataConfig())
    assert res["df"]["live_pv"].max() < 1e5
    assert res["curation_report"]["clip_exempt"] == []


# --- the derived indicator --------------------------------------------------
def test_machine_indicator_delegates_to_the_one_sided_cu_rule():
    # One definition of "this cannot be the superconducting linac" in the codebase.
    mom = np.array([3.5, 4.0, SC_MAX_GEV, 9.0, np.nan])
    ind = machine_indicator(mom)
    assert np.array_equal(infer_machine(mom) == "Cu", np.nan_to_num(ind) == 1.0)
    assert ind[3] == 1.0
    # 0.0 means "not provably copper", never "SC"; a missing momentum asserts nothing at all.
    assert ind[0] == 0.0
    assert np.isnan(ind[4])


def test_add_machine_indicator_reports_the_population():
    df = _frame()
    df["BEND:DMPS:400:BACT"] = np.where(np.arange(len(df)) < len(df) // 2, 3.7, 9.0)
    out, report = add_machine_indicator(df, momentum_pv="BEND:DMPS:400:BACT")
    assert report["added"] is True
    assert report["n_cu"] == len(df) // 2
    assert out[CONFIG_INDICATOR_COL].isin([0.0, 1.0]).all()


def test_missing_momentum_pv_is_reported_not_raised():
    _out, report = add_machine_indicator(_frame(), momentum_pv="absent")
    assert report["added"] is False and "error" in report


def test_indicator_survives_curation_only_because_it_is_exempt():
    """An imbalanced binary flag has IQR 0, so the rule under test would delete it immediately."""
    df = _frame()
    # 5% copper: q25 = q75 = 0, so both the relative-IQR rule and the Tukey fence are degenerate.
    df["BEND:DMPS:400:BACT"] = np.where(np.arange(len(df)) < int(0.95 * len(df)), 3.7, 9.0)
    cfg = DataConfig(add_machine_indicator=True, machine_indicator_pv="BEND:DMPS:400:BACT")
    res = preprocess_pipeline(df, CANDIDATES, [TARGET], cfg)
    assert CONFIG_INDICATOR_COL in res["input_cols"]
    # and it still varies -- surviving selection is worthless if the fence flattened it
    assert set(np.unique(res["df"][CONFIG_INDICATOR_COL])) == {0.0, 1.0}
    assert res["curation_report"]["indicator_report"]["added"] is True


def test_indicator_off_by_default_adds_no_column():
    res = preprocess_pipeline(_frame(), CANDIDATES, [TARGET], DataConfig())
    assert CONFIG_INDICATOR_COL not in res["df"].columns
    assert res["curation_report"]["indicator_report"] == {}


def test_indicator_pv_default_tracks_the_beamline_registry():
    # SSOT: the literal in schema.py exists only because that module is on the stdlib-only import
    # path. If the registry ever changes, this is what notices.
    assert DataConfig().machine_indicator_pv == SXR.momentum_pv


# --- the usability gate -----------------------------------------------------
def test_window_constancy_flags_a_column_a_refit_cannot_use():
    """The number that separates 'could not use it' from 'it carries nothing'."""
    n = 3000
    stepper = np.where(np.arange(n) < n // 2, 4.0, 9.0)[:, None]
    noisy = np.random.default_rng(0).normal(size=(n, 1))
    x = np.hstack([stepper, noisy])
    frac = window_constancy(x, window=500, refit_every=200)
    # The stepper moves inside at most a couple of the ~13 windows that straddle the boundary.
    assert frac[0] > 0.8
    assert frac[1] == 0.0


def test_window_constancy_mirrors_the_refit_schedule():
    # Alignment with fit_rolling/blocked_level is what makes the gate a statement about the windows
    # a refit ACTUALLY consumed rather than an arbitrary segmentation.
    n, window, refit = 1000, 100, 50
    x = np.zeros((n, 1))
    x[::2] = 1.0  # varies in every window
    assert window_constancy(x, window=window, refit_every=refit)[0] == 0.0
    assert np.isnan(window_constancy(np.zeros((10, 1)), window=100, refit_every=50)[0])


def test_window_constancy_rejects_a_nonsense_schedule():
    with pytest.raises(ValueError):
        window_constancy(np.zeros((100, 1)), window=0, refit_every=10)


# --- the probe's variant table ----------------------------------------------
def test_probe_variants_name_real_dataconfig_fields():
    """A typo'd override would be silently ignored and the arm would duplicate the control."""
    import runpy
    import sys

    # The probe imports a sibling probe by name, so its own directory must be importable.
    probe = script_path("probe_curation_retention")
    sys.path.insert(0, str(probe.parent))
    try:
        mod = runpy.run_path(str(probe))
    finally:
        sys.path.remove(str(probe.parent))
    variants = mod["VARIANTS"]
    assert set(variants) == {"base", "retain", "momentum", "indicator"}
    assert variants["base"] == {}, "the control must be the ABSENCE of the mechanism"
    for name, overrides in variants.items():
        cfg = DataConfig(**overrides)  # raises on an unknown field
        for field in overrides:
            assert field in DataConfig.model_fields, f"{name}: {field} is not a DataConfig field"
        if name != "base":
            assert cfg.model_dump() != DataConfig().model_dump(), f"{name} changes nothing"


# --- the reader, end to end --------------------------------------------------
# A reader that first runs on the day the results arrive is a reader that eats the results. These
# drive the whole path on synthetic dumps of the exact shape the probe writes. They assert PLUMBING
# -- that the gate is applied, that a forced null is LABELLED as uninformative rather than reported
# as a refutation, and that the readings fire mechanically. The numbers are meaningless by
# construction.
ARM_NAMES = ("gbt_once", "gbt_rolling", "mlp_tuned_rolling")
VARIANT_NAMES = ("base", "retain", "momentum", "indicator")
DIVISOR = 0.8593  # stands in for the gamma scale-only p99 divisor; dumps are in SCALED units


def _synthetic_dumps(tmp_path, *, lift: float = 0.0, era0_states: int = 2):
    """Dumps for 3 arms x 4 variants x 2 cells, with an optional post-restart lift on `indicator`.

    ``lift`` moves ONLY the post-restart slice of the ``indicator`` variant, which is the C4
    asymmetry the hypothesis predicts; ``era0_states`` drives the gate.
    """
    import numpy as np

    rng = np.random.default_rng(0)
    n = 3000
    # Two eras separated by a >30 d delivery gap, so era_labels cuts where we intend.
    t0 = np.datetime64("2025-11-01T00:00:00", "ns").astype("int64")
    day = np.int64(86_400_000_000_000)
    ts = np.concatenate(
        [
            t0 + np.arange(n // 2) * (day // 500),
            t0 + 90 * day + np.arange(n - n // 2) * (day // 500),
        ]
    )
    y = rng.gamma(2.0, 0.15, size=n)
    post = np.arange(n) >= n // 2
    for cell in ("sase_SXR_SC", "xleap_SXR_SC"):
        for arm in ARM_NAMES:
            # One noise draw per (cell, arm), SHARED across variants. Independent draws would put a
            # random +-0.05 R^2 between variants and the asymmetry reading could never be exercised
            # deterministically -- the delta under test has to be the only thing that moves.
            base_pred = y + rng.normal(scale=0.25, size=n)
            for variant in VARIANT_NAMES:
                pred = base_pred.copy()
                if variant == "indicator" and arm == "gbt_once" and lift:
                    # Better ONLY across the configuration boundary; era 0 is untouched, which is
                    # exactly the C4 shape.
                    pred[post] = y[post] + (base_pred - y)[post] * max(1.0 - lift / 0.25, 0.02)
                if arm.endswith("rolling"):
                    pred[:500] = np.nan  # the cold start fit_rolling leaves behind
                np.savez_compressed(
                    tmp_path / f"{arm}__{variant}__{cell}.npz",
                    ts_ns=ts,
                    y_true=y,
                    y_pred=pred,
                    arm=arm,
                    variant=variant,
                    cell=cell.replace("_SXR_SC", "|SXR|SC"),
                    window=500,
                    refit_every=200,
                    seed=42,
                    target_offset=0.0,
                    target_divisor=DIVISOR,
                )
    diag = {
        v: {
            f"{c}|SXR|SC": {
                "PV": {
                    "frac_windows_constant": 1.0,
                    "n_states_train": 2,
                    "n_states_holdout": 2,
                    "n_states_era0": era0_states,
                    "frac_holdout_outside_train_range": 0.0,
                }
            }
            for c in ("sase", "xleap")
        }
        for v in VARIANT_NAMES
        if v != "base"
    }
    (tmp_path / "configuration_diagnostics.json").write_text(json.dumps(diag))
    return ts, y


def _run_reader(tmp_path, *extra):
    import runpy
    import sys

    argv = sys.argv
    sys.argv = ["plot_curation_retention.py", "--dir", str(tmp_path), *extra]
    try:
        runpy.run_path(str(script_path("plot_curation_retention")), run_name="__main__")
    finally:
        sys.argv = argv


def test_reader_runs_end_to_end_and_reports_every_section(tmp_path, capsys):
    _synthetic_dumps(tmp_path)
    _run_reader(tmp_path, "--no-figure")
    out = capsys.readouterr().out
    for section in (
        "THE USABILITY GATE",
        "ΔR² vs the historical feature set",
        "margin over the matched-freshness blocked level",
        "block bootstrap",
        "cap sensitivity",
        "PRE-STATED READINGS",
    ):
        assert section in out, f"missing section: {section}"
    assert (tmp_path / "curation_retention_readings.json").exists()
    # Persistence is reported and explicitly demoted to a monitoring reference every time.
    assert "MONITORING reference" in out


def test_reader_labels_a_forced_null_instead_of_calling_it_a_refutation(tmp_path, capsys):
    """The specific error the gate exists to prevent."""
    _synthetic_dumps(tmp_path, era0_states=1)
    _run_reader(tmp_path, "--no-figure")
    out = capsys.readouterr().out
    assert "rolling arms CANNOT use these columns" in out
    assert "SINGLE-STATE" in out
    summary = json.loads((tmp_path / "curation_retention_readings.json").read_text())
    assert summary["sase"]["gate"]["retain"]["readable_rolling"] is False
    assert summary["sase"]["gate"]["retain"]["readable_era0"] is False


def test_reader_fires_the_asymmetry_reading_when_the_data_shows_it(tmp_path, capsys):
    # C4: helps ACROSS the configuration boundary, does nothing within era 0.
    _synthetic_dumps(tmp_path, lift=0.22)
    _run_reader(tmp_path, "--no-figure")
    out = capsys.readouterr().out
    assert "C4" in out and "indicator" in out


def test_reader_refuses_dumps_whose_rows_disagree(tmp_path):
    import numpy as np

    _synthetic_dumps(tmp_path)
    bad = tmp_path / "gbt_once__retain__sase_SXR_SC.npz"
    z = dict(np.load(bad, allow_pickle=True))
    z["y_true"] = z["y_true"] + 1.0  # a different truth = a different population
    np.savez_compressed(bad, **z)
    with pytest.raises(SystemExit):
        _run_reader(tmp_path, "--no-figure")


def test_reader_writes_a_figure(tmp_path):
    """The graphics standard: a diagnostic that produces only numbers is not finished."""
    import runpy

    pytest.importorskip("matplotlib")
    _synthetic_dumps(tmp_path, era0_states=1)
    _run_reader(tmp_path, "--no-figure")
    summary = json.loads((tmp_path / "curation_retention_readings.json").read_text())

    out_pdf = tmp_path / "curation_retention.pdf"
    mod = runpy.run_path(str(script_path("plot_curation_retention")))
    mod["figure"](summary, out_pdf)
    assert out_pdf.exists() and out_pdf.stat().st_size > 0
