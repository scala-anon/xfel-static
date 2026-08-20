"""Scheduled-vs-delivered mode cross-tab (the label-disagreement analysis)."""

from __future__ import annotations

import pandas as pd
import pytest

from xfel.evaluate.fusion import FusionReport, beam_mode, fusion_crosstab, taper_by_year


def _labeled() -> pd.DataFrame:
    # 100 rows: 50 booked xleap (20 tapered, 30 never delivered), 50 booked sase (5 off-schedule
    # taper, 45 plain delivering) -- a clear booked-XLEAP minority-taper disagreement.
    idx = pd.date_range("2024-07-01", periods=100, freq="min", tz="US/Pacific")
    df = pd.DataFrame(index=idx)
    df["scheduled_mode"] = ["xleap"] * 50 + ["sase"] * 50
    df["delivered"] = True
    df["xleap_detected"] = False
    df.iloc[:20, df.columns.get_loc("xleap_detected")] = True  # booked-xleap that tapered
    df.iloc[20:50, df.columns.get_loc("delivered")] = False  # booked-xleap that never delivered
    df.iloc[50:55, df.columns.get_loc("xleap_detected")] = True  # booked-sase running taper
    return df


def test_beam_mode_three_way_split():
    bm = beam_mode(_labeled())
    counts = bm.value_counts().to_dict()
    assert counts["xleap"] == 20 + 5  # tapered booked-xleap + off-schedule booked-sase
    assert counts["not_delivering"] == 30  # booked-xleap that never delivered
    assert counts["delivering"] == 45  # remaining booked-sase, no taper
    assert set(bm.unique()) <= {"xleap", "not_delivering", "delivering"}


def test_beam_mode_without_taper_column_is_all_untapered():
    df = _labeled().drop(columns=["xleap_detected"])
    bm = beam_mode(df)
    assert "xleap" not in set(bm.unique())  # no taper signal -> nothing flagged XLEAP


def test_beam_mode_requires_delivered_column():
    with pytest.raises(KeyError, match="delivered"):
        beam_mode(pd.DataFrame({"scheduled_mode": ["sase"]}))


def test_fusion_crosstab_counts_and_normalize():
    df = _labeled()
    ct = fusion_crosstab(df)
    # booked-xleap actually tapered only 20 of 50 rows -- the single-source failure.
    assert ct.loc["xleap", "xleap"] == 20
    assert ct.loc["xleap", "not_delivering"] == 30
    assert ct.loc["sase", "xleap"] == 5
    row_frac = fusion_crosstab(df, normalize=True)
    assert row_frac.loc["xleap"].sum() == pytest.approx(1.0)
    assert row_frac.loc["xleap", "xleap"] == pytest.approx(0.4)


def test_fusion_crosstab_requires_scheduled_column():
    df = _labeled().drop(columns=["scheduled_mode"])
    with pytest.raises(KeyError, match="scheduled_mode"):
        fusion_crosstab(df)


def test_taper_by_year_counts_scheduled_and_beam():
    by_year = taper_by_year(_labeled())  # all rows in 2024
    assert list(by_year.index) == [2024]
    row = by_year.loc[2024]
    assert row["rows"] == 100
    assert row["sched_xleap"] == 50  # 50 booked-xleap rows
    assert row["beam_xleap"] == 25  # 20 tapered booked-xleap + 5 off-schedule booked-sase


def test_fusion_report_summary_flags_disagreement_with_counts():
    df = _labeled()
    report = FusionReport(
        counts=fusion_crosstab(df), line="HXR", n_rows=100, by_year=taper_by_year(df)
    )
    text = report.summary()
    assert "line=HXR" in text
    # raw count shown so a rounded 0% can't hide a rare mode
    assert "only 20 of 50 rows (40.0%) actually tapered" in text
    assert "ran XLEAP taper off-schedule" in text
    assert "per year" in text and "2024" in text  # the era diagnostic renders


def test_plot_fusion_heatmap_writes_png(tmp_path):
    pytest.importorskip("matplotlib")  # the [viz] extra
    from xfel.evaluate.plots import plot_fusion_heatmap

    ct = fusion_crosstab(_labeled())
    out = plot_fusion_heatmap(ct, path=tmp_path / "fusion.png", title="test")
    assert out.exists() and out.stat().st_size > 0


def test_run_fusion_injects_collaborators():
    """run_fusion takes an injectable data source + labeler (like the other drivers) and
    asks the labeler for BOTH beam axes (taper + mode-PV)."""
    from xfel.core.config.schema import FullConfig
    from xfel.evaluate.fusion import run_fusion

    labeled = _labeled()

    class _Src:
        def get_data(self, _cfg):
            return pd.DataFrame()  # ignored; the fake labeler returns the real labeled frame

    class _Lab:
        def label(self, df, csv, *, line, floor, use_taper, use_mode_pv=False):
            assert use_taper and use_mode_pv  # fusion needs both the taper and mode-PV axes
            return labeled

    report = run_fusion(
        FullConfig(), "HXR", calendar_csv="unused", data_source=_Src(), labeler=_Lab()
    )
    assert isinstance(report, FusionReport)
    assert report.line == "HXR" and report.n_rows == len(labeled)
