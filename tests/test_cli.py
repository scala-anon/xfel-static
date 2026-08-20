"""The `xfel <stage>` dispatcher routes and stays lazy."""

from __future__ import annotations

import pytest

from xfel import cli


def test_help_returns_zero(capsys):
    assert cli.main([]) == 0
    assert cli.main(["--help"]) == 0
    assert "xfel <stage>" in capsys.readouterr().out


def test_unknown_subcommand_errors():
    assert cli.main(["bogus"]) == 2


def test_config_subcommand_prints_resolved_yaml(capsys):
    assert cli.main(["config"]) == 0
    out = capsys.readouterr().out
    assert "model:" in out and "multitask_fel_net" in out


def test_config_subcommand_applies_overrides(capsys):
    assert cli.main(["config", "--set", "training.epochs=7"]) == 0
    assert "epochs: 7" in capsys.readouterr().out


def test_census_subcommand_runs(monkeypatch, capsys):
    monkeypatch.setenv("XFEL_DATA_ROOT", "/home/nmamais/xleap_project/data_samples")
    rc = cli.main(["census", "--no-write"])
    if rc == 2:
        pytest.skip("census data not available in this environment")
    assert rc == 0
    assert "TIER A" in capsys.readouterr().out


def test_usage_lists_the_new_subcommands(capsys):
    cli.main([])
    out = capsys.readouterr().out
    for cmd in ("doctor", "train", "run"):
        assert f"xfel {cmd}" in out


def test_train_without_recipe_or_cell_errors(capsys):
    assert cli.main(["train"]) == 2
    assert "recipe" in capsys.readouterr().err


def test_run_requires_a_recipe(capsys):
    # `run` is recipe-driven (it needs the stage list); --config alone is refused.
    assert cli.main(["run", "--config", "/dev/null"]) == 2


def test_doctor_subcommand_reports(monkeypatch, capsys):
    monkeypatch.setenv("XFEL_DATA_ROOT", "/home/nmamais/xleap_project/data_samples")
    rc = cli.main(["doctor", "sase-hxr"])
    out = capsys.readouterr().out
    assert "xfel doctor" in out
    assert rc in (0, 1)  # 1 if this host lacks the corpus; either is a clean report


def test_cache_without_output_dir_errors(capsys):
    # Nothing to cache unless save_pickle + pickle_output_dir are set.
    assert cli.main(["cache", "sase-hxr"]) == 2
    assert "pickle_output_dir" in capsys.readouterr().err
