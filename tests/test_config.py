"""Config layer: defaults, YAML layering, --set overrides, path resolution."""

from __future__ import annotations

from pathlib import Path

from xfel.core.config import FullConfig, load_config


def test_defaults_validate_without_any_yaml():
    cfg = load_config()
    assert isinstance(cfg, FullConfig)
    assert cfg.model.name == "multitask_fel_net"
    assert cfg.data.source == "pickle"
    # PathsConfig resolves data_root + derived dirs even with no YAML.
    assert cfg.paths.data_root is not None
    assert cfg.paths.calendar_dir == cfg.paths.data_root / "program_calendar_data" / "cleaned"
    assert cfg.paths.census_out == cfg.paths.data_root / "census"


def test_paths_honor_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("XFEL_DATA_ROOT", str(tmp_path))
    cfg = load_config()
    assert cfg.paths.data_root == tmp_path
    assert cfg.paths.calendar_dir == tmp_path / "program_calendar_data" / "cleaned"


def test_shipped_default_yaml_loads():
    default_yaml = Path(__file__).resolve().parent / "fixtures" / "config" / "default.yaml"
    cfg = load_config(default_yaml)
    assert cfg.data.split_embargo == "1h"
    assert cfg.model.trunk_dims == [512, 256, 128]


def test_extra_config_layers_over_primary():
    configs = Path(__file__).resolve().parent / "fixtures" / "config"
    cfg = load_config(configs / "default.yaml", extra_configs=[configs / "xleap_hxr.yaml"])
    assert cfg.model.name == "multitask_fel_net_xleap_hxr"  # overridden by extra
    assert cfg.training.freeze_trunk is True  # set by extra
    assert cfg.data.split_embargo == "1h"  # inherited from primary


def test_set_overrides_are_yaml_typed():
    cfg = load_config(overrides=["training.epochs=100", "tracking.enabled=true"])
    assert cfg.training.epochs == 100 and isinstance(cfg.training.epochs, int)
    assert cfg.tracking.enabled is True
