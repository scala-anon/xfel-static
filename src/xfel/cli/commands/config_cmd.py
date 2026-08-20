"""``xfel config`` -- print the fully-resolved configuration."""

from __future__ import annotations

import argparse

__all__ = ["_config_cmd"]


def _config_cmd(argv: list[str]) -> int:
    """Load + validate config and print the fully-resolved values as YAML."""
    import yaml

    from xfel.core.config import load_config

    parser = argparse.ArgumentParser(prog="xfel config")
    parser.add_argument("config_path", nargs="?", default=None, help="primary YAML config")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="key.sub=value",
        help="override a config value (repeatable)",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config_path, overrides=args.overrides)
    print(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, default_flow_style=False))
    return 0
