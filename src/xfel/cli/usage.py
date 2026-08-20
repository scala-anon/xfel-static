"""``xfel <stage>`` -- one entry point dispatching to each stage's CLI.

Subcommands import their stage lazily, so a light command (``xfel census``) never
pulls in the heavy stack that a different stage needs (``xfel`` model/train code).

    xfel config   [cfg.yaml] [--set k=v ...]     # print the resolved config
    xfel doctor   [recipe]  [--env E]            # preflight: cuda + data + calendar
    xfel cache    [recipe]  [--env E]            # build the data cache (CPU node; no GPU)
    xfel train    [recipe]  [--env E] [--cell C] # train+eval one cell (recipe = zero flags)
    xfel run      <recipe>  [--env E]            # run the recipe's whole stage list
    xfel ablation  [recipe] [--env E] [--seeds N]  # static: per-cell heads vs mode-as-feature
    xfel fusion   [recipe]  [--env E]            # scheduled(calendar) vs delivered(beam) cross-tab
    xfel census   [--no-write ...]               # Tier A scheduled-shift census
    xfel census-archiver [...]                   # Tier B delivered-row census (cluster)
    xfel label    [...]                          # (re)generate classified calendar CSVs
    xfel collect  [...]                          # fetch PV snapshots via MEME

Recipes live in the packaged config tree (``xfel/core/config/presets/recipes``); ``xfel train
sase-hxr`` needs no flags. Add ``--env s3df`` on the cluster so nobody types an
S3DF path. See ``xfel doctor`` before any long run.
"""

from __future__ import annotations

__all__ = ["USAGE"]

# The help text IS this module's docstring, so there is exactly one copy of it and it renders
# in ``pydoc`` as well as on the terminal. ``tests/test_cli.py`` asserts on the rendered text.
USAGE = __doc__
