"""The single import site for every contracts fixture.

**Fixtures are never reconstructed by hand.** On 2026-08-18 a hand-rebuilt copy of the golden's
``_labeled_frame()`` -- wrong RNG draw order, sigma=1.0 instead of 0.3 -- produced a sase RMSE of
0.957 against the pinned 0.309 and cost a full false-alarm investigation into the pipeline. The
pipeline was fine. The copy was not. Import from here; do not retype.

Three fixtures, three jobs:

``synthetic``    the golden's own 240-row frame, LOADED from ``tests/golden/`` rather than copied,
                 so there is exactly one definition of it in the repo. End-to-end numeric canary.
``schema_real``  synthetic VALUES on the real 280-PV SXR schema. Realistic width, no S3DF
                 dependency, no real measurements, nothing to commit but code.
``edge_cases``   one small readable frame per behavior, so a failure names one rule.

Import as ``from contracts.fixtures import schema_real`` -- ``tests/`` is on ``sys.path`` during
collection and ``tests/contracts/`` is a package (see ``contracts/__init__.py`` for why).
"""

from __future__ import annotations

from contracts.fixtures import edge_cases, schema_real, synthetic

__all__ = ["synthetic", "schema_real", "edge_cases"]
