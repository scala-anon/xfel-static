"""The injectable pillar collaborators conform to their contracts.

After the runtime/ bucket was dissolved into the pillars, each concrete collaborator
lives in its own pillar: the Collector in ingest, the Labeler in preprocess, the
ModelBuilder in model, the Tracker in evaluate. The two light-pillar collaborators
(ingest/preprocess) must still import without the scientific stack; the model/evaluate
collaborators legitimately pull torch because those pillars are the torch pillars (the
CLI never imports them at module load, so ``import xfel.cli`` stays light -- see
test_contract). Protocol conformance is checked structurally (runtime_checkable).
"""

from __future__ import annotations

import subprocess
import sys

from xfel.core.config.schema import FullConfig, ModelConfig
from xfel.core.contracts import DataSource, FrameLabeler, ModelBuilder, RunTracker
from xfel.evaluate.tracker import MLflowTracker, NullTracker, default_tracker
from xfel.ingest.collector import ArchiverDataSource
from xfel.model.builder import FelModelBuilder
from xfel.preprocess.label.labeler import CalendarFrameLabeler


def test_collaborators_satisfy_protocols():
    assert isinstance(FelModelBuilder(ModelConfig()), ModelBuilder)
    assert isinstance(ArchiverDataSource(), DataSource)
    assert isinstance(CalendarFrameLabeler(), FrameLabeler)
    assert isinstance(NullTracker(), RunTracker)
    assert isinstance(MLflowTracker(), RunTracker)


def test_default_tracker_follows_enabled_flag():
    cfg = FullConfig()
    assert cfg.tracking.enabled is False
    assert isinstance(default_tracker(cfg), NullTracker)
    cfg.tracking.enabled = True
    assert isinstance(default_tracker(cfg), MLflowTracker)


def test_null_tracker_logs_nothing():
    assert NullTracker().log_run(None, None, None, None) is None


def test_light_pillar_collaborators_stay_light():
    # ingest (Collector) and preprocess (Labeler) must import without the science stack --
    # their pillars are stdlib-light and their heavy deps load inside method bodies.
    # Fresh subprocess: this process already has torch/pandas from other tests.
    code = (
        "import sys; "
        "from xfel.ingest.collector import ArchiverDataSource; "
        "from xfel.preprocess.label.labeler import CalendarFrameLabeler; "
        "ArchiverDataSource(); CalendarFrameLabeler(); "
        "heavy=[m for m in ('torch','pandas','numpy','mlflow','river') if m in sys.modules]; "
        "sys.exit(0 if not heavy else ('LOADED: ' + ','.join(heavy)))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, (
        f"light-pillar collaborators pulled heavy deps: {result.stderr}{result.stdout}"
    )
