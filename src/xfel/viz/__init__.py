"""Graphs built FROM the raw dump. **NOT IMPLEMENTED -- seam only.**

Position: the end of ``RAW VALUES -> STRUCTURED METRICS -> GRAPHS``.

- **in**  -- the report's dump directory (Parquet + JSON), never a live pipeline object
- **out** -- PNG/SVG files, plus the caption text stating n, slice, and units

**Graphs are a study tool, never the canonical output.** Reading the dump rather than the pipeline
is what makes that true in practice: a figure that can only be produced by re-running the pipeline
has quietly become the artifact. Every figure here must be reproducible from committed files by
someone who never ran the job.

What will live here
-------------------
``load.py``     read a dump directory into plottable arrays
``figures.py``  one function per figure, each taking arrays and returning a path
``captions.py`` the caption for each figure: n, slice, units, and the artifact it came from

Relationship to what exists. ``xfel.evaluate.plots`` holds the figures a training driver emits
inline, and ``scripts/readers/`` holds the ad-hoc diagnostic readers. Neither is superseded; this
package is the dump-driven path, and figures graduate into it once their inputs live in a dump.

**No Protocol for this stage, deliberately.** A figure is a function from arrays to a file, not a
swappable strategy -- there is nothing here a caller would inject. See
:mod:`xfel.report` for the same reasoning.
"""

from __future__ import annotations

__all__: list[str] = []
