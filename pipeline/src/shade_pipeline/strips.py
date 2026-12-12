"""How tall a strip of rows is, when a city is processed a strip at a time.

The tile render and the graph's state raster used to hold whole-city arrays,
which is what put a ceiling of ~200 Mpx on a city (S8 of fase 13). The fields
an instant needs are *local* -- each pixel from the same pixel of a couple of
bands -- so they can be produced a band of rows at a time, written to a stack
on disk and forgotten; the warper then reads the stack through GDAL's block
cache. A strip is the only thing that has to fit in memory.

Stdlib only, so :mod:`shade_pipeline.budget` can price a strip without
importing the raster code. See ``shade-docs: learning/algebra-de-mapas.md``
for which operations can go by strips and which cannot.
"""

from collections.abc import Iterator
from typing import Final

STRIP_TARGET_PX: Final = 8 * 2**20
"""Pixels a strip aims for: ~8 Mpx, a few hundred MiB of fields at its peak."""

STRIP_ALIGN_ROWS: Final = 512
"""Strips start and end on multiples of this: the block size of the artifacts.

Every COG the build writes is tiled in 512 px blocks (``cog.py``) and the
render stacks in 256, so a strip that cuts a block in half makes GDAL decode
it twice. It is also the floor: a city wider than ``STRIP_TARGET_PX / 512``
columns still gets 512-row strips, because one-row strips would decode each
block up to 512 times.
"""


def strip_rows(rows: int, cols: int, target_px: int = STRIP_TARGET_PX) -> int:
    """Default strip height for a ``rows`` x ``cols`` raster: aligned, floored, capped."""
    aligned = target_px // max(cols, 1) // STRIP_ALIGN_ROWS * STRIP_ALIGN_ROWS
    return max(1, min(rows, max(STRIP_ALIGN_ROWS, aligned)))


def strip_spans(rows: int, height: int) -> Iterator[tuple[int, int]]:
    """(start, stop) of each strip, top to bottom, the last one possibly shorter."""
    if height < 1:
        raise ValueError(f"strip height must be at least 1 row, got {height}")
    for start in range(0, rows, height):
        yield start, min(start + height, rows)
