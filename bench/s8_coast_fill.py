"""S8.0: what the coastal DTM fill costs at Barcelona's size, alone.

Barcelona's binning peaked at the very end of the phase (99% of it, against
36% on Montilla), 2.6 GiB above its plateau. The suspect is the one step only
a coastal city runs: `fill_dtm_gaps` with ``required``, whose remainder outside
the area is filled from the nearest measured cell through
``distance_transform_edt(return_indices=True)`` -- an index array of two int32
per pixel over the whole padded grid (ADR-031).

This runs the real function on Barcelona's padded shape (17,444 x 15,508) with
a synthetic sea: the south-east corner beyond a diagonal, NaN, and the area
well away from it. The index array is allocated for every pixel whatever the
hole looks like, so the shape of the sea barely matters.

    uv run python bench/s8_coast_fill.py
"""

import json
import time
from pathlib import Path

import numpy as np

from shade_pipeline.rasterize import fill_dtm_gaps

ROWS, COLS = 17_444, 15_508  # Barcelona's bbox plus 500 px on every side


def status() -> dict[str, int]:
    found = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, rest = line.partition(":")
        if key in ("VmHWM", "RssAnon"):
            found[key] = int(rest.split()[0]) * 1024
    return found


def main() -> None:
    rows = np.arange(ROWS)[:, np.newaxis]
    cols = np.arange(COLS)[np.newaxis, :]
    sea = (rows - ROWS * 0.55) > (COLS - cols) * 0.8  # the south-east corner
    dtm = np.where(sea, np.nan, np.float32(10.0)).astype(np.float32)
    required = np.zeros((ROWS, COLS), dtype=bool)
    required[: ROWS // 3, : COLS // 3] = True  # the area, far from the sea
    del rows, cols
    before = status()
    start = time.monotonic()
    filled = fill_dtm_gaps(dtm, resolution_m=1.0, required=required)
    elapsed = time.monotonic() - start
    after = status()
    assert not np.isnan(filled).any()
    mib = 1024 * 1024
    print(json.dumps({
        "shape": [ROWS, COLS],
        "sea_fraction": round(float(sea.mean()), 3),
        "elapsed_s": round(elapsed, 1),
        "resident_before_mib": before["RssAnon"] // mib,
        "hwm_before_mib": before["VmHWM"] // mib,
        "hwm_after_mib": after["VmHWM"] // mib,
        "fill_peak_above_inputs_mib": (after["VmHWM"] - before["VmHWM"]) // mib,
    }))


if __name__ == "__main__":
    main()
