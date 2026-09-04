"""Fase 13.1, session B: the sweep rate of this machine, and how it parallelises.

The two constants ``area.py`` prices a city with -- ``SWEEP_PX_PER_CORE_S`` and
``PARALLEL_PENALTY`` -- were fitted on the old laptop, the first of them before
the fase 13 kernel. On 2026-09-04 the estimator announced 47m 30s for a sweep
that took 94 s. This is the measurement that replaces them, and the record of
where the new numbers come from.

Same inputs as ``sweep_parity.py`` (the cached padded stack of montilla-test),
swept whole, once per configuration:

- workers 1, 3, 6, 12, 24 at tile 256: the serial rate and the parallel term;
- workers 1 at tile 128 and 512: the per-tile-size factor the estimator quotes
  as prose today ("512 runs about 12% slower"). Serial on purpose: with twelve
  workers and six tiles of 512, half the pool idles and the factor measures the
  pool, not the kernel. (First run of this script did exactly that: x3.11.)

Prints px/s per run and writes ``data/bench/sweep-rate-<label>.json``. The
pixel count is the *swept* one -- tiles times tile area, pad excluded -- which
is what ``sweep_seconds`` multiplies.

    uv run python bench/bench_sweep_rate.py data/bench/montilla-test-padded.npz <label>
"""

import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from shade_pipeline.horizon import HorizonParams, compute_horizon_tiled

NPZ = Path(sys.argv[1])
LABEL = sys.argv[2] if len(sys.argv) > 2 else "run"
ARTIFACTS = Path("data/cities/montilla-test/v1")

CONFIGS = [
    (1, 256),
    (3, 256),
    (6, 256),
    (12, 256),
    (24, 256),
    (1, 128),
    (1, 512),
]

meta = json.loads((ARTIFACTS / "metadata.json").read_text())["horizon"]
data = np.load(NPZ)
dsm, dtm, landcover = data["dsm"], data["dtm"], data["landcover"]
inner = tuple(int(v) for v in data["inner"])
res = float(data["resolution_m"][0])
inner_rows = inner[1] - inner[0]
inner_cols = inner[3] - inner[2]
print(f"[{LABEL}] inner {inner_rows} x {inner_cols} px, {os.cpu_count()} cpus visible", flush=True)

runs = []
for workers, tile_size in CONFIGS:
    params = HorizonParams(
        sectors=meta["sectors"],
        max_distance_m=meta["max_distance_m"],
        observer_height_m=meta["observer_height_m"],
        tile_size=tile_size,
        workers=workers,
    )
    tiles_y = -(-inner_rows // tile_size)
    tiles_x = -(-inner_cols // tile_size)
    swept_px = tiles_y * tiles_x * tile_size * tile_size
    with tempfile.TemporaryDirectory(prefix="sweep-rate-") as scratch:
        start = time.monotonic()
        compute_horizon_tiled(
            dsm, dtm, landcover, res, params, inner, scratch_dir=Path(scratch)
        )
        elapsed = time.monotonic() - start
    rate = swept_px / elapsed
    runs.append(
        {
            "workers": workers,
            "tile_size": tile_size,
            "tiles": tiles_y * tiles_x,
            "swept_px": swept_px,
            "seconds": round(elapsed, 2),
            "px_per_s": round(rate),
        }
    )
    print(
        f"[{LABEL}] workers {workers:2d} tile {tile_size:3d}: {tiles_y * tiles_x:3d} tiles, "
        f"{swept_px:,} px in {elapsed:6.1f}s = {rate:,.0f} px/s",
        flush=True,
    )

serial = next(r for r in runs if r["workers"] == 1 and r["tile_size"] == 256)
print(f"[{LABEL}] serial rate at tile 256: {serial['px_per_s']:,} px/s", flush=True)
for r in runs:
    if r["tile_size"] == 256 and r["workers"] > 1:
        speedup = serial["seconds"] / r["seconds"]
        print(f"[{LABEL}]   x{speedup:.2f} on {r['workers']} workers", flush=True)
for r in runs:
    if r["workers"] == 1 and r["tile_size"] != 256:
        factor = (r["seconds"] / r["swept_px"]) / (serial["seconds"] / serial["swept_px"])
        print(f"[{LABEL}]   tile {r['tile_size']}: x{factor:.2f} seconds per pixel vs 256", flush=True)

out = Path(f"data/bench/sweep-rate-{LABEL}.json")
out.write_text(
    json.dumps(
        {
            "label": LABEL,
            "machine": platform.node(),
            "cpus": os.cpu_count(),
            "sectors": meta["sectors"],
            "max_distance_m": meta["max_distance_m"],
            "resolution_m": res,
            "runs": runs,
        },
        indent=2,
    )
)
print(f"[{LABEL}] wrote {out}")
