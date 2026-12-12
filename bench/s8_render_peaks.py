"""S8.0: what one render unit really costs, in memory and time, per city.

The tile model prices a worker at 51 B per pixel of the bbox plus 360 MiB
(`budget.TILES_BYTES_PER_PIXEL`, `TILES_BASE_BYTES`, as it was before S8.3), and the route graph runs
`compute_state_raster` 83 times in one process with the same shape. S8 is about
cutting both into row strips, and before touching any of it this measures
**where** the peak sits and **how** it scales: three cities of different size,
one unit per fresh process, so `VmHWM` belongs to that unit and nothing else.

Units:

- ``instant``: `render_unit` on one instant, exactly the job `build_tiles`
  submits (same transform, bounds, sun at the bbox center).
- ``canopy``, ``buildings``, ``relief``: the three static sets.
- ``state``: `compute_state_raster`, one of the graph's 83 passes.
- ``distances``: the two signed distances (roof and crown). Until S8.1 every
  instant computed them; since, `build_tiles` computes them once per render
  with `write_mask_distances`, and so does this unit, leaving the files in
  ``data/bench/s8/<city>/work`` for the others to read, as the render's
  workers do. It runs first; a single render unit asked for by name runs it
  first if its files are missing.

A sampler thread reads ``/proc/self/status`` every 20 ms. For ``instant`` the
render reports ``state_s`` (when its fields were ready), which splits the run
into a fields phase and a write phase (warp + PNG); the peak of each is the
figure that decides which of S8.2 and S8.3 goes first.

Usage, from the repo root::

    uv run python bench/s8_render_peaks.py montilla-test          # every unit
    uv run python bench/s8_render_peaks.py montilla instant       # just one
    uv run python bench/s8_render_peaks.py montilla instant 1536  # strip height

Since S8.3 the render units go by strips (``strips.strip_rows`` by default);
the optional third argument forces a height, which is how the per-strip
memory model in ``budget`` was calibrated.

Each unit appends one JSON line to ``data/bench/s8/render-peaks.jsonl``.
Tiles go to ``data/bench/s8/<city>/tiles``, never to the artifacts' own.
"""

import json
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from shade_core.artifacts import load_metadata
from shade_core.config import load_city
from shade_core.solar import sun_position
from shade_pipeline import strips
from shade_pipeline.grid import grid_shape, transform_from_bbox
from shade_pipeline.shade_raster import (
    ROOF_DISTANCE_FILENAME,
    compute_state_raster,
    write_mask_distances,
)
from shade_pipeline.tiles import RenderJob, bounds_wgs84, render_unit

UNITS = ("distances", "instant", "canopy", "buildings", "relief", "state")
RENDER_UNITS = ("instant", "canopy", "buildings", "relief")
INSTANT = "2026-12-21T10:00"  # local; low winter sun, the most tiles written
OUT = Path("data/bench/s8")
RESULTS = OUT / "render-peaks.jsonl"


def status() -> dict[str, int]:
    """VmHWM, VmRSS, RssAnon and RssFile of this process, in bytes."""
    wanted = ("VmHWM", "VmRSS", "RssAnon", "RssFile")
    found = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, rest = line.partition(":")
        if key in wanted:
            found[key] = int(rest.split()[0]) * 1024
    return found


class Sampler(threading.Thread):
    """(seconds since start, VmRSS, RssAnon) every 20 ms."""

    def __init__(self, start: float) -> None:
        super().__init__(daemon=True)
        self.start_t = start
        self.samples: list[tuple[float, int, int]] = []
        self.stop = threading.Event()

    def take(self) -> None:
        now = status()
        self.samples.append((time.monotonic() - self.start_t, now["VmRSS"], now["RssAnon"]))

    def run(self) -> None:
        while not self.stop.wait(0.02):
            self.take()


def peaks(samples: list[tuple[float, int, int]], t0: float, t1: float) -> dict[str, int]:
    window = [s for s in samples if t0 <= s[0] < t1]
    if not window:
        return {"rss": 0, "anon": 0}
    return {"rss": max(s[1] for s in window), "anon": max(s[2] for s in window)}


def run_unit(city: str, unit: str, strip_rows: int | None = None) -> dict[str, object]:
    config = load_city(Path("cities") / f"{city}.yaml")
    artifact_dir = Path("data/cities") / config.id / "v1"
    metadata = load_metadata(artifact_dir)
    rows, cols = grid_shape(metadata.bbox, metadata.resolution_m)
    west, south, east, north = bounds_wgs84(metadata.crs, metadata.bbox)
    when = datetime.fromisoformat(INSTANT).replace(tzinfo=ZoneInfo(config.timezone))
    sun = sun_position((south + north) / 2.0, (west + east) / 2.0, when)
    tiles_dir = OUT / city / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    work = OUT / city / "work"
    work.mkdir(parents=True, exist_ok=True)
    job = RenderJob(
        artifact_dir=artifact_dir,
        tiles_dir=tiles_dir,
        transform=transform_from_bbox(metadata.bbox, metadata.resolution_m),
        crs=metadata.crs,
        bounds=(west, south, east, north),
        min_zoom=12,
        max_zoom=19,
        city_name=config.name,
        attribution=tuple(metadata.attribution),
        when=when if unit == "instant" else None,
        sun=sun if unit == "instant" else None,
        static=unit if unit in ("canopy", "buildings", "relief") else None,
        work_dir=work,
        strip_rows=strip_rows,
    )

    base = status()
    start = time.monotonic()
    sampler = Sampler(start)
    sampler.take()
    sampler.start()
    state_s = None
    if unit in RENDER_UNITS:
        result = render_unit(job)
        state_s = result.state_s if unit == "instant" else None
    elif unit == "state":
        compute_state_raster(artifact_dir, sun, strip_rows=strip_rows)
    else:  # distances: what build_tiles pays once per render
        write_mask_distances(artifact_dir, work)
    elapsed = time.monotonic() - start
    sampler.stop.set()
    sampler.join()
    sampler.take()
    end = status()

    record: dict[str, object] = {
        "city": city,
        "unit": unit,
        "instant": INSTANT if unit in ("instant", "state") else None,
        "rows": rows,
        "cols": cols,
        "mpx": round(rows * cols / 1e6, 3),
        "strip_rows": strip_rows or strips.strip_rows(rows, cols),
        "elapsed_s": round(elapsed, 2),
        "base_hwm_b": base["VmHWM"],
        "base_anon_b": base["RssAnon"],
        "hwm_b": end["VmHWM"],
        "peak_anon_b": max(s[2] for s in sampler.samples),
        "at": datetime.now().isoformat(timespec="seconds"),
    }
    if state_s is not None:
        record["split_s"] = round(state_s, 2)
        record["first"] = peaks(sampler.samples, 0.0, state_s)
        record["second"] = peaks(sampler.samples, state_s, elapsed + 1.0)
    return record


def main() -> None:
    city = sys.argv[1]
    if len(sys.argv) > 2:
        unit = sys.argv[2]
        if unit in RENDER_UNITS and not (OUT / city / "work" / ROOF_DISTANCE_FILENAME).exists():
            subprocess.run([sys.executable, __file__, city, "distances"], check=True)
        record = run_unit(city, unit, int(sys.argv[3]) if len(sys.argv) > 3 else None)
        OUT.mkdir(parents=True, exist_ok=True)
        with RESULTS.open("a") as sink:
            sink.write(json.dumps(record) + "\n")
        print(json.dumps(record))
        return
    for unit in UNITS:
        subprocess.run([sys.executable, __file__, city, unit], check=True)


if __name__ == "__main__":
    main()
