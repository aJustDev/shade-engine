"""S8.2: the instant's stack in RAM (MemoryFile) or on disk, with a real cache.

`tiles._as_dataset` keeps the stack the warper reads as an in-memory GTiff,
and its docstring says why: the same instant of ``cordoba-test`` took 68 s
from a MemoryFile and 137 s from a temporary GTiff. That was measured with the
render's GDAL block cache at **512 bytes** (fixed in `85b0504`), so the warper
re-decoded every block for every tile and the file system paid for it twice.
S8.3 wants to write the stack strip by strip into a file and warp from it;
whether that is affordable is this measurement.

The gate, written in the milestone before measuring: **if disk costs at most
20% more time than RAM, the strips go to disk**; otherwise they reproject from
an overlapping window in RAM, the expensive design, and S8.3 is replanned.

``disk`` swaps `_as_dataset` for the same tiled GTiff written to
``data/bench/s8/<city>/stack`` (same filesystem as the artifacts) and opened
from there, under the same 64 MiB block cache. Nothing else changes: the
numpy stack stays alive during the warp exactly as in ``ram``, so the memory
difference is only the MemoryFile's copy moving to the page cache. Measured
warm: the file is read right after being written, which is the regime while
RAM allows; a cold read is not measured here.

Every run hashes the PMTiles it wrote: the two variants must agree byte for
byte, or the comparison is between two different renders.

One variant per process, alternated (ram, disk, disk, ram, ...), as the bench
rules ask (`banco-de-medidas`: the first of a batch reads ~6% slow)::

    uv run python bench/s8_stack_disk.py montilla 3

Results go to ``data/bench/s8/stack-ram-disk.jsonl``.
"""

import hashlib
import itertools
import json
import os
import statistics
import subprocess
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import rasterio

import s8_render_peaks
from shade_pipeline import tiles

RESULTS = s8_render_peaks.OUT / "stack-ram-disk.jsonl"
_counter = itertools.count()


def _disk_dataset(city: str):  # type: ignore[no-untyped-def]
    stack_dir = s8_render_peaks.OUT / city / "stack"
    stack_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def as_dataset(bands, transform, crs, nodata) -> Generator[rasterio.DatasetReader]:  # type: ignore[no-untyped-def]
        count, rows, cols = bands.shape
        path = stack_dir / f"stack-{os.getpid()}-{next(_counter)}.tif"
        try:
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                width=cols,
                height=rows,
                count=count,
                dtype=bands.dtype.name,
                crs=crs,
                transform=transform,
                nodata=nodata,
                tiled=True,
                blockxsize=tiles.TILE_SIZE,
                blockysize=tiles.TILE_SIZE,
                bigtiff="IF_SAFER",
            ) as dataset:
                dataset.write(bands)
            with rasterio.open(path) as source:
                yield source
        finally:
            path.unlink(missing_ok=True)

    return as_dataset


def one(city: str, variant: str) -> None:
    if variant == "disk":
        tiles._as_dataset = _disk_dataset(city)
    record = s8_render_peaks.run_unit(city, "instant")
    tiles_dir = s8_render_peaks.OUT / city / "tiles"
    digest = hashlib.sha256()
    for path in sorted(
        tiles_dir.glob(
            f"shade-{s8_render_peaks.INSTANT.replace('-', '').replace(':', '')}-*.pmtiles"
        )
    ):
        digest.update(path.read_bytes())
    record["stack"] = variant
    record["pmtiles_sha256"] = digest.hexdigest()
    with RESULTS.open("a") as sink:
        sink.write(json.dumps(record) + "\n")
    print(json.dumps({k: record[k] for k in ("city", "stack", "elapsed_s", "hwm_b")}))


def summary(city: str) -> None:
    rows = [json.loads(line) for line in RESULTS.read_text().splitlines()]
    rows = [r for r in rows if r["city"] == city]
    mib = 1024 * 1024
    medians = {}
    for variant in ("ram", "disk"):
        runs = [r for r in rows if r["stack"] == variant]
        times = [r["elapsed_s"] for r in runs]
        medians[variant] = statistics.median(times)
        print(
            f"{city} {variant:4}: {len(runs)} runs, times {times}, median {medians[variant]:.1f} s,"
            f" VmHWM {max(r['hwm_b'] for r in runs) / mib:.0f} MiB,"
            f" write-phase anon {max(r['second']['anon'] for r in runs) / mib:.0f} MiB"
        )
    hashes = {r["pmtiles_sha256"] for r in rows}
    ratio = medians["disk"] / medians["ram"]
    print(
        f"{city}: disk / ram = {ratio:.3f} ({100 * (ratio - 1):+.1f}%); "
        f"{'same' if len(hashes) == 1 else 'DIFFERENT'} PMTiles across {len(rows)} runs"
    )
    print(f"GATE (<= +20%): {'disk' if ratio <= 1.20 else 'RAM window, replan S8.3'}")


def main() -> None:
    city = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2] in ("ram", "disk"):
        one(city, sys.argv[2])
        return
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    order = []
    for rep in range(reps):
        order += ["ram", "disk"] if rep % 2 == 0 else ["disk", "ram"]
    for variant in order:
        subprocess.run([sys.executable, __file__, city, variant], check=True)
    summary(city)


if __name__ == "__main__":
    main()
