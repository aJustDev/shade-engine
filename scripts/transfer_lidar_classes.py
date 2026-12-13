"""Give an ICGC sheet the classification of its CNIG twin, keeping the ICGC geometry.

Three ICGC sheets of Barcelona (431582, 433584, 429576) carry no building class
at all: their roofs come as unclassified (1) and high vegetation (5). The CNIG
serves the same flight, reclassified by the IGN, with buildings. Measured on
the pairs (2026-12-13), the two files hold the same laser pulses:

- 98% of the CNIG points have a twin in the ICGC sheet with the same GPS time
  and return number, at the same X and Y to the millimetre;
- the CNIG heights sit a constant 4-5 cm lower (a different geoid, most
  likely), and the CNIG keeps ~55% of the points, the same share in every
  class (a uniform thinning).

So the ICGC geometry (twice the density, the same heights as the neighbouring
sheets) can keep its points and take the CNIG labels:

1. An ICGC point the ICGC classed as noise or overlap (7, 12, 18) keeps its
   class. Those are the classes the build drops, so the surface model of the
   repaired sheet stays exactly the one the ICGC points make; the script checks
   it at the end, cell by cell.
2. A point with a CNIG twin takes the twin's class, unless the twin is noise or
   overlap in the CNIG's eyes (then rule 3).
3. Any other point takes the class of the nearest CNIG point that is neither
   noise nor overlap, in 3D, with the CNIG heights raised by the measured
   offset.

The output keeps the ICGC header and naming (``full1km431582``, plus a
``-clases-cnig`` suffix), so the build reads it as the same sheet. Prints its
progress as it goes.

    uv run python scripts/transfer_lidar_classes.py --out-dir data/lidar/barcelona-reparadas \\
        --pair data/lidar/barcelona/lidar-territorial-v3r1-full1km431582-2021-2023.laz \\
               data/lidar/barcelona/cnig/PNOA_2021_CAT_431-4583_H31_NPC02.LAZ

shade-docs: learning/icgc-lidar.md
"""

import argparse
import time
from pathlib import Path

import laspy
import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree

KEPT = (7, 12, 18)
"""Classes the build drops (noise, overlap, air): they keep the ICGC's verdict."""

GPS_TICKS = 10_000_000
"""GPS time is matched at 0.1 microseconds, which tells pulses apart."""

_started = time.monotonic()


def say(message: str) -> None:
    print(f"[{time.monotonic() - _started:6.1f}s] {message}", flush=True)


def pulse_keys(las: laspy.LasData) -> npt.NDArray[np.int64]:
    """One integer per point: GPS time in ticks, with the return number below it."""
    ticks = np.round(np.asarray(las.gps_time) * GPS_TICKS).astype(np.int64)
    return ticks * 16 + np.asarray(las.return_number).astype(np.int64)


def shares(classes: npt.NDArray[np.uint8]) -> str:
    values, counts = np.unique(classes, return_counts=True)
    total = len(classes)
    pairs = zip(values, counts, strict=True)
    return ", ".join(f"{int(v)}: {100 * c / total:.1f}%" for v, c in pairs if c / total >= 0.001)


def surface(las: laspy.LasData, classes: npt.NDArray[np.uint8]) -> npt.NDArray[np.float64]:
    """Max height of the kept first returns per 1 m cell, as the build bins it."""
    x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)
    keep = (np.asarray(las.return_number) == 1) & ~np.isin(classes, KEPT)
    x0, y0 = np.floor(x.min()), np.floor(y.min())
    cols = int(np.ceil(x.max() - x0)) + 1
    cell = (np.floor(y - y0).astype(np.int64) * cols + np.floor(x - x0).astype(np.int64))[keep]
    grid = np.full(int(cell.max()) + 1, -np.inf)
    np.maximum.at(grid, cell, z[keep])
    return grid


def transfer(icgc_path: Path, cnig_path: Path, out_dir: Path) -> Path:
    say(f"{icgc_path.name}: reading the ICGC sheet")
    icgc = laspy.read(icgc_path)
    say(f"  {len(icgc.points):,} points; classes {shares(np.asarray(icgc.classification))}")
    say(f"{cnig_path.name}: reading the CNIG twin")
    cnig = laspy.read(cnig_path)
    cnig_classes = np.asarray(cnig.classification)
    say(f"  {len(cnig.points):,} points; classes {shares(cnig_classes)}")

    icgc_keys, cnig_keys = pulse_keys(icgc), pulse_keys(cnig)
    unique, first, counts = np.unique(cnig_keys, return_index=True, return_counts=True)
    usable = counts == 1  # a key seen twice in the CNIG is ambiguous: no twin
    unique, first = unique[usable], first[usable]
    slot = np.clip(np.searchsorted(unique, icgc_keys), 0, len(unique) - 1)
    twin = np.where(unique[slot] == icgc_keys, first[slot], -1)
    keyed = twin >= 0

    ix, iy, iz = np.asarray(icgc.x), np.asarray(icgc.y), np.asarray(icgc.z)
    cx, cy, cz = np.asarray(cnig.x), np.asarray(cnig.y), np.asarray(cnig.z)
    # The same GPS time and return number is not always the same pulse: on
    # Barcelona a few keys pair points tens of metres apart (two channels of
    # the sensor firing at once, most likely). A twin also has to be in the
    # same place, to the centimetre; the others go to the nearest neighbour.
    near = np.zeros(len(twin), dtype=bool)
    near[keyed] = (np.abs(cx[twin[keyed]] - ix[keyed]) < 0.01) & (
        np.abs(cy[twin[keyed]] - iy[keyed]) < 0.01
    )
    matched = keyed & near
    twin[~matched] = -1
    dz = cz[twin[matched]] - iz[matched]
    offset = float(np.median(dz))
    say(
        f"  twins: {matched.mean() * 100:.1f}% of the ICGC points"
        f" ({matched.sum() / len(cnig.points) * 100:.1f}% of the CNIG ones);"
        f" {(keyed & ~near).sum():,} same-key pairs rejected for being elsewhere;"
        f" dz median {offset:+.3f} m"
        f" (p5 {np.percentile(dz, 5):+.3f}, p95 {np.percentile(dz, 95):+.3f})"
    )
    if matched.sum() < 0.9 * len(cnig.points):
        raise SystemExit("fewer than 90% of the CNIG points have a twin: not the same flight")

    original = np.asarray(icgc.classification).copy()
    result = original.copy()
    kept = np.isin(original, KEPT)
    twin_class = np.zeros_like(original)
    twin_class[matched] = cnig_classes[twin[matched]]
    copy = ~kept & matched & ~np.isin(twin_class, KEPT)
    result[copy] = twin_class[copy]
    nearest = ~kept & ~copy
    say(
        f"  rule 1, ICGC noise/overlap kept: {kept.sum():,};"
        f" rule 2, class of the twin: {copy.sum():,};"
        f" rule 3, nearest CNIG point: {nearest.sum():,}"
    )

    labelled = ~np.isin(cnig_classes, KEPT)
    say(f"  building the 3D index over {labelled.sum():,} labelled CNIG points")
    tree = cKDTree(np.column_stack([cx[labelled], cy[labelled], cz[labelled] - offset]))
    labels = cnig_classes[labelled]
    todo = np.flatnonzero(nearest)
    chunk = 2_000_000
    distances = np.empty(len(todo))
    for start in range(0, len(todo), chunk):
        part = todo[start : start + chunk]
        distance, index = tree.query(np.column_stack([ix[part], iy[part], iz[part]]), workers=-1)
        result[part] = labels[index]
        distances[start : start + len(part)] = distance
        say(f"  nearest neighbour: {min(start + chunk, len(todo)):,} of {len(todo):,}")
    if len(todo):
        say(
            f"  distance to the nearest labelled CNIG point: median {np.median(distances):.2f} m,"
            f" p95 {np.percentile(distances, 95):.2f} m, max {distances.max():.2f} m"
        )

    same = np.array_equal(surface(icgc, original), surface(icgc, result))
    say(f"  surface model identical to the ICGC one: {'yes' if same else 'NO'}")
    if not same:
        raise SystemExit("the repaired sheet would change the surface model; nothing written")

    icgc.classification = result
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{icgc_path.stem}-clases-cnig{icgc_path.suffix}"
    say(f"  writing {out}")
    icgc.write(out)
    say(f"  done; classes now {shares(result)}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pair", nargs=2, type=Path, action="append", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    for index, (icgc_path, cnig_path) in enumerate(args.pair, start=1):
        say(f"=== sheet {index} of {len(args.pair)} ===")
        transfer(icgc_path, cnig_path, args.out_dir)
    say("all sheets repaired")


if __name__ == "__main__":
    main()
