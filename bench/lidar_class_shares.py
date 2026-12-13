"""Share of each point class per LiDAR sheet, to catch sheets with a class missing.

Found on Barcelona (2026-12-12): two ICGC sheets, 431582 and 433584, carry no
building points at all (class 6), where their neighbours have ~21%; their roofs
come as class 1 (unclassified) and 5 (high vegetation). The DSM is still right,
since it keeps every first return, but the landcover label is not, and the map
shows each sheet as a 1 km square of shade painted over the roofs. A count per
sheet finds them in two minutes, before a build rather than after a render.

Lists the sheets with the lowest building share, and those with more than 10%
unclassified points. Forest and sea sheets legitimately have no buildings; a
dense urban sheet with none is the defect.

    uv run python bench/lidar_class_shares.py data/lidar/barcelona --workers 12

shade-docs: learning/icgc-lidar.md
"""

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import laspy
import numpy as np


def shares(path: Path) -> tuple[str, int, float, float, float, float]:
    classes = np.asarray(laspy.read(path).classification)
    total = len(classes)

    def share(code: int) -> float:
        return 100.0 * float((classes == code).sum()) / max(total, 1)

    # ICGC names the sheet ``full1km431582``, CNIG ``431-4583``.
    match = re.search(r"full1km(\d{6})|(\d{3}-\d{4})", path.name)
    name = (match.group(1) or match.group(2)) if match else path.stem
    return name, total, share(6), share(1), share(5), share(2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--show", type=int, default=25)
    args = parser.parse_args()
    # Case-insensitive like ``LocalDirectory``: CNIG serves ``.LAZ``.
    paths = sorted(
        [
            *args.directory.glob("*.laz", case_sensitive=False),
            *args.directory.glob("*.las", case_sensitive=False),
        ]
    )
    with ProcessPoolExecutor(args.workers) as executor:
        rows = sorted(executor.map(shares, paths), key=lambda row: row[2])
    print("sheet          points  building  unclass  high-veg  ground  (% of points)")
    for name, total, building, unclassified, high_veg, ground in rows[: args.show]:
        print(
            f"{name:8} {total:>12} {building:8.2f} {unclassified:8.2f}"
            f" {high_veg:9.2f} {ground:7.2f}"
        )
    suspicious = [(row[0], round(row[3], 1), round(row[2], 1)) for row in rows if row[3] > 10]
    print("over 10% unclassified (sheet, unclassified, building):", suspicious)


if __name__ == "__main__":
    main()
