"""Where LiDAR files come from.

A :class:`LidarSource` yields the LAZ/LAS files covering a (padded) city
bbox. :class:`LocalDirectory` serves hand-downloaded tiles; the automated
CNIG driver lives in :mod:`shade_pipeline.cnig` (it wraps the download
center's contract-less internal endpoints, so it stays isolated behind this
interface and ends by delegating selection and coverage checks back to
:class:`LocalDirectory` over its cache).

A city with a computation area only has to be covered under the area: the
rest of the padded bbox is margin, read for its obstacles, and on a coast part
of it is sea that no provider publishes a sheet for. The build reports how
much of the margin is left without points (see :func:`lidar_footprint`).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import laspy
from shapely import box, unary_union
from shapely.geometry.base import BaseGeometry

from shade_core.config import Bbox


class CoverageError(RuntimeError):
    """The available files do not cover the requested (padded) bbox."""


class LidarSource(Protocol):
    def files_covering(
        self, bbox: Bbox, buffer_m: float, required: BaseGeometry | None = None
    ) -> list[Path]:
        """Files touching ``bbox`` expanded by ``buffer_m`` meters, which must cover it.

        With ``required``, only that geometry (the computation area) has to be
        covered; the rest of the padded bbox takes whatever files touch it.
        """
        ...


def _refuse_two_editions(directory: Path, paths: Sequence[Path]) -> None:
    """Fail when two files are the same sheet, before their points are read twice.

    The CNIG replaces a sheet's edition in place: the 2024 flight of Andalusia
    went from ``...-NPC01.laz`` (the initial automatic classification) to
    ``...-NPC02.LAZ`` (the basic edition) in 2026-12. A directory holding both
    would feed every point of that square to the rasterizer twice, with two
    classifications, and nothing downstream would notice.
    """
    # Imported here: cnig builds on this module.
    from shade_pipeline.cnig import parse_tile_name

    by_sheet: dict[tuple[int, int], list[str]] = {}
    for path in paths:
        key = parse_tile_name(path.name)
        if key is not None:
            by_sheet.setdefault(key, []).append(path.name)
    repeated = [names for names in by_sheet.values() if len(names) > 1]
    if repeated:
        listing = "; ".join(" and ".join(sorted(names)) for names in repeated)
        raise CoverageError(
            f"{directory} holds two editions of the same sheet ({listing}); keep one "
            "(for the CNIG, the higher NPC is the more edited classification)"
        )


def lidar_footprint(paths: Sequence[Path], tolerance_m: float = 1.0) -> BaseGeometry:
    """Union of the files' extents, each grown by ``tolerance_m`` (see LocalDirectory)."""
    return unary_union([_extent(path).buffer(tolerance_m, join_style="mitre") for path in paths])


def _extent(path: Path) -> BaseGeometry:
    with laspy.open(path) as reader:
        mins, maxs = reader.header.mins, reader.header.maxs
    return box(float(mins[0]), float(mins[1]), float(maxs[0]), float(maxs[1]))


@dataclass(frozen=True)
class LocalDirectory:
    """LAZ/LAS files sitting in a directory, e.g. hand-downloaded PNOA tiles.

    File extents come from the LAS header (mins/maxs), which bound the
    *points*, not the nominal tile. Real PNOA tiles quantize coordinates to
    millimeters and their last row of points sits just inside the nominal
    edge, so adjacent tiles leave millimeter seams between their extents --
    gaps a plain union never closes, no matter how the *outer* boundary is
    relaxed. Each footprint is therefore buffered by
    ``coverage_tolerance_m`` (mitre join keeps corners square) before the
    union, absorbing both the perimeter shortfall and the internal seams.
    """

    directory: Path
    coverage_tolerance_m: float = 1.0

    def files_covering(
        self, bbox: Bbox, buffer_m: float, required: BaseGeometry | None = None
    ) -> list[Path]:
        min_x, min_y, max_x, max_y = bbox
        target = box(min_x - buffer_m, min_y - buffer_m, max_x + buffer_m, max_y + buffer_m)
        must = target if required is None else required.intersection(target)
        selected: list[Path] = []
        footprints = []
        # Match the extension case-insensitively: the CNIG serves some blocks
        # as .LAZ (2nd coverage) and others as .laz (3rd), and Linux globbing
        # is case-sensitive -- a case mismatch silently finds zero files.
        tiles = [
            *self.directory.glob("*.laz", case_sensitive=False),
            *self.directory.glob("*.las", case_sensitive=False),
        ]
        for path in sorted(tiles):
            footprint = _extent(path)
            if footprint.intersects(target):
                selected.append(path)
                footprints.append(footprint.buffer(self.coverage_tolerance_m, join_style="mitre"))
        _refuse_two_editions(self.directory, selected)
        if not footprints or not unary_union(footprints).contains(must):
            what = (
                f"bbox {bbox} plus a {buffer_m} m buffer"
                if required is None
                else f"the computation area of bbox {bbox}"
            )
            raise CoverageError(
                f"LAZ files under {self.directory} do not cover {what} "
                f"(found {len(selected)} intersecting files)"
            )
        return selected
