"""Selecting and validating local LiDAR tiles against a padded bbox."""

from pathlib import Path

import numpy as np
import pytest
from shapely import box

import laz_fixture
from shade_pipeline.sources import CoverageError, LocalDirectory, lidar_footprint


def _write_tile(path: Path, min_x: float, min_y: float, max_x: float, max_y: float) -> None:
    """A minimal tile: ground points at the four corners."""
    xs = np.array([min_x, max_x, min_x, max_x])
    ys = np.array([min_y, min_y, max_y, max_y])
    laz_fixture.write_laz(path, xs, ys, np.zeros(4), np.full(4, 2, dtype=np.uint8))


def test_selects_only_intersecting_files(tmp_path: Path) -> None:
    _write_tile(tmp_path / "west.laz", 0.5, 0.5, 59.5, 119.5)
    _write_tile(tmp_path / "east.laz", 60.5, 0.5, 119.5, 119.5)
    files = LocalDirectory(tmp_path).files_covering((10.0, 10.0, 50.0, 50.0), 5.0)
    assert [path.name for path in files] == ["west.laz"]


def test_seam_gaps_between_tiles_are_absorbed(tmp_path: Path) -> None:
    # Real PNOA tiles quantize to mm: the west tile's points end just short
    # of the shared edge, leaving a hairline seam no outer tolerance fixes.
    # (The fixture's 1 cm LAS scale makes the gap 0.01 m instead of 0.001.)
    _write_tile(tmp_path / "west.laz", 0.0, 0.0, 59.99, 120.0)
    _write_tile(tmp_path / "east.laz", 60.0, 0.0, 120.0, 120.0)
    files = LocalDirectory(tmp_path).files_covering((10.0, 10.0, 110.0, 110.0), 5.0)
    assert [path.name for path in files] == ["east.laz", "west.laz"]


def test_matches_uppercase_extension(tmp_path: Path) -> None:
    # The CNIG serves 2nd-coverage tiles as .LAZ; Linux globbing is
    # case-sensitive, so a lowercase-only glob would silently find zero files.
    _write_tile(tmp_path / "tile.laz", 0.5, 0.5, 119.5, 119.5)
    (tmp_path / "tile.laz").rename(tmp_path / "TILE.LAZ")
    files = LocalDirectory(tmp_path).files_covering((10.0, 10.0, 110.0, 110.0), 5.0)
    assert [path.name for path in files] == ["TILE.LAZ"]


def test_two_editions_of_the_same_sheet_are_refused(tmp_path: Path) -> None:
    """NPC01 and NPC02 of one PNOA sheet would feed its points twice."""
    _write_tile(tmp_path / "PNOA-2024-AND-366-4141-H30-NPC01.laz", 0.5, 0.5, 119.5, 119.5)
    _write_tile(tmp_path / "PNOA-2024-AND-366-4141-H30-NPC02.LAZ", 0.5, 0.5, 119.5, 119.5)
    with pytest.raises(CoverageError, match="two editions of the same sheet"):
        LocalDirectory(tmp_path).files_covering((10.0, 10.0, 110.0, 110.0), 5.0)


def test_raises_when_union_does_not_cover(tmp_path: Path) -> None:
    _write_tile(tmp_path / "west.laz", 0.5, 0.5, 59.5, 119.5)
    with pytest.raises(CoverageError, match="do not cover"):
        LocalDirectory(tmp_path).files_covering((10.0, 10.0, 110.0, 50.0), 5.0)


def test_raises_on_empty_directory(tmp_path: Path) -> None:
    with pytest.raises(CoverageError):
        LocalDirectory(tmp_path).files_covering((0.0, 0.0, 10.0, 10.0), 0.0)


def test_with_an_area_only_the_area_has_to_be_covered(tmp_path: Path) -> None:
    """The coastal case: the margin runs into sea that has no sheet at all.

    The single tile covers the west half; the area sits inside it, the padded
    bbox does not. Without the area this is the error above.
    """
    _write_tile(tmp_path / "west.laz", 0.0, 0.0, 60.0, 120.0)
    area = box(10.0, 10.0, 50.0, 110.0)
    files = LocalDirectory(tmp_path).files_covering((10.0, 10.0, 110.0, 110.0), 5.0, area)
    assert [path.name for path in files] == ["west.laz"]


def test_an_area_reaching_past_the_files_still_raises(tmp_path: Path) -> None:
    _write_tile(tmp_path / "west.laz", 0.0, 0.0, 60.0, 120.0)
    area = box(10.0, 10.0, 80.0, 110.0)
    with pytest.raises(CoverageError, match="computation area"):
        LocalDirectory(tmp_path).files_covering((10.0, 10.0, 110.0, 110.0), 5.0, area)


def test_footprint_is_the_union_of_the_grown_extents(tmp_path: Path) -> None:
    _write_tile(tmp_path / "west.laz", 0.0, 0.0, 59.99, 120.0)
    _write_tile(tmp_path / "east.laz", 60.0, 0.0, 120.0, 120.0)
    footprint = lidar_footprint(sorted(tmp_path.glob("*.laz")))
    assert footprint.contains(box(0.0, 0.0, 120.0, 120.0))  # seam absorbed
    assert footprint.area == pytest.approx(122.0 * 122.0)
