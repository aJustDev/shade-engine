"""Strips: a city produced a band of rows at a time equals the city produced whole.

The fixture cities are 80 x 80, smaller than one 256 px block and square, so a
swapped row/column offset or a transposed slice would pass every test built on
them. These use non-square rasters several blocks tall, with the edges of the
strips falling on purpose where the data is awkward (NaN holes, block borders).
"""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import rasterio
from numpy.testing import assert_array_equal
from rasterio.transform import from_origin

from shade_core import artifacts
from shade_core.solar import SunPosition
from shade_pipeline import strips
from shade_pipeline.cog import write_cog
from shade_pipeline.relief import hillshade
from shade_pipeline.shade_raster import (
    InstantSources,
    compute_state_raster,
    npy_shape,
    read_npy_rows,
    signed_distance,
    signed_distance_by_strips,
)
from shade_pipeline.tiles import (
    RELIEF_SMOOTH_SIGMA_PX,
    RenderJob,
    _illumination_rows,
    _pmtiles_writer,
    _write_stack,
)

ROWS, COLS = 300, 200  # taller than wide, and more than one 256 px block of rows
CRS = "EPSG:25830"
TRANSFORM = from_origin(350_000.0, 4_150_000.0, 1.0, 1.0)
SUN = SunPosition(azimuth_deg=131.7, elevation_deg=18.3)


def _synthetic_city(directory: Path, rng: np.random.Generator, *, noveg: bool = True) -> Path:
    """The five rasters an instant reads, random, non-square, as real COGs."""
    directory.mkdir()
    horizon = rng.integers(0, 256, size=(8, ROWS, COLS), dtype=np.uint8)
    write_cog(
        directory / artifacts.HORIZON_FILENAME,
        horizon,
        TRANSFORM,
        CRS,
        tags={"angle_max_deg": "60.0"},
    )
    blocker = rng.choice(np.array([0, 1, 2, 3, 255], dtype=np.uint8), size=(8, ROWS, COLS))
    write_cog(directory / artifacts.BLOCKER_CLASS_FILENAME, blocker, TRANSFORM, CRS)
    if noveg:
        lowered = np.minimum(horizon, rng.integers(0, 256, size=horizon.shape, dtype=np.uint8))
        write_cog(directory / artifacts.HORIZON_NOVEG_FILENAME, lowered, TRANSFORM, CRS)
    canopy = (rng.random((ROWS, COLS)) < 0.2).astype(np.uint8)
    write_cog(directory / artifacts.CANOPY_FILENAME, canopy, TRANSFORM, CRS)
    coverage = (rng.random((ROWS, COLS)) < 0.7).astype(np.uint8)
    write_cog(directory / artifacts.COVERAGE_FILENAME, coverage, TRANSFORM, CRS)
    return directory


@pytest.mark.parametrize("noveg", [True, False])
@pytest.mark.parametrize("height", [1, 7, 64, 256])
def test_instant_sources_by_strips_equal_the_whole(
    tmp_path: Path, height: int, noveg: bool
) -> None:
    city = _synthetic_city(tmp_path / "city", np.random.default_rng(3), noveg=noveg)
    with InstantSources(city, SUN) as sources:
        assert (sources.rows, sources.cols) == (ROWS, COLS)
        whole_fields = sources.fields(0, ROWS)
        whole_state = sources.state(0, ROWS)
        spans = list(strips.strip_spans(ROWS, height))
        by_strips = [sources.fields(a, b) for a, b in spans]
        states = [sources.state(a, b) for a, b in spans]
    for index, whole in enumerate(whole_fields):
        assert_array_equal(np.concatenate([part[index] for part in by_strips]), whole)
    assert_array_equal(np.concatenate(states), whole_state)


def test_state_raster_by_strips_equals_the_whole(tmp_path: Path) -> None:
    city = _synthetic_city(tmp_path / "city", np.random.default_rng(5))
    whole = compute_state_raster(city, SUN, strip_rows=ROWS)
    for height in (1, 7, None):
        assert_array_equal(compute_state_raster(city, SUN, strip_rows=height), whole)


@pytest.mark.parametrize("height", [1, 7, 256, 600])
def test_the_stack_on_disk_reads_back_what_was_written(tmp_path: Path, height: int) -> None:
    rows, cols = 600, 300
    rng = np.random.default_rng(11)
    continuous = rng.standard_normal((4, rows, cols)).astype(np.float32)
    continuous[0, :3, :5] = np.nan
    categorical = rng.integers(0, 256, size=(2, rows, cols), dtype=np.uint8)
    job = RenderJob(
        artifact_dir=tmp_path,
        tiles_dir=tmp_path,
        transform=TRANSFORM,
        crs=CRS,
        bounds=(0.0, 0.0, 1.0, 1.0),
        min_zoom=14,
        max_zoom=14,
        city_name="Synthetic",
        attribution=(),
        strip_rows=height,
    )
    fields_path, labels_path = _write_stack(
        tmp_path,
        job,
        rows=rows,
        cols=cols,
        fields_count=4,
        labels_count=2,
        produce=lambda a, b: (continuous[:, a:b], categorical[:, a:b]),
    )
    with rasterio.open(fields_path) as fields, rasterio.open(labels_path) as labels:
        assert_array_equal(fields.read(), continuous)
        assert_array_equal(labels.read(), categorical)
        assert (fields.block_shapes[0], labels.block_shapes[0]) == ((256, 256), (256, 256))


@pytest.mark.parametrize("height", [1, 2, 7, 13])
def test_the_relief_by_strips_is_bit_exact(tmp_path: Path, height: int) -> None:
    """A focal operation by strips: the halo has to reproduce the whole raster."""
    rng = np.random.default_rng(17)
    surface = (rng.standard_normal((ROWS, COLS)) * 4.0 + 150.0).astype(np.float32)
    # Holes right at strip borders and in the halo, where a short halo shows.
    for row in (0, 6, 7, 12, 13, 14, 63, 64, 255, 256, ROWS - 1):
        surface[row, row % COLS : row % COLS + 3] = np.nan
    # A plain GTiff and not write_cog: its readback check compares with
    # array_equal, and NaN never equals NaN. The build's DSMs have no holes.
    path = tmp_path / "dsm.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=COLS,
        height=ROWS,
        count=1,
        dtype="float32",
        crs=CRS,
        transform=TRANSFORM,
        tiled=True,
        blockxsize=256,
        blockysize=256,
    ) as dst:
        dst.write(surface[np.newaxis])
    whole = hillshade(surface, 1.0, smooth_sigma_px=RELIEF_SMOOTH_SIGMA_PX)
    with rasterio.open(path) as dsm:
        by_strips = np.concatenate(
            [_illumination_rows(dsm, a, b, 1.0) for a, b in strips.strip_spans(ROWS, height)]
        )
    assert_array_equal(by_strips, whole)


def test_npy_rows_are_read_without_mapping_the_file(tmp_path: Path) -> None:
    array = np.random.default_rng(23).standard_normal((37, 53)).astype(np.float32)
    path = tmp_path / "field.npy"
    np.save(path, array)
    assert npy_shape(path) == (37, 53)
    for start, stop in [(0, 37), (0, 1), (5, 6), (10, 29), (36, 37)]:
        assert_array_equal(read_npy_rows(path, start, stop), array[start:stop])


def test_default_strip_height_is_aligned_floored_and_capped() -> None:
    assert strips.strip_rows(6414, 4253) == 1536  # Montilla: 5 strips
    assert strips.strip_rows(2324, 3978) == 2048  # Lucena: 2 strips
    assert strips.strip_rows(16444, 14508) == 512  # Barcelona: the floor
    assert strips.strip_rows(860, 1489) == 860  # montilla-test: one strip
    assert strips.strip_rows(100, 10**6) == 100  # never taller than the raster
    assert list(strips.strip_spans(10, 3)) == [(0, 3), (3, 6), (6, 9), (9, 10)]
    with pytest.raises(ValueError, match="at least 1 row"):
        list(strips.strip_spans(10, 0))


def test_a_copied_city_without_coverage_reads_as_all_covered(
    built_city: Path, tmp_path: Path
) -> None:
    """No ``coverage.tif``: the uncovered band is zeros, strip by strip."""
    target = tmp_path / "city"
    shutil.copytree(built_city, target)
    assert not (target / artifacts.COVERAGE_FILENAME).exists()
    with InstantSources(target, SUN) as sources:
        assert sources.coverage is None


@pytest.mark.parametrize("height", [1, 7, None])
def test_signed_distance_by_strips_is_bit_exact(height: int | None) -> None:
    """The parent's distance by strips, against scipy's whole transform."""
    rng = np.random.default_rng(29)
    masks = [
        rng.random((ROWS, COLS)) < 0.05,  # sparse blobs: long distances
        rng.random((ROWS, COLS)) < 0.6,  # dense: short ones
        np.zeros((ROWS, COLS), dtype=bool),  # no mask at all
        np.ones((ROWS, COLS), dtype=bool),  # nothing but mask
    ]
    single = np.zeros((ROWS, COLS), dtype=bool)
    single[ROWS - 3, 2] = True  # one pixel in a corner
    masks.append(single)
    for mask in masks:
        assert_array_equal(signed_distance_by_strips(mask, height), signed_distance(mask))


def test_the_pmtiles_spool_lives_where_it_is_told(tmp_path: Path) -> None:
    """The writer's tile spool goes to the unit's scratch, not the default /tmp.

    Where /tmp is a tmpfs those bytes are RAM no process peak shows; a wide
    render pool filled it with one archive per output per worker.
    """
    spool = tmp_path / "spool"
    spool.mkdir()
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.exists():
        pytest.skip("no procfs")
    with open(tmp_path / "out.pmtiles", "wb") as handle:
        writer = _pmtiles_writer(handle, spool)
        target = os.readlink(fd_dir / str(writer.tile_f.fileno()))
        writer.tile_f.close()
    assert target.startswith(str(spool))
