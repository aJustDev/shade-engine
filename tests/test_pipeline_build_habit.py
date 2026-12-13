"""A build with a species inventory: the habit raster, the two cubes, the record."""

from pathlib import Path

import numpy as np
import pytest
import rasterio

import laz_fixture
import synthetic
from conftest import CUBE_CITY
from shade_core import artifacts
from shade_core.artifacts import load_metadata
from shade_core.config import LeafCalendarConfig, LeafHabitConfig
from shade_core.engine import ARTIFACT_ENGINE_VERSION
from shade_core.shade import LeafHabit
from shade_pipeline.build import build_city
from shade_pipeline.sources import LocalDirectory
from shade_pipeline.verify import verify_artifacts

GROUND, BUILDING, HIGH_VEGETATION = 2, 6, 5
DECIDUOUS_CROWN = (40.0, 48.0, 40.0, 48.0)  # x0, x1, y0, y1 in scene metres
EVERGREEN_CROWN = (70.0, 78.0, 60.0, 68.0)
BLOCK = (55.0, 65.0, 20.0, 30.0)


def _inside(x: np.ndarray, y: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    x0, x1, y0, y1 = box
    return (x >= x0) & (x < x1) & (y >= y0) & (y < y1)


def _write_grove(path: Path) -> None:
    """Ground, one block and two rough crowns, one first return per cell."""
    size = synthetic.SIZE
    row, col = np.mgrid[0:size, 0:size]
    x = (col + 0.5).astype(np.float64).ravel()
    y = (size - row - 0.5).astype(np.float64).ravel()
    rng = np.random.default_rng(14)
    crown = _inside(x, y, DECIDUOUS_CROWN) | _inside(x, y, EVERGREEN_CROWN)
    block = _inside(x, y, BLOCK)
    z = np.where(crown, 8.0 + rng.uniform(0, 1.5, len(x)), np.where(block, 15.0, 0.0))
    classification = np.where(crown, HIGH_VEGETATION, np.where(block, BUILDING, GROUND))
    origin_x, origin_y = synthetic.UTM_ORIGIN
    laz_fixture.write_laz(path, x + origin_x, y + origin_y, z, classification.astype(np.uint8))


def _centre(box: tuple[float, float, float, float]) -> tuple[float, float]:
    x0, x1, y0, y1 = box
    return synthetic.UTM_ORIGIN[0] + (x0 + x1) / 2, synthetic.UTM_ORIGIN[1] + (y0 + y1) / 2


@pytest.fixture(scope="module")
def grove_city(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("grove")
    (root / "lidar").mkdir()
    _write_grove(root / "lidar" / "grove.laz")
    (root / "trees").mkdir()
    (dx, dy), (ex, ey) = _centre(DECIDUOUS_CROWN), _centre(EVERGREEN_CROWN)
    (root / "trees" / "inventory.csv").write_text(
        f"x,y,especie\n{dx},{dy},126\n{ex},{ey},108\n0,0,126\n", encoding="utf-8"
    )
    (root / "leaf-habit.csv").write_text(
        "especie_id,nom_cientific,habit,reason\n"
        "126,Platanus x acerifolia,deciduous,description\n"
        "108,Pinus pinea,evergreen,description\n",
        encoding="utf-8",
    )
    config = CUBE_CITY.model_copy(
        update={
            "id": "grove",
            "leaf_habit": LeafHabitConfig(
                inventory=[str(root / "trees" / "*.csv")],
                x_column="x",
                y_column="y",
                species_column="especie",
                table=str(root / "leaf-habit.csv"),
                calendar=LeafCalendarConfig(leaf_on="04-10", leaf_off="12-01"),
            ),
        }
    )
    return build_city(config, LocalDirectory(root / "lidar"), root / "data")


def test_each_crown_takes_the_habit_of_its_tree(grove_city: Path) -> None:
    with rasterio.open(grove_city / artifacts.LEAF_HABIT_FILENAME) as src:
        habit = src.read(1)
        transform = src.transform
    for box, expected in (
        (DECIDUOUS_CROWN, LeafHabit.DECIDUOUS),
        (EVERGREEN_CROWN, LeafHabit.EVERGREEN),
    ):
        row, col = rasterio.transform.rowcol(transform, *_centre(box))
        assert habit[row, col] == expected
    with rasterio.open(grove_city / artifacts.LANDCOVER_FILENAME) as src:
        block_row, block_col = rasterio.transform.rowcol(src.transform, *_centre(BLOCK))
    assert habit[block_row, block_col] == LeafHabit.NONE, "a roof has no habit"


def test_the_build_writes_both_cubes_and_they_verify(grove_city: Path) -> None:
    assert (grove_city / artifacts.HORIZON_EVERGREEN_FILENAME).exists()
    assert (grove_city / artifacts.HORIZON_DECIDUOUS_FILENAME).exists()
    results = {result.name: result for result in verify_artifacts(grove_city)}
    assert results["horizon by habit"].passed
    assert all(result.passed for result in results.values())
    with rasterio.open(grove_city / artifacts.HORIZON_DECIDUOUS_FILENAME) as src:
        assert src.read().any(), "the deciduous crown raises some horizon"


def test_the_metadata_records_where_the_habit_came_from(grove_city: Path) -> None:
    metadata = load_metadata(grove_city)
    assert metadata.engine_version == ARTIFACT_ENGINE_VERSION == 2
    record = metadata.leaf_habit
    assert record is not None
    assert record.source is not None and len(record.source) == 1
    assert len(record.source_sha256) == 1
    assert record.table_sha256 is not None
    assert record.trees == 2, "the third tree is outside the padded bbox"
    assert record.cells_deciduous > 0 and record.cells_evergreen > 0
    assert (
        record.cells_by_nearest_tree + record.cells_by_patch + record.cells_by_default
        == record.cells_evergreen + record.cells_deciduous
    )


def test_a_city_without_inventory_is_all_evergreen_by_declaration(built_city: Path) -> None:
    metadata = load_metadata(built_city)
    assert metadata.leaf_habit is not None
    assert metadata.leaf_habit.source is None
    assert metadata.leaf_habit.default == "evergreen"
    assert metadata.leaf_habit.cells_deciduous == 0
    assert (built_city / artifacts.HORIZON_EVERGREEN_FILENAME).exists()
    assert not (built_city / artifacts.HORIZON_DECIDUOUS_FILENAME).exists()


def test_an_inventory_glob_that_matches_nothing_fails_the_build(tmp_path: Path) -> None:
    (tmp_path / "lidar").mkdir()
    _write_grove(tmp_path / "lidar" / "grove.laz")
    config = CUBE_CITY.model_copy(
        update={
            "id": "grove",
            "leaf_habit": LeafHabitConfig(
                inventory=[str(tmp_path / "nowhere" / "*.csv")],
                x_column="x",
                y_column="y",
                species_column="especie",
                table=str(tmp_path / "leaf-habit.csv"),
                calendar=LeafCalendarConfig(leaf_on="04-10", leaf_off="12-01"),
            ),
        }
    )
    with pytest.raises(FileNotFoundError, match="nothing matches"):
        build_city(config, LocalDirectory(tmp_path / "lidar"), tmp_path / "data")


@pytest.mark.parametrize("hour", [9, 13, 17])
def test_the_raster_and_the_point_engine_agree_with_and_without_leaves(
    grove_city: Path, hour: int
) -> None:
    """Pixel by pixel, both leaf states, except exact float ties on any skyline."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from shade_core.shade import ShadeState, ShadeType, is_shaded
    from shade_core.solar import sun_position
    from shade_pipeline.shade_raster import (
        STATE_SHADE_BOTH,
        STATE_SHADE_BUILDING,
        STATE_SHADE_OTHER,
        STATE_SHADE_VEGETATION,
        STATE_SUN,
        compute_state_rasters,
    )

    codes = {
        (ShadeState.SUN, None): STATE_SUN,
        (ShadeState.SHADE, ShadeType.BUILDING): STATE_SHADE_BUILDING,
        (ShadeState.SHADE, ShadeType.VEGETATION): STATE_SHADE_VEGETATION,
        (ShadeState.SHADE, ShadeType.BOTH): STATE_SHADE_BOTH,
        (ShadeState.SHADE, None): STATE_SHADE_OTHER,
    }
    sun = sun_position(
        37.88, -4.78, datetime(2026, 12, 21, hour, 0, tzinfo=ZoneInfo("Europe/Madrid"))
    )
    leafy, leafless = compute_state_rasters(grove_city, sun)
    assert (leafy != leafless).any(), "the deciduous crown has to make a difference"
    scene = artifacts.load_scene(grove_city)
    metadata = load_metadata(grove_city)
    min_x, _, _, max_y = metadata.bbox
    skylines = [
        grid
        for grid in (scene.horizon_noveg, scene.horizon_evergreen, scene.horizon_deciduous)
        if grid is not None
    ]
    mismatches = []
    rows, cols = leafy.shape
    for row in range(rows):
        for col in range(cols):
            x, y = min_x + col + 0.5, max_y - row - 0.5
            if any(
                abs(sun.elevation_deg - grid.horizon_at(x, y, sun.azimuth_deg)) < 1e-6
                for grid in skylines
            ):
                continue
            for leaves, state in ((True, leafy), (False, leafless)):
                result = is_shaded(scene, x, y, sun, leaves)
                expected = codes[(result.state, result.shade_type)]
                if int(state[row, col]) != expected:
                    mismatches.append((row, col, leaves, expected, int(state[row, col])))
    assert not mismatches, mismatches[:10]
