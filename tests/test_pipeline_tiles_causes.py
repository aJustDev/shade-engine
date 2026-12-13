"""The tiles by causes (fase 14): one cast set per instant, the causes in its palette."""

import io
import json
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import mercantile
import numpy as np
import pytest
import rasterio
from PIL import Image
from pmtiles.reader import MmapSource, Reader
from pyproj import Transformer
from scipy import ndimage

from conftest import (
    CUBE_CITY,
    GROVE_BLOCK,
    GROVE_DECIDUOUS_CROWN,
    GROVE_EVERGREEN_CROWN,
    grove_centre,
    grove_config,
)
from shade_core import artifacts
from shade_core.solar import sun_position
from shade_pipeline.recolor import LIGHT, recolor_city
from shade_pipeline.shade_raster import STATE_SHADE_VEGETATION, STATE_SUN, compute_state_rasters
from shade_pipeline.tiles import (
    CANOPY_CLASS_DECIDUOUS,
    CANOPY_CLASS_EVERGREEN,
    CANOPY_TILES_FILENAME,
    CAST_CLASSES,
    CAST_OUTSIDE,
    MANIFEST_FILENAME,
    TREES_LEAFY,
    build_tiles,
    cast_class_is_painted,
)

WINTER_NOON = datetime(2026, 12, 21, 13, 20, tzinfo=ZoneInfo("Europe/Madrid"))


@pytest.fixture(scope="module")
def grove_tiles(grove_city: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("grove_tiles")
    target = root / "grove" / "v1"
    shutil.copytree(grove_city, target)
    return build_tiles(grove_config(root), target, [WINTER_NOON], min_zoom=15, max_zoom=18)


def _index_at(path: Path, x: float, y: float, zoom: int) -> int:
    lon, lat = Transformer.from_crs(CUBE_CITY.crs, "EPSG:4326", always_xy=True).transform(x, y)
    tile = mercantile.tile(lon, lat, zoom)
    with open(path, "rb") as handle:
        data = Reader(MmapSource(handle)).get(zoom, tile.x, tile.y)
    assert data is not None
    image = Image.open(io.BytesIO(data))
    assert image.mode == "P"
    mx, my = mercantile.xy(lon, lat)
    bounds = mercantile.xy_bounds(tile)
    px = int((mx - bounds.left) / (bounds.right - bounds.left) * image.width)
    py = int((bounds.top - my) / (bounds.top - bounds.bottom) * image.height)
    index = image.getpixel((px, py))
    assert isinstance(index, int)
    return index


def _cast_path(tiles_dir: Path) -> Path:
    manifest = json.loads((tiles_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    return tiles_dir / str(manifest["instants"][0]["urls"]["cast"]).split("?")[0]


def test_the_painting_rule_has_one_truth_table() -> None:
    """The rule the viewer applies, for every class, toggle and leaf state."""
    for index in CAST_CLASSES:
        nothing = cast_class_is_painted(index, skyline=False, trees=False, leaves=True)
        assert not nothing
    skyline_only = [
        i for i in CAST_CLASSES if cast_class_is_painted(i, skyline=True, trees=False, leaves=True)
    ]
    assert skyline_only == [1, 3, 5, 7]
    leafy_trees = [
        i for i in CAST_CLASSES if cast_class_is_painted(i, skyline=False, trees=True, leaves=True)
    ]
    assert leafy_trees == [2, 3, 4, 5]
    bare_trees = [
        i for i in CAST_CLASSES if cast_class_is_painted(i, skyline=False, trees=True, leaves=False)
    ]
    assert bare_trees == [2, 3, 6, 7]
    assert not any(
        cast_class_is_painted(CAST_OUTSIDE, skyline=True, trees=True, leaves=leaves)
        for leaves in (True, False)
    )


def test_the_manifest_is_schema_3_and_says_what_every_index_means(grove_tiles: Path) -> None:
    manifest = json.loads((grove_tiles / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 3
    (instant,) = manifest["instants"]
    assert set(instant["urls"]) == {"cast"}
    assert "url" not in instant, "no legacy alias: a schema-2 client refuses this file anyway"
    assert [entry["index"] for entry in manifest["cast_classes"]] == list(CAST_CLASSES)
    assert manifest["cast_classes"][5] == {"index": 5, "skyline": True, "trees": "with_leaves"}
    assert manifest["cast_classes"][-1]["outside"] is True
    assert [entry["crown"] for entry in manifest["canopy_classes"][:3]] == [
        None,
        "evergreen",
        "deciduous",
    ]
    assert manifest["leaf_calendar"] == {"leaf_on": "04-10", "leaf_off": "12-01"}


def test_a_city_without_inventory_declares_no_calendar(built_city: Path, tmp_path: Path) -> None:
    target = tmp_path / "city"
    shutil.copytree(built_city, target)
    tiles_dir = build_tiles(CUBE_CITY, target, [WINTER_NOON], min_zoom=15, max_zoom=15)
    manifest = json.loads((tiles_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 3
    assert "leaf_calendar" not in manifest


def test_the_crowns_carry_their_habit_and_a_roof_is_outside(grove_tiles: Path) -> None:
    canopy = grove_tiles / CANOPY_TILES_FILENAME
    assert _index_at(canopy, *grove_centre(GROVE_DECIDUOUS_CROWN), 18) == CANOPY_CLASS_DECIDUOUS
    assert _index_at(canopy, *grove_centre(GROVE_EVERGREEN_CROWN), 18) == CANOPY_CLASS_EVERGREEN
    assert _index_at(_cast_path(grove_tiles), *grove_centre(GROVE_BLOCK), 18) == CAST_OUTSIDE


def test_the_shadow_of_a_deciduous_tree_is_shade_only_with_leaves(
    grove_city: Path, grove_tiles: Path
) -> None:
    """Where the leafy and the bare state differ, outside any crown, the class says so."""
    metadata = artifacts.load_metadata(grove_city)
    west, _, _, north = metadata.bbox
    sun = sun_position(37.88, -4.78, WINTER_NOON)
    leafy, leafless = compute_state_rasters(grove_city, sun)
    with rasterio.open(grove_city / artifacts.CANOPY_FILENAME) as src:
        canopy = src.read(1) != 0
    shadow = (leafy == STATE_SHADE_VEGETATION) & (leafless == STATE_SUN) & ~canopy
    inner = ndimage.binary_erosion(shadow, np.ones((3, 3), bool))
    assert inner.any(), "the deciduous crown should cast a leafy-only shadow at this instant"
    row, col = (int(a[0]) for a in np.nonzero(inner))
    x, y = west + col + 0.5, north - row - 0.5
    assert _index_at(_cast_path(grove_tiles), x, y, 18) >> 1 == TREES_LEAFY


def test_the_light_tree_keeps_the_indices(grove_tiles: Path) -> None:
    """Recolouring rewrites colours only: the client decodes the same classes."""
    root = grove_tiles.parent.parent.parent
    report = recolor_city(root, "grove", LIGHT)
    cast = _cast_path(grove_tiles)
    light = report.destination / cast.name
    point = grove_centre(GROVE_BLOCK)
    assert _index_at(light, *point, 18) == _index_at(cast, *point, 18) == CAST_OUTSIDE
