"""Shade tiles: state raster parity with the engine, PMTiles output, manifest."""

import io
import json
import re
import shutil
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import mercantile
import numpy as np
import pytest
import rasterio
import yaml
from numpy.testing import assert_array_equal
from PIL import Image
from pmtiles.reader import MmapSource, Reader
from pmtiles.tile import Compression, TileType
from pyproj import Transformer
from scipy import ndimage
from typer.testing import CliRunner

import synthetic
from conftest import CUBE_CITY
from shade_core import artifacts
from shade_core.config import load_city
from shade_core.shade import (
    OPAQUE_CANOPY_CAVEAT,
    Landcover,
    ShadeResult,
    ShadeState,
    ShadeType,
    is_shaded,
)
from shade_core.solar import SunPosition, sun_position
from shade_pipeline import budget
from shade_pipeline import tiles as tiles_module
from shade_pipeline.budget import MemoryBudgetError
from shade_pipeline.cadastre import (
    CADASTRE_FILENAME,
    CADASTRE_SUMMARY_FILENAME,
    CATASTRO_ATTRIBUTION,
)
from shade_pipeline.cli import app
from shade_pipeline.cog import write_cog
from shade_pipeline.grid import transform_from_bbox
from shade_pipeline.relief import hillshade
from shade_pipeline.shade_raster import (
    CANOPY_DISTANCE_FILENAME,
    CROWN_HABIT_FILENAME,
    ROOF_DISTANCE_FILENAME,
    STATE_OUTSIDE,
    STATE_SHADE_BOTH,
    STATE_SHADE_BUILDING,
    STATE_SHADE_OTHER,
    STATE_SHADE_VEGETATION,
    STATE_SUN,
    InstantSources,
    compute_state_raster,
    compute_state_rasters,
    read_shade_fields,
    signed_distance,
    signed_distance_and_nearest,
    write_mask_distances,
)
from shade_pipeline.tiles import (
    BASEMAP_FILENAME,
    BUILDINGS_COLORS,
    BUILDINGS_TILES_FILENAME,
    CANOPY_COLORS,
    CANOPY_TILES_FILENAME,
    CAST_CLASSES,
    CAST_OUTSIDE,
    LADDER_PRESET_2026,
    MANIFEST_FILENAME,
    OUTLINES_FILENAME,
    PALETTE_STATES,
    RELIEF_COLORS,
    RELIEF_NONE,
    RELIEF_SMOOTH_SIGMA_PX,
    RELIEF_STATES,
    RELIEF_TILES_FILENAME,
    RELIEF_TONES,
    SHADE_COLORS,
    STATIC_FILENAMES,
    TILES_DIRNAME,
    RenderJob,
    _instant_plans,
    _outputs,
    _static_plan,
    bounds_wgs84,
    build_tiles,
    city_ladder,
    city_ladder_instants,
    palette_bytes,
    render_unit,
    season_preset_instants,
    transparent_states,
    write_instant_pmtiles,
    write_pyramids,
)

CORDOBA_LAT, CORDOBA_LON = 37.88, -4.78
NEAR = (
    synthetic.UTM_ORIGIN[0] + synthetic.QUERY_X,
    synthetic.UTM_ORIGIN[1] + synthetic.CUBE_NORTH_WALL_Y + 10.0,
)
WINTER_NOON = datetime(2026, 12, 21, 13, 20, tzinfo=ZoneInfo("Europe/Madrid"))
SUMMER_NOON = datetime(2026, 6, 21, 14, 20, tzinfo=ZoneInfo("Europe/Madrid"))

_STATE_OF_RESULT = {
    (ShadeState.SUN, None): STATE_SUN,
    (ShadeState.SHADE, ShadeType.BUILDING): STATE_SHADE_BUILDING,
    (ShadeState.SHADE, ShadeType.VEGETATION): STATE_SHADE_VEGETATION,
    (ShadeState.SHADE, ShadeType.BOTH): STATE_SHADE_BOTH,
    (ShadeState.SHADE, None): STATE_SHADE_OTHER,
    # The raster has no state for the relief; it stays with "other".
    (ShadeState.SHADE, ShadeType.TERRAIN): STATE_SHADE_OTHER,
}


def _overwrite_band(artifact_dir: Path, filename: str, row: int, col: int, value: int) -> None:
    """Set one pixel across every band of a cube, in place on disk."""
    with rasterio.open(artifact_dir / filename) as src:
        cube = src.read()
        tags = src.tags()
        transform = src.transform
        crs = str(src.crs)
    cube[:, row, col] = value
    write_cog(artifact_dir / filename, cube, transform, crs, tags=tags)


def _shaded_by_building(artifact_dir: Path, sun: SunPosition) -> tuple[int, int]:
    """A pixel well inside a building's shadow, not on its rim.

    Raster order alone would return a pixel on the *edge* of the shade, and the
    edge is exactly what the tiles no longer place on the 1 m lattice: since
    the verdict is thresholded on the tile grid, a point 0.4 m from the rim can
    legitimately come out sunlit at z18. Eroding first keeps these tests about
    what they are about -- which layer a state lands in -- instead of about
    sub-pixel boundary placement, which has its own tests.
    """
    state = compute_state_raster(artifact_dir, sun)
    shade = state == STATE_SHADE_BUILDING
    assert shade.any(), "fixture has no building shade at this instant"
    inner = ndimage.binary_erosion(shade, np.ones((5, 5), bool))
    rows, cols = np.nonzero(inner if inner.any() else shade)
    return int(rows[0]), int(cols[0])


def _expected_state(result: ShadeResult) -> int:
    return _STATE_OF_RESULT[(result.state, result.shade_type)]


def _decode_tile(
    reader: Reader, crs: str, x: float, y: float, zoom: int
) -> tuple[Image.Image, int, int]:
    """The decoded PNG tile containing projected (x, y), plus the pixel offsets."""
    to_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = to_wgs84.transform(x, y)
    tile = mercantile.tile(lon, lat, zoom)
    data = reader.get(tile.z, tile.x, tile.y)
    assert data is not None
    image = Image.open(io.BytesIO(data))
    merc_x, merc_y = mercantile.xy(lon, lat)
    tile_bounds = mercantile.xy_bounds(tile.x, tile.y, tile.z)
    resolution = (tile_bounds.right - tile_bounds.left) / image.width
    px = int((merc_x - tile_bounds.left) / resolution)
    py = int((tile_bounds.top - merc_y) / resolution)
    return image, px, py


def _rgba_at(reader: Reader, crs: str, x: float, y: float, zoom: int) -> tuple[int, int, int, int]:
    image, px, py = _decode_tile(reader, crs, x, y, zoom)
    pixel = image.convert("RGBA").getpixel((px, py))
    assert isinstance(pixel, tuple) and len(pixel) == 4
    return (pixel[0], pixel[1], pixel[2], pixel[3])


def _index_at(reader: Reader, crs: str, x: float, y: float, zoom: int) -> int:
    """The raw palette index, which is the class itself in the sets by causes."""
    image, px, py = _decode_tile(reader, crs, x, y, zoom)
    assert image.mode == "P"
    index = image.getpixel((px, py))
    assert isinstance(index, int)
    return index


def _state_at(reader: Reader, crs: str, x: float, y: float, zoom: int) -> int:
    """The raw palette state code: distinguishes OUTSIDE from SUN (both alpha 0)."""
    image, px, py = _decode_tile(reader, crs, x, y, zoom)
    assert image.mode == "P"
    index = image.getpixel((px, py))
    assert isinstance(index, int)
    return PALETTE_STATES[index]


@pytest.mark.parametrize("when", [WINTER_NOON, SUMMER_NOON], ids=["winter", "summer"])
def test_state_raster_parity_with_engine(built_city: Path, when: datetime) -> None:
    """Every pixel agrees with is_shaded, except exact float-boundary ties."""
    sun = sun_position(CORDOBA_LAT, CORDOBA_LON, when)
    state = compute_state_raster(built_city, sun)
    scene = artifacts.load_scene(built_city)
    metadata = artifacts.load_metadata(built_city)
    min_x, _, _, max_y = metadata.bbox
    resolution = metadata.resolution_m

    rows, cols = state.shape
    mismatches = []
    for row in range(rows):
        for col in range(cols):
            x = min_x + (col + 0.5) * resolution
            y = max_y - (row + 0.5) * resolution
            if abs(sun.elevation_deg - scene.horizon.horizon_at(x, y, sun.azimuth_deg)) < 1e-6:
                continue  # legitimate float-boundary tie, either verdict is fine
            expected = _expected_state(is_shaded(scene, x, y, sun))
            if int(state[row, col]) != expected:
                mismatches.append((row, col, expected, int(state[row, col])))
    assert not mismatches, mismatches[:10]


def test_state_raster_rejects_night(built_city: Path) -> None:
    midnight = sun_position(CORDOBA_LAT, CORDOBA_LON, WINTER_NOON.replace(hour=23))
    with pytest.raises(ValueError, match="night"):
        compute_state_raster(built_city, midnight)


def test_state_raster_canopy_overrides_sun(built_city: Path, tmp_path: Path) -> None:
    """A pixel under the canopy mask is vegetation-shaded even where the horizon says sun."""
    target = tmp_path / "city"
    shutil.copytree(built_city, target)
    with rasterio.open(target / artifacts.CANOPY_FILENAME) as src:
        canopy = src.read()[0]
        transform = src.transform
        crs = str(src.crs)
    row, col = 5, 7  # far from the cube: sunlit at both golden instants
    # Written directly: at this flat pixel dsm == dtm, so the height-threshold
    # formula would say False. The file, not the formula, must drive the
    # override.
    canopy[row, col] = 1
    write_cog(target / artifacts.CANOPY_FILENAME, canopy, transform, crs)

    sun = sun_position(CORDOBA_LAT, CORDOBA_LON, SUMMER_NOON)
    state = compute_state_raster(target, sun)
    assert int(state[row, col]) == STATE_SHADE_VEGETATION


def test_state_raster_splits_vegetation_by_the_counterfactual(
    legacy_city: Path, tmp_path: Path
) -> None:
    """Same crown, two answers, decided by what the sky looks like without it.

    The blocker class is forced to VEGETATION on a pixel the cube shades, which
    is the Corredera case in miniature: a crown wins the argmax over a wall
    that closes the sky anyway. That is how artifacts from before fase 14
    answer, and they still load; the answer by cause is the next test.
    """
    sun = sun_position(CORDOBA_LAT, CORDOBA_LON, WINTER_NOON)
    built_city = legacy_city
    row, col = _shaded_by_building(built_city, sun)

    both = tmp_path / "both"
    shutil.copytree(built_city, both)
    _overwrite_band(both, artifacts.BLOCKER_CLASS_FILENAME, row, col, Landcover.VEGETATION)
    assert int(compute_state_raster(both, sun)[row, col]) == STATE_SHADE_BOTH

    only_trees = tmp_path / "only-trees"
    shutil.copytree(built_city, only_trees)
    _overwrite_band(only_trees, artifacts.BLOCKER_CLASS_FILENAME, row, col, Landcover.VEGETATION)
    # Open the vegetation-free sky at that pixel: now the crown is all there is.
    _overwrite_band(only_trees, artifacts.HORIZON_NOVEG_FILENAME, row, col, 0)
    assert int(compute_state_raster(only_trees, sun)[row, col]) == STATE_SHADE_VEGETATION


def test_state_raster_by_cause_splits_by_the_two_skylines(built_city: Path, tmp_path: Path) -> None:
    """Fase 14: the tree skyline and the one without trees, each asked on its own.

    A pixel in a building's shadow becomes BOTH when the evergreen columns
    shade it too, VEGETATION when the vegetation-free sky is then opened, and
    a deciduous skyline only counts with leaves.
    """
    sun = sun_position(CORDOBA_LAT, CORDOBA_LON, WINTER_NOON)
    row, col = _shaded_by_building(built_city, sun)

    both = tmp_path / "both"
    shutil.copytree(built_city, both)
    _overwrite_band(both, artifacts.HORIZON_EVERGREEN_FILENAME, row, col, 255)
    assert int(compute_state_raster(both, sun)[row, col]) == STATE_SHADE_BOTH

    only_trees = tmp_path / "only-trees"
    shutil.copytree(both, only_trees)
    _overwrite_band(only_trees, artifacts.HORIZON_NOVEG_FILENAME, row, col, 0)
    assert int(compute_state_raster(only_trees, sun)[row, col]) == STATE_SHADE_VEGETATION

    deciduous = tmp_path / "deciduous"
    shutil.copytree(built_city, deciduous)
    _overwrite_band(deciduous, artifacts.HORIZON_NOVEG_FILENAME, row, col, 0)
    with rasterio.open(deciduous / artifacts.HORIZON_EVERGREEN_FILENAME) as src:
        cube, tags, transform, crs = src.read(), src.tags(), src.transform, str(src.crs)
    cube[:] = 0
    cube[:, row, col] = 255
    write_cog(deciduous / artifacts.HORIZON_DECIDUOUS_FILENAME, cube, transform, crs, tags=tags)
    leafy, leafless = compute_state_rasters(deciduous, sun)
    assert int(leafy[row, col]) == STATE_SHADE_VEGETATION
    assert int(leafless[row, col]) == STATE_SUN
    assert_array_equal(compute_state_raster(deciduous, sun, leaves=False), leafless)


def test_state_raster_canopy_inside_building_shade_is_both(
    built_city: Path, tmp_path: Path
) -> None:
    """Standing under a tree in a wall's shadow: felling it changes nothing."""
    sun = sun_position(CORDOBA_LAT, CORDOBA_LON, WINTER_NOON)
    row, col = _shaded_by_building(built_city, sun)
    target = tmp_path / "city"
    shutil.copytree(built_city, target)
    with rasterio.open(target / artifacts.CANOPY_FILENAME) as src:
        canopy = src.read()[0]
        transform = src.transform
        crs = str(src.crs)
    canopy[row, col] = 1
    write_cog(target / artifacts.CANOPY_FILENAME, canopy, transform, crs)

    assert int(compute_state_raster(target, sun)[row, col]) == STATE_SHADE_BOTH


def test_shade_that_holds_without_trees_goes_to_the_building_set(
    legacy_city: Path, tmp_path: Path
) -> None:
    """A BOTH pixel paints in the building set and stays out of the trees set.

    That is the whole point of the split: unchecking trees must not erase
    shade the buildings cast anyway. The two sets of schema 2, as an artifact
    from before fase 14 still renders them.
    """
    built_city = legacy_city
    sun = sun_position(CORDOBA_LAT, CORDOBA_LON, WINTER_NOON)
    row, col = _shaded_by_building(built_city, sun)
    target = tmp_path / "city"
    shutil.copytree(built_city, target)
    _overwrite_band(target, artifacts.BLOCKER_CLASS_FILENAME, row, col, Landcover.VEGETATION)

    metadata = artifacts.load_metadata(target)
    min_x, _, _, max_y = metadata.bbox
    point = (
        min_x + (col + 0.5) * metadata.resolution_m,
        max_y - (row + 0.5) * metadata.resolution_m,
    )

    tiles_dir = build_tiles(CUBE_CITY, target, [WINTER_NOON], min_zoom=14, max_zoom=18)
    manifest = json.loads((tiles_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    urls = manifest["instants"][0]["urls"]

    with open(tiles_dir / str(urls["building"]).split("?")[0], "rb") as handle:
        reader = Reader(MmapSource(handle))
        assert _rgba_at(reader, metadata.crs, *point, 18) == SHADE_COLORS[STATE_SHADE_BUILDING]
        assert _state_at(reader, metadata.crs, *point, 18) == STATE_SHADE_BUILDING
    with open(tiles_dir / str(urls["trees"]).split("?")[0], "rb") as handle:
        # Read at min_zoom: with nothing left for the trees set, the archive
        # holds only its blank overview tiles.
        reader = Reader(MmapSource(handle))
        assert _rgba_at(reader, metadata.crs, *point, 14)[3] == 0


# ------------------------------------------------------------------- relief


def _relief_state_at(reader: Reader, crs: str, x: float, y: float, zoom: int) -> int:
    """The relief's own palette code, which is not a shade verdict."""
    image, px, py = _decode_tile(reader, crs, x, y, zoom)
    assert image.mode == "P"
    index = image.getpixel((px, py))
    assert isinstance(index, int)
    return RELIEF_STATES[index]


def test_the_relief_is_rendered_and_announced(built_city: Path, tmp_path: Path) -> None:
    # Into a copy, never into the session fixture: `build_tiles` writes a
    # `tiles/` directory next to the rasters, and the next test to copytree
    # that fixture inherits it.
    target = tmp_path / "city"
    shutil.copytree(built_city, target)

    tiles_dir = build_tiles(CUBE_CITY, target, [WINTER_NOON], min_zoom=14, max_zoom=18)
    manifest = json.loads((tiles_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))

    assert (tiles_dir / RELIEF_TILES_FILENAME).exists()
    assert str(manifest["relief_url"]).startswith(RELIEF_TILES_FILENAME)
    # Additive, like every field before it; the fixture is a fase 14 artifact.
    assert manifest["schema_version"] == 3


def test_the_vector_outlines_are_written_and_announced(built_city: Path, tmp_path: Path) -> None:
    """The layer a 1 m raster cannot draw, and the manifest key that offers it.

    The synthetic city is one box, so the outline is one polygon: whatever the
    regularization does to a real town, here it has a rectangle and it has to
    hand back a rectangle.
    """
    target = tmp_path / "city"
    shutil.copytree(built_city, target)

    tiles_dir = build_tiles(CUBE_CITY, target, [WINTER_NOON], min_zoom=14, max_zoom=18)
    manifest = json.loads((tiles_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))

    collection = json.loads((tiles_dir / OUTLINES_FILENAME).read_text(encoding="utf-8"))
    (feature,) = collection["features"]
    assert feature["geometry"]["type"] == "Polygon"
    assert len(feature["geometry"]["coordinates"][0]) - 1 == 4
    assert str(manifest["outlines_url"]).startswith(OUTLINES_FILENAME)
    assert manifest["colors"]["outline"]
    # No cadastre source was handed in, so the key must be absent rather than
    # advertised and 404: the viewer believes these keys.
    assert "cadastre_url" not in manifest
    assert not (tiles_dir / CADASTRE_FILENAME).exists()
    assert manifest["schema_version"] == 3


def test_the_cadastre_layer_brings_its_attribution_with_it(
    built_city: Path, tmp_path: Path
) -> None:
    """Credit is a condition of using the layer, not a courtesy.

    And it travels in the manifest because that is where the viewer reads
    attribution from -- adding the layer without it would publish the cadastre's
    work unattributed. The render does not fetch the layer any more (that is
    the ``cadastre`` step); it declares what is on disk, summary included, so
    a step that ran before the render is not undone by it.
    """
    target = tmp_path / "city"
    shutil.copytree(built_city, target)
    tiles_dir = target / TILES_DIRNAME
    tiles_dir.mkdir()
    (tiles_dir / CADASTRE_FILENAME).write_text(
        json.dumps({"type": "FeatureCollection", "features": [{"type": "Feature"}]})
    )
    (tiles_dir / CADASTRE_SUMMARY_FILENAME).write_text(
        json.dumps({"windows": 4, "fetched": 3, "cached": 0, "failed": 1, "buildings": 1})
    )

    build_tiles(CUBE_CITY, target, [WINTER_NOON], min_zoom=14, max_zoom=18)
    manifest = json.loads((tiles_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))

    assert str(manifest["cadastre_url"]).startswith(CADASTRE_FILENAME)
    assert manifest["cadastre"] == {
        "windows": 4,
        "fetched": 3,
        "cached": 0,
        "failed": 1,
        "buildings": 1,
    }
    assert CATASTRO_ATTRIBUTION in manifest["attribution"]


def test_the_relief_shades_the_roof_and_leaves_the_street_alone(
    built_city: Path, tmp_path: Path
) -> None:
    """What the flat footprint cannot do: tell one part of a building from another.

    The synthetic city is a single box, so its roof is flat and its walls are a
    step. That is enough to need more than one tone -- and the ground around it
    still has to paint nothing at all.
    """
    target = tmp_path / "city"
    shutil.copytree(built_city, target)
    metadata = artifacts.load_metadata(target)
    with rasterio.open(target / artifacts.LANDCOVER_FILENAME) as src:
        landcover = src.read(1)
    rows, cols = np.nonzero(landcover == Landcover.BUILDING)
    min_x, _, _, max_y = metadata.bbox
    resolution = metadata.resolution_m

    def point(row: int, col: int) -> tuple[float, float]:
        return (min_x + (col + 0.5) * resolution, max_y - (row + 0.5) * resolution)

    tiles_dir = build_tiles(CUBE_CITY, target, [WINTER_NOON], min_zoom=14, max_zoom=18)
    with open(tiles_dir / RELIEF_TILES_FILENAME, "rb") as handle:
        reader = Reader(MmapSource(handle))
        tones = {
            _relief_state_at(reader, metadata.crs, *point(int(row), int(col)), 18)
            for row, col in zip(rows, cols, strict=True)
        }
        ground = _relief_state_at(reader, metadata.crs, *NEAR, 18)

    assert tones - {RELIEF_NONE}, "the building has to paint something"
    assert len(tones & set(RELIEF_TONES)) > 1, f"one tone is a flat fill, not a relief: {tones}"
    assert ground == RELIEF_NONE


def test_a_set_carries_its_own_palette_vocabulary() -> None:
    """Five entries either way, and the order is the file format.

    The relief needed four tones plus nothing, which does not fit the five
    shade verdicts -- hence the palette moving from a module constant to a
    property of each output.
    """
    rgb, trns = palette_bytes(RELIEF_COLORS, RELIEF_STATES)

    assert len(rgb) == 3 * len(RELIEF_STATES)
    assert len(trns) == len(RELIEF_STATES)
    assert trns[0] == 0, "the first slot paints nothing"
    assert all(alpha > 0 for alpha in trns[1:])


def test_an_empty_tile_is_judged_by_its_own_colours() -> None:
    """Not by the two states that happen to be transparent in the shade sets.

    In the canopy palette, building shade is transparent too -- so a tile full
    of it paints nothing and used to be written out in full anyway.
    """
    invisible = transparent_states(CANOPY_COLORS)

    assert invisible[STATE_SHADE_BUILDING]
    assert invisible[STATE_SUN]
    assert not invisible[STATE_SHADE_VEGETATION]


def test_pmtiles_roundtrip(built_city: Path, tmp_path: Path) -> None:
    """Written archive reads back: PNG type, no tile compression, right pixels."""
    metadata = artifacts.load_metadata(built_city)
    sun = sun_position(CORDOBA_LAT, CORDOBA_LON, WINTER_NOON)
    state = compute_state_raster(built_city, sun)
    bounds = bounds_wgs84(metadata.crs, metadata.bbox)
    path = tmp_path / "winter.pmtiles"
    written, _skipped = write_instant_pmtiles(
        path,
        state,
        transform_from_bbox(metadata.bbox, metadata.resolution_m),
        metadata.crs,
        bounds,
        min_zoom=12,
        max_zoom=17,
    )
    assert written > 0

    with open(path, "rb") as handle:
        reader = Reader(MmapSource(handle))
        header = reader.header()
        assert header["tile_type"] == TileType.PNG
        assert header["tile_compression"] == Compression.NONE

        # NEAR sits deep in the cube's winter shadow: building color.
        assert _rgba_at(reader, metadata.crs, *NEAR, 17) == SHADE_COLORS[STATE_SHADE_BUILDING]
        # A corner far from the cube is sunlit: fully transparent.
        sunny = (synthetic.UTM_ORIGIN[0] + 25.0, synthetic.UTM_ORIGIN[1] + 95.0)
        assert _rgba_at(reader, metadata.crs, *sunny, 17)[3] == 0


def test_transparent_tiles_skipped(built_city: Path, tmp_path: Path) -> None:
    """Blank tiles are absent above min_zoom; min_zoom is always written."""
    metadata = artifacts.load_metadata(built_city)
    sun = sun_position(CORDOBA_LAT, CORDOBA_LON, SUMMER_NOON)  # high sun, small shadow
    state = compute_state_raster(built_city, sun)
    bounds = bounds_wgs84(metadata.crs, metadata.bbox)
    path = tmp_path / "summer.pmtiles"
    # Overzoom to 20 (~29 m tiles) so the 80 m scene spans several tiles,
    # some fully sunlit.
    _written, skipped = write_instant_pmtiles(
        path,
        state,
        transform_from_bbox(metadata.bbox, metadata.resolution_m),
        metadata.crs,
        bounds,
        min_zoom=12,
        max_zoom=20,
    )
    assert skipped > 0

    to_wgs84 = Transformer.from_crs(metadata.crs, "EPSG:4326", always_xy=True)
    # NEAR is sunlit in summer; the cube's own footprint (horizon seen from
    # inside the building) is always building-shade, so its tile must exist.
    cube_center = (
        synthetic.UTM_ORIGIN[0] + synthetic.CUBE_CENTER_X,
        synthetic.UTM_ORIGIN[1] + (synthetic.CUBE_Y[0] + synthetic.CUBE_Y[1]) / 2.0,
    )
    cube_lon, cube_lat = to_wgs84.transform(*cube_center)
    with open(path, "rb") as handle:
        reader = Reader(MmapSource(handle))
        cube_tile = mercantile.tile(cube_lon, cube_lat, 20)
        assert reader.get(cube_tile.z, cube_tile.x, cube_tile.y) is not None
        # The scene's NW corner is sunlit in summer; its z20 tile was skipped.
        west, _, _, north = bounds
        corner_tile = mercantile.tile(west + 1e-5, north - 1e-5, 20)
        assert corner_tile != cube_tile
        assert reader.get(corner_tile.z, corner_tile.x, corner_tile.y) is None
        # min_zoom always written, even where a blank tile would be skipped.
        base_tile = mercantile.tile(cube_lon, cube_lat, 12)
        assert reader.get(base_tile.z, base_tile.x, base_tile.y) is not None


def test_the_manifest_promises_a_basemap_only_when_there_is_one(
    built_city: Path, tmp_path: Path
) -> None:
    """`basemap_url` is a promise, and the client believes it.

    Given the key it declares a PMTiles source; given a source that 404s it
    draws BLACK rather than falling back to OSM. Written unconditionally, a
    missing extract turned into an unreadable map instead of a plainer one --
    which is how Montalban reached production.
    """
    without = tmp_path / "without"
    shutil.copytree(built_city, without)
    tiles_dir = build_tiles(CUBE_CITY, without, [WINTER_NOON], min_zoom=14, max_zoom=14)
    manifest = json.loads((tiles_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert "basemap_url" not in manifest

    with_it = tmp_path / "with"
    shutil.copytree(built_city, with_it)
    (with_it / "tiles").mkdir(parents=True)
    (with_it / "tiles" / BASEMAP_FILENAME).write_bytes(b"PMTiles")
    tiles_dir = build_tiles(CUBE_CITY, with_it, [WINTER_NOON], min_zoom=14, max_zoom=14)
    manifest = json.loads((tiles_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["basemap_url"] == BASEMAP_FILENAME


def test_build_tiles_manifest(legacy_city: Path, tmp_path: Path) -> None:
    """The schema-2 manifest, as an artifact from before fase 14 still gets it."""
    target = tmp_path / "city"
    shutil.copytree(legacy_city, target)
    tiles_dir = build_tiles(CUBE_CITY, target, [SUMMER_NOON, WINTER_NOON], min_zoom=14, max_zoom=16)
    manifest = json.loads((tiles_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))

    assert manifest["city"] == "cube"
    assert manifest["timezone"] == "Europe/Madrid"
    assert manifest["attribution"] == ["Synthetic LiDAR (test fixture)"]
    # A tile client has no other channel: the colours alone cannot say what
    # they assume, and it never calls the API.
    assert manifest["model_caveats"] == [OPAQUE_CANOPY_CAVEAT]
    west, south, east, north = manifest["bounds_wgs84"]
    assert -4.9 < west < east < -4.7
    assert 37.8 < south < north < 38.0

    instants = manifest["instants"]
    assert manifest["schema_version"] == 2
    assert [entry["id"] for entry in instants] == ["20260621T1420", "20261221T1320"]
    summer, winter = instants
    assert summer["at"] == "2026-06-21T14:20"
    assert summer["utc_offset"] == "+02:00"  # CEST
    assert winter["utc_offset"] == "+01:00"  # CET: the preset spans DST changes

    canopy_url = manifest["canopy_url"]
    assert str(canopy_url).split("?")[0] == CANOPY_TILES_FILENAME
    assert (tiles_dir / CANOPY_TILES_FILENAME).exists()
    assert str(manifest["buildings_url"]).split("?")[0] == BUILDINGS_TILES_FILENAME
    assert (tiles_dir / BUILDINGS_TILES_FILENAME).exists()
    assert manifest["colors"]["buildings"] == "#3d4350"
    assert manifest["colors"]["shade"] == manifest["colors"]["shade_building"]
    # Legacy vegetation color = the static canopy's color (see build_tiles).
    assert manifest["colors"]["shade_vegetation"] == manifest["colors"]["canopy"]
    # Declination ladder: 7 rungs whose covers partition the whole year.
    ladder = manifest["ladder"]
    assert [rung["date"] for rung in ladder] == [
        "2026-02-07",
        "2026-03-01",
        "2026-03-21",
        "2026-04-10",
        "2026-05-04",
        "2026-06-21",
        "2026-12-21",
    ]
    covered = sum(
        (date.fromisoformat(b) - date.fromisoformat(a)).days + 1
        for rung in ladder
        for a, b in rung["covers"]
    )
    assert covered == 365
    for entry in instants:
        urls = entry["urls"]
        assert set(urls) == {"building", "trees", "vegetation"}
        # Legacy aliases: url = the building cast set; vegetation = canopy.
        assert entry["url"] == urls["building"]
        assert urls["vegetation"] == canopy_url
        for kind in ("building", "trees"):
            assert (tiles_dir / str(urls[kind]).split("?")[0]).exists()
        assert entry["sun"]["elevation_deg"] > 0


def test_tiles_paint_nothing_outside_the_computation_area(
    masked_city: Path, tmp_path: Path
) -> None:
    """Outside the area a tile is OUTSIDE, not SUN, and the manifest says where.

    Both states are transparent, so the map looks the same either way; what
    differs is the claim. compute_state_raster reads the uncovered zeros as an
    open sky and would hand back a confident STATE_SUN, which is the one answer
    the data does not support.
    """
    target = tmp_path / "city"
    shutil.copytree(masked_city, target)
    metadata = artifacts.load_metadata(target)
    # Either side of the area's edge, close enough to share a zoom-18 tile: a
    # tile with nothing but uncovered pixels is dropped as blank (that is the
    # saving), so the comparison has to happen inside a tile that survives.
    min_x, min_y, _, max_y = metadata.bbox
    middle_y = (min_y + max_y) / 2.0
    inside = (min_x + 36.0, middle_y)
    outside = (min_x + 44.0, middle_y)

    assert metadata.coverage is not None
    config = CUBE_CITY.model_copy(update={"area": metadata.coverage.source})
    tiles_dir = build_tiles(config, target, [WINTER_NOON], min_zoom=14, max_zoom=18)
    manifest = json.loads((tiles_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["coverage"]["type"] in {"Polygon", "MultiPolygon"}

    with open(tiles_dir / str(manifest["instants"][0]["urls"]["cast"]).split("?")[0], "rb") as (
        handle
    ):
        reader = Reader(MmapSource(handle))
        assert _index_at(reader, metadata.crs, *outside, 18) == CAST_OUTSIDE
        assert _index_at(reader, metadata.crs, *inside, 18) != CAST_OUTSIDE
    # The static sets carry the same hole: they are drawn from rasters that
    # cover the whole bbox and know nothing about the area on their own.
    with open(tiles_dir / str(manifest["buildings_url"]).split("?")[0], "rb") as handle:
        reader = Reader(MmapSource(handle))
        assert _state_at(reader, metadata.crs, *outside, 18) == STATE_OUTSIDE


def test_roof_mask_and_canopy_split(legacy_city: Path, tmp_path: Path) -> None:
    """Roofs are OUTSIDE in the shade set; canopy pixels live in the static set only."""
    target = tmp_path / "city"
    shutil.copytree(legacy_city, target)
    # Plant a 3x3 canopy patch far from the cube (sunlit at the golden
    # instants), directly in canopy.tif: the split must follow the file.
    with rasterio.open(target / artifacts.CANOPY_FILENAME) as src:
        canopy = src.read()[0]
        canopy_transform = src.transform
        canopy_crs = str(src.crs)
    canopy[5:8, 5:8] = 1
    write_cog(target / artifacts.CANOPY_FILENAME, canopy, canopy_transform, canopy_crs)

    tiles_dir = build_tiles(CUBE_CITY, target, [WINTER_NOON], min_zoom=14, max_zoom=18)
    manifest = json.loads((tiles_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    urls = manifest["instants"][0]["urls"]
    metadata = artifacts.load_metadata(target)
    min_x, _, _, max_y = metadata.bbox
    cube_center = (
        synthetic.UTM_ORIGIN[0] + synthetic.CUBE_CENTER_X,
        synthetic.UTM_ORIGIN[1] + (synthetic.CUBE_Y[0] + synthetic.CUBE_Y[1]) / 2.0,
    )
    crown_center = (min_x + 6.5, max_y - 6.5)  # center of the planted patch

    with open(tiles_dir / str(urls["building"]).split("?")[0], "rb") as handle:
        reader = Reader(MmapSource(handle))
        # NEAR is street in the cube's winter shadow: shade color survives.
        assert _rgba_at(reader, metadata.crs, *NEAR, 16) == SHADE_COLORS[STATE_SHADE_BUILDING]
        # The cube interior (landcover BUILDING) is masked to OUTSIDE, not
        # SUN: both are transparent, but the palette index proves the roof
        # mask ran (unmasked it would be building shade, seen from inside).
        assert _state_at(reader, metadata.crs, *cube_center, 16) == STATE_OUTSIDE
        # Under-canopy pixels are excluded from the per-instant sets: SUN
        # (transparent), not vegetation shade.
        assert _state_at(reader, metadata.crs, *crown_center, 18) == STATE_SUN

    with open(tiles_dir / str(urls["trees"]).split("?")[0], "rb") as handle:
        reader = Reader(MmapSource(handle))
        # The planted crown sits on flat ground (no DSM bump), so it casts
        # nothing: the trees set holds only blank min_zoom tiles. Building
        # shade never leaks in, and the under-canopy crown stays out too.
        assert _rgba_at(reader, metadata.crs, *NEAR, 14)[3] == 0
        assert _state_at(reader, metadata.crs, *crown_center, 14) == STATE_SUN

    with open(tiles_dir / CANOPY_TILES_FILENAME, "rb") as handle:
        reader = Reader(MmapSource(handle))
        # The static set paints exactly the crowns, in the canopy green.
        expected = CANOPY_COLORS[STATE_SHADE_VEGETATION]
        assert _rgba_at(reader, metadata.crs, *crown_center, 18) == expected
        # Cast building shade never leaks into the canopy set.
        assert _rgba_at(reader, metadata.crs, *NEAR, 16)[3] == 0

    with open(tiles_dir / BUILDINGS_TILES_FILENAME, "rb") as handle:
        reader = Reader(MmapSource(handle))
        # The LiDAR footprint paints the cube itself and nothing else.
        expected = BUILDINGS_COLORS[STATE_SHADE_BUILDING]
        assert _rgba_at(reader, metadata.crs, *cube_center, 16) == expected
        assert _rgba_at(reader, metadata.crs, *NEAR, 16)[3] == 0


def test_declination_ladder_preset() -> None:
    """83 hourly instants over 7 canonical declination dates."""
    instants = season_preset_instants(ZoneInfo("Europe/Madrid"))
    assert len(instants) == 83
    assert len({when.date() for when in instants}) == 7
    june = [when for when in instants if when.month == 6]
    assert [when.hour for when in june] == list(range(8, 22))
    december = [when for when in instants if when.month == 12]
    assert [when.hour for when in december] == list(range(9, 18))


def test_each_city_gets_the_daylight_hours_of_its_own_sun() -> None:
    """Same seven dates for every city; the hours of each rung follow its sun.

    Barcelona, 7 degrees east of Cordoba on the same clock, lost 4 May at
    21:00 (the sun 2.2 degrees under the horizon) and gains the morning hours
    the fixed preset never had; the Andalusian cities keep every preset hour
    and gain the three with sun it left out.
    """
    cities = Path(__file__).resolve().parents[1] / "cities"
    barcelona = load_city(cities / "barcelona.yaml")
    montilla = load_city(cities / "montilla.yaml")
    preset_dates = [day for day, _first, _last in LADDER_PRESET_2026]
    for config in (barcelona, montilla):
        rungs = city_ladder(config)
        assert [day for day, _first, _last in rungs] == preset_dates
        instants = city_ladder_instants(config)
        assert len(instants) == sum(last - first + 1 for _day, first, last in rungs)
        west, south, east, north = bounds_wgs84(config.crs, config.bbox)
        for when in instants:
            assert sun_position((south + north) / 2, (west + east) / 2, when).is_up
    assert dict((day, (first, last)) for day, first, last in city_ladder(barcelona))[
        "2026-05-04"
    ] == (7, 20)
    assert len(city_ladder_instants(barcelona)) == 86
    montilla_hours = {day: (first, last) for day, first, last in city_ladder(montilla)}
    assert montilla_hours["2026-06-21"] == (7, 21)
    assert montilla_hours["2026-12-21"] == (9, 18)
    preset = {when for when in season_preset_instants(ZoneInfo(montilla.timezone))}
    assert preset <= set(city_ladder_instants(montilla))  # nothing Montilla had is lost


def _pyramids(tiles_dir: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(tiles_dir.glob("*.pmtiles"))}


def _stable_manifest(tiles_dir: Path) -> dict[str, object]:
    """The manifest minus what carries the clock on purpose.

    ``generated_at`` and the ``?v=`` cache-buster differ between any two runs
    by design; everything else has to match.
    """
    manifest = json.loads((tiles_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    del manifest["generated_at"]
    stable: dict[str, object] = json.loads(re.sub(r"\?v=\d+", "?v=X", json.dumps(manifest)))
    return stable


@pytest.mark.parametrize("workers", [2, 5])
def test_parallel_render_matches_serial(built_city: Path, tmp_path: Path, workers: int) -> None:
    """The exit criterion: workers change the schedule, never a byte of output.

    Five workers against three units also puts more processes than work in the
    pool, which is where an out-of-order manifest would show up.
    """
    instants = [WINTER_NOON, WINTER_NOON.replace(hour=12), SUMMER_NOON]
    serial, parallel = (tmp_path / name for name in ("serial", "parallel"))
    for target in (serial, parallel):
        shutil.copytree(built_city, target)
    serial_dir = build_tiles(CUBE_CITY, serial, instants, min_zoom=14, max_zoom=16)
    parallel_dir = build_tiles(
        CUBE_CITY, parallel, instants, min_zoom=14, max_zoom=16, workers=workers
    )

    assert _pyramids(parallel_dir) == _pyramids(serial_dir)
    assert _stable_manifest(parallel_dir) == _stable_manifest(serial_dir)


def _plant_canopy(target: Path) -> None:
    """A 3x3 crown in canopy.tif, so the crown distance is not a constant."""
    with rasterio.open(target / artifacts.CANOPY_FILENAME) as src:
        canopy = src.read()[0]
        canopy_transform = src.transform
        canopy_crs = str(src.crs)
    canopy[5:8, 5:8] = 1
    write_cog(target / artifacts.CANOPY_FILENAME, canopy, canopy_transform, canopy_crs)


def _job(
    target: Path,
    tiles_dir: Path,
    *,
    work_dir: Path | None = None,
    strip_rows: int | None = None,
    when: datetime | None = None,
    static: str | None = None,
    by_cause: bool | None = None,
) -> RenderJob:
    """A render job over ``target``, built as ``build_tiles`` builds them.

    ``by_cause`` defaults to the layout of the directory, as ``build_tiles``
    decides it.
    """
    if by_cause is None:
        by_cause = (target / artifacts.HORIZON_EVERGREEN_FILENAME).exists()
    metadata = artifacts.load_metadata(target)
    west, south, east, north = bounds_wgs84(metadata.crs, metadata.bbox)
    sun = None
    if when is not None:
        sun = sun_position((south + north) / 2.0, (west + east) / 2.0, when)
    return RenderJob(
        artifact_dir=target,
        tiles_dir=tiles_dir,
        transform=transform_from_bbox(metadata.bbox, metadata.resolution_m),
        crs=metadata.crs,
        bounds=(west, south, east, north),
        min_zoom=14,
        max_zoom=18,
        city_name=CUBE_CITY.name,
        attribution=tuple(metadata.attribution),
        when=when,
        sun=sun,
        static=static,
        work_dir=work_dir,
        strip_rows=strip_rows,
        by_cause=by_cause,
    )


def _render_whole(job: RenderJob) -> None:
    """The pre-S8.3 render of one unit: whole arrays, an in-memory stack.

    Built here from the public pieces -- the whole-raster fields, the signed
    distances, the hillshade, the coverage mask -- and the same outputs the
    unit writes, so the strips are held against what the render used to be.
    """
    target = Path(job.artifact_dir)
    covered = artifacts.load_coverage(target)
    with rasterio.open(target / artifacts.LANDCOVER_FILENAME) as src:
        roof = signed_distance(src.read()[0] == Landcover.BUILDING)
    shape = roof.shape
    uncovered = np.zeros(shape, np.uint8) if covered is None else (~covered).astype(np.uint8)
    states: tuple[int, ...]
    crown_habit = None
    if job.by_cause:
        with rasterio.open(target / artifacts.CANOPY_FILENAME) as src:
            canopy_mask = src.read()[0] != 0
        with rasterio.open(target / artifacts.LEAF_HABIT_FILENAME) as src:
            canopy_distance, crown_habit = signed_distance_and_nearest(canopy_mask, src.read()[0])
    if job.static is None and job.by_cause:
        assert job.sun is not None and crown_habit is not None
        with InstantSources(target, job.sun) as sources:
            margins = sources.cause_fields(0, sources.rows)
        continuous = np.stack([*margins, roof, canopy_distance])
        categorical = np.stack([uncovered, crown_habit])
        plans, states = _instant_plans(job), CAST_CLASSES
    elif job.static is None:
        assert job.sun is not None
        fields = read_shade_fields(target, job.sun)
        continuous = np.stack(
            [fields.margin, fields.margin_noveg, fields.roof_distance, fields.canopy_distance]
        )
        categorical = np.stack([fields.blocker, uncovered])
        plans, states = _instant_plans(job), PALETTE_STATES
    else:
        plans, states = _static_plan(job)
        categorical = uncovered[np.newaxis]
        if job.static == "relief":
            with rasterio.open(target / artifacts.DSM_FILENAME) as src:
                surface = src.read()[0]
                resolution_m = abs(src.transform.a)
            lit = hillshade(surface, resolution_m, smooth_sigma_px=RELIEF_SMOOTH_SIGMA_PX)
            continuous = np.stack([lit, roof]).astype(np.float32)
        elif job.static == "canopy" and crown_habit is not None:
            continuous = canopy_distance[np.newaxis]
            categorical = np.stack([uncovered, crown_habit])
        elif job.static == "canopy":
            with rasterio.open(target / artifacts.CANOPY_FILENAME) as src:
                continuous = signed_distance(src.read()[0] != 0)[np.newaxis]
        else:
            continuous = roof[np.newaxis]
    write_pyramids(
        _outputs(job, plans, states),
        continuous=continuous,
        categorical=categorical,
        transform=job.transform,
        crs=job.crs,
        bounds=job.bounds,
        min_zoom=job.min_zoom,
        max_zoom=job.max_zoom,
    )


def _units(
    target: Path,
    tiles_dir: Path,
    work_dir: Path | None = None,
    strip_rows: int | None = None,
    by_cause: bool | None = None,
) -> list[RenderJob]:
    """The instant and the three static sets of one render."""
    common = {"work_dir": work_dir, "strip_rows": strip_rows, "by_cause": by_cause}
    jobs = [_job(target, tiles_dir, when=WINTER_NOON, **common)]  # type: ignore[arg-type]
    jobs += [
        _job(target, tiles_dir, static=name, **common)  # type: ignore[arg-type]
        for name in STATIC_FILENAMES
    ]
    return jobs


@pytest.mark.parametrize("strip_rows", [1, 7, 64, None])
@pytest.mark.parametrize(
    ("city", "by_cause"),
    [("legacy_city", False), ("masked_city", True), ("built_city", True), ("grove_city", True)],
)
def test_strips_render_the_same_bytes(
    city: str,
    by_cause: bool,
    strip_rows: int | None,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    """S8.3's contract: by strips of any height, the same archives as whole.

    Every unit -- the instant and the three static sets -- produced a strip at
    a time into a stack on disk, against the render as it was: whole arrays
    in a ``MemoryFile``. One-row strips, strips that do not divide the raster
    (7), several blocks' worth (64) and the default; the city with no area and
    the one with half of it uncovered, which is what reads ``coverage.tif`` by
    windows. Not one byte may move.
    """
    target = tmp_path / "city"
    shutil.copytree(request.getfixturevalue(city), target)
    _plant_canopy(target)
    work = tmp_path / "work"
    work.mkdir()
    write_mask_distances(target, work)
    strips_dir, whole_dir = tmp_path / "strips", tmp_path / "whole"
    strips_dir.mkdir()
    whole_dir.mkdir()
    for job in _units(target, strips_dir, work_dir=work, strip_rows=strip_rows, by_cause=by_cause):
        render_unit(job)
    for job in _units(target, whole_dir, by_cause=by_cause):
        _render_whole(job)

    rendered = _pyramids(strips_dir)
    assert len(rendered) == (1 if by_cause else 2) + len(STATIC_FILENAMES)
    assert rendered == _pyramids(whole_dir)


def test_strips_without_the_noveg_cube_render_the_same_bytes(
    legacy_city: Path, tmp_path: Path
) -> None:
    """Artifacts from before ADR-017 take the fallback, by strips as well."""
    target = tmp_path / "city"
    shutil.copytree(legacy_city, target)
    (target / artifacts.HORIZON_NOVEG_FILENAME).unlink()
    strips_dir, whole_dir = tmp_path / "strips", tmp_path / "whole"
    strips_dir.mkdir()
    whole_dir.mkdir()
    render_unit(_job(target, strips_dir, when=WINTER_NOON, strip_rows=7))
    _render_whole(_job(target, whole_dir, when=WINTER_NOON))
    assert _pyramids(strips_dir) == _pyramids(whole_dir)


def test_a_unit_leaves_only_the_distances_in_the_work_dir(built_city: Path, tmp_path: Path) -> None:
    """Each unit's stack lives in its own subdirectory and leaves with it."""
    work = tmp_path / "work"
    work.mkdir()
    write_mask_distances(built_city, work)
    tiles_dir = tmp_path / "tiles"
    tiles_dir.mkdir()
    for job in _units(built_city, tiles_dir, work_dir=work, strip_rows=7):
        render_unit(job)
    assert sorted(path.name for path in work.iterdir()) == [
        CANOPY_DISTANCE_FILENAME,
        CROWN_HABIT_FILENAME,
        ROOF_DISTANCE_FILENAME,
    ]


def test_a_failed_warp_takes_its_stack_with_it(
    built_city: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A unit that dies after writing its stack leaves no scratch behind."""
    work = tmp_path / "work"
    work.mkdir()
    write_mask_distances(built_city, work)
    tiles_dir = tmp_path / "tiles"
    tiles_dir.mkdir()

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("warp failed")

    monkeypatch.setattr(tiles_module, "_warp_pyramids", broken)
    with pytest.raises(RuntimeError, match="warp failed"):
        render_unit(_job(built_city, tiles_dir, when=WINTER_NOON, work_dir=work))
    assert {path.suffix for path in work.iterdir()} == {".npy"}


def test_parallel_strips_match_the_serial_render(built_city: Path, tmp_path: Path) -> None:
    """Two pool workers on 7-row strips write what one process writes by default."""
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    for target in (serial, parallel):
        shutil.copytree(built_city, target)
    serial_dir = build_tiles(CUBE_CITY, serial, [WINTER_NOON], min_zoom=14, max_zoom=16)
    parallel_dir = build_tiles(
        CUBE_CITY, parallel, [WINTER_NOON], min_zoom=14, max_zoom=16, workers=2, strip_rows=7
    )
    assert _pyramids(parallel_dir) == _pyramids(serial_dir)


def test_the_distances_work_dir_never_lands_in_the_artifacts(
    built_city: Path, tmp_path: Path
) -> None:
    """The work files live beside v1/, not in it, and are gone when the render ends.

    Publish sends the artifact directory and its tiles/ whole; a work file or
    a stack left anywhere inside either would ship to the server with the city.
    """
    target = tmp_path / "city"
    shutil.copytree(built_city, target)
    before = {path.name for path in target.iterdir()}
    build_tiles(CUBE_CITY, target, [WINTER_NOON], min_zoom=14, max_zoom=15, strip_rows=7)
    assert {path.name for path in target.iterdir()} - before == {TILES_DIRNAME}
    assert not list(tmp_path.glob(".tiles-work-*"))
    assert not list((target / TILES_DIRNAME).glob("*.npy"))
    assert not list((target / TILES_DIRNAME).glob("*.tif"))


def test_manifest_stays_chronological(built_city: Path, tmp_path: Path) -> None:
    """Units land out of order; the client reads this list as a timeline."""
    target = tmp_path / "city"
    shutil.copytree(built_city, target)
    instants = [SUMMER_NOON, WINTER_NOON, WINTER_NOON.replace(hour=12)]
    tiles_dir = build_tiles(CUBE_CITY, target, instants, min_zoom=14, max_zoom=15, workers=3)

    manifest = json.loads((tiles_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    ids = [entry["id"] for entry in manifest["instants"]]
    assert ids == sorted(ids)
    assert ids == [f"{when:%Y%m%dT%H%M}" for when in sorted(instants)]


def test_a_render_removes_the_shade_archives_its_manifest_does_not_name(
    built_city: Path, tmp_path: Path
) -> None:
    """The schema-2 pair of an instant, left over from the last render, goes.

    ``publish`` uploads the tiles directory whole; without this, a city
    re-rendered by causes would carry its old render along with the new one.
    """
    target = tmp_path / "city"
    shutil.copytree(built_city, target)
    tiles = target / TILES_DIRNAME
    tiles.mkdir()
    leftovers = [tiles / f"shade-20260101T1200-{kind}.pmtiles" for kind in ("building", "trees")]
    for path in leftovers:
        path.write_bytes(b"old render")
    (tiles / "relief.pmtiles").write_bytes(b"not a shade archive")

    tiles_dir = build_tiles(CUBE_CITY, target, [WINTER_NOON], min_zoom=14, max_zoom=14)

    assert not any(path.exists() for path in leftovers)
    assert (tiles_dir / f"shade-{WINTER_NOON:%Y%m%dT%H%M}.pmtiles").exists()
    assert (tiles_dir / "relief.pmtiles").exists()


def test_failed_unit_leaves_no_manifest(built_city: Path, tmp_path: Path) -> None:
    """A unit that blows up ends the render before anything is announced.

    A manifest promising instants whose .pmtiles nobody wrote is worse than no
    manifest: the client would 404 on every one of them. Here the canopy
    artifact goes missing after the parent has read the metadata; since S8.1
    the parent itself trips on it, computing the crown distance once before
    the pool exists, and the manifest must still not appear. (A worker killed
    outright arrives as ``BrokenProcessPool`` and is translated the same three
    lines as in the sweep, where ``fork`` makes it testable.)
    """
    target = tmp_path / "city"
    shutil.copytree(built_city, target)
    (target / artifacts.CANOPY_FILENAME).unlink()
    # OSError, not a narrower class: whichever unit touches the missing file
    # first decides whether it arrives from rasterio or from the loader, and
    # the contract under test is the manifest, not the spelling of the error.
    with pytest.raises(OSError):
        build_tiles(CUBE_CITY, target, [WINTER_NOON], min_zoom=14, max_zoom=15, workers=2)
    assert not (target / "tiles" / MANIFEST_FILENAME).exists()


def test_render_refuses_workers_that_do_not_fit(
    built_city: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guardrail fires before the pool exists, naming what would fit."""
    monkeypatch.setattr(budget, "available_bytes", lambda: 2 * budget.TILES_BASE_BYTES)
    target = tmp_path / "city"
    shutil.copytree(built_city, target)
    with pytest.raises(MemoryBudgetError, match="--workers 1 or fewer"):
        build_tiles(CUBE_CITY, target, [WINTER_NOON], min_zoom=14, max_zoom=15, workers=8)


def test_build_tiles_rejects_night_instant(built_city: Path, tmp_path: Path) -> None:
    target = tmp_path / "city"
    shutil.copytree(built_city, target)
    with pytest.raises(ValueError, match="night"):
        build_tiles(CUBE_CITY, target, [WINTER_NOON.replace(hour=23)])


def test_cli_tiles_smoke(built_city: Path, tmp_path: Path) -> None:
    cities_dir = tmp_path / "cities"
    cities_dir.mkdir()
    (cities_dir / "cube.yaml").write_text(yaml.safe_dump(CUBE_CITY.model_dump(mode="json")))
    output_root = tmp_path / "data"
    shutil.copytree(built_city, output_root / "cube" / "v1")

    result = CliRunner().invoke(
        app,
        [
            "tiles",
            "cube",
            "--at",
            "2026-12-21T13:20",
            "--min-zoom",
            "14",
            "--max-zoom",
            "17",
            "--cities-dir",
            str(cities_dir),
            "--output-root",
            str(output_root),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "shade-20261221T1320.pmtiles" in result.output
    assert CANOPY_TILES_FILENAME in result.output
    assert "state raster in" in result.output
    assert "tiles done in" in result.output
    assert "tiles written to" in result.output
    tiles_dir = output_root / "cube" / "v1" / "tiles"
    assert (tiles_dir / "shade-20261221T1320.pmtiles").exists()
    assert (tiles_dir / CANOPY_TILES_FILENAME).exists()
    assert (tiles_dir / MANIFEST_FILENAME).exists()

    night = CliRunner().invoke(
        app,
        [
            "tiles",
            "cube",
            "--at",
            "2026-12-21T23:00",
            "--cities-dir",
            str(cities_dir),
            "--output-root",
            str(output_root),
        ],
    )
    assert night.exit_code == 1


def test_the_render_block_cache_reaches_gdal_in_bytes() -> None:
    """``Env(GDAL_CACHEMAX=512)`` was a 512-byte cache, and every render ran without one.

    rasterio hands the value straight to ``GDALSetCacheMax64``, which counts
    bytes. Read back from GDAL, not from our own constant.
    """
    from rasterio._env import get_gdal_config

    from shade_pipeline.shade_raster import GDAL_CACHE_MB, block_cache_env

    with block_cache_env():
        assert get_gdal_config("GDAL_CACHEMAX") == GDAL_CACHE_MB * 1024 * 1024
