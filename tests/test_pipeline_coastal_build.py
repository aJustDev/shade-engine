"""A coastal city: an area on land whose margin runs into sea with no LiDAR sheet.

Barcelona was the first: 32 of the 288 sheets around its bbox do not exist in
either provider, all of them open sea, and the margin of its area reaches
0.24 km2 into them. Before the change both guards failed it -- the coverage
check wanted the whole padded bbox, and the DTM fill refused holes wider than
200 m wherever they were.
"""

from pathlib import Path

import numpy as np
import pytest
import rasterio
import shapely
import shapely.ops
from pyproj import Transformer

import laz_fixture
import synthetic
from conftest import CUBE_CITY
from shade_core.artifacts import DTM_FILENAME
from shade_core.config import CityConfig
from shade_pipeline.area import DrawnArea, area_geojson
from shade_pipeline.build import build_city
from shade_pipeline.sources import CoverageError, LocalDirectory

X0, Y0 = synthetic.UTM_ORIGIN
LAND_M = 60.0
LAND_Z = 3.0


def _coast(tmp_path: Path, with_area: bool) -> tuple[CityConfig, LocalDirectory]:
    """60 m of flat land at 3 m, then 380 m of nothing: wider than the 200 m fill."""
    lidar = tmp_path / "lidar"
    lidar.mkdir()
    xs, ys = np.meshgrid(np.arange(X0 + 0.5, X0 + LAND_M, 1.0), np.arange(Y0 + 0.5, Y0 + 80.0, 1.0))
    laz_fixture.write_laz(
        lidar / "land.laz",
        xs.ravel(),
        ys.ravel(),
        np.full(xs.size, LAND_Z),
        np.full(xs.size, 2, dtype=np.uint8),
    )
    update: dict[str, object] = {"id": "coast", "bbox": (X0 + 20, Y0 + 20, X0 + 420, Y0 + 60)}
    if with_area:
        land = shapely.box(X0 + 20, Y0 + 20, X0 + 50, Y0 + 60)
        to_wgs84 = Transformer.from_crs(CUBE_CITY.crs, "EPSG:4326", always_xy=True)
        drawn = DrawnArea(
            projected=land,
            wgs84=shapely.ops.transform(to_wgs84.transform, land),
            features=1,
            repaired=False,
        )
        area_path = tmp_path / "area.geojson"
        area_path.write_text(area_geojson(drawn, "coast"), encoding="utf-8")
        update["area"] = str(area_path)
    return CUBE_CITY.model_copy(update=update), LocalDirectory(lidar)


def test_a_coastal_city_builds_and_says_how_much_margin_is_sea(tmp_path: Path) -> None:
    config, source = _coast(tmp_path, with_area=True)
    said: list[str] = []

    out = build_city(config, source, tmp_path / "data", progress=said.append)

    with rasterio.open(out / DTM_FILENAME) as dtm_file:
        dtm = dtm_file.read(1)
    assert not np.isnan(dtm).any()
    # The far east of the bbox is 360 m past the last point: the nearest level.
    assert dtm[:, -1] == pytest.approx(LAND_Z)
    assert any("read as open ground" in line for line in said)


def test_without_an_area_the_whole_padded_bbox_still_has_to_be_covered(tmp_path: Path) -> None:
    config, source = _coast(tmp_path, with_area=False)
    with pytest.raises(CoverageError, match=r"plus a 20\.0 m buffer"):
        build_city(config, source, tmp_path / "data")


def test_an_icgc_city_reads_its_cache_without_trying_the_cnig(tmp_path: Path) -> None:
    """``lidar: icgc`` has no downloader: its sheets are fetched by hand from
    the ICGC's open directory (shade-docs: learning/icgc-lidar.md)."""
    from shade_pipeline.cli import _make_source

    config = CUBE_CITY.model_copy(update={"sources": {"lidar": "icgc"}})
    source = _make_source(config, None, tmp_path)
    assert source == LocalDirectory(tmp_path)
