"""The town from official cartography: the cadastre's urban blocks and the IGN term."""

import json

import pytest
from shapely.geometry import Polygon, box

from shade_pipeline.urban import (
    UrbanAreaError,
    UrbanBlocks,
    municipality_zip_url,
    parse_urban_blocks,
    term_from_features,
    to_wgs84_geojson,
    town_area,
)

ZONING_GML = b"""<?xml version="1.0" encoding="utf-8"?>
<FeatureCollection xmlns="http://www.opengis.net/wfs/2.0"
    xmlns:gml="http://www.opengis.net/gml/3.2"
    xmlns:cp="http://inspire.ec.europa.eu/schemas/cp/4.0"
    xmlns:gmd="http://www.isotc211.org/2005/gmd">
  <member><cp:CadastralZoning gml:id="ES.SDGC.CP.Z.1">
    <cp:geometry><gml:MultiSurface srsName="http://www.opengis.net/def/crs/EPSG/0/25830">
      <gml:surfaceMember><gml:Surface><gml:patches><gml:PolygonPatch>
        <gml:exterior><gml:LinearRing><gml:posList srsDimension="2" count="5">
          0 0 100 0 100 100 0 100 0 0</gml:posList></gml:LinearRing></gml:exterior>
        <gml:interior><gml:LinearRing><gml:posList srsDimension="2" count="5">
          40 40 60 40 60 60 40 60 40 40</gml:posList></gml:LinearRing></gml:interior>
      </gml:PolygonPatch></gml:patches></gml:Surface></gml:surfaceMember>
    </gml:MultiSurface></cp:geometry>
    <cp:levelName><gmd:LocalisedCharacterString locale="esp">MANZANA
      </gmd:LocalisedCharacterString></cp:levelName>
  </cp:CadastralZoning></member>
  <member><cp:CadastralZoning gml:id="ES.SDGC.CP.Z.2">
    <cp:geometry><gml:MultiSurface srsName="http://www.opengis.net/def/crs/EPSG/0/25830">
      <gml:surfaceMember><gml:Surface><gml:patches><gml:PolygonPatch>
        <gml:exterior><gml:LinearRing><gml:posList srsDimension="2" count="5">
          0 0 5000 0 5000 5000 0 5000 0 0</gml:posList></gml:LinearRing></gml:exterior>
      </gml:PolygonPatch></gml:patches></gml:Surface></gml:surfaceMember>
    </gml:MultiSurface></cp:geometry>
    <cp:levelName><gmd:LocalisedCharacterString locale="esp">POLIGONO
      </gmd:LocalisedCharacterString></cp:levelName>
  </cp:CadastralZoning></member>
</FeatureCollection>
"""


def test_only_the_urban_blocks_are_read_with_their_holes_and_crs() -> None:
    blocks = parse_urban_blocks(ZONING_GML, "14042")
    assert blocks.crs == "EPSG:25830"
    assert len(blocks.blocks) == 1, "the rural polygon is not town"
    assert blocks.blocks[0].area == pytest.approx(100 * 100 - 20 * 20)


def test_a_zoning_without_urban_blocks_is_an_error() -> None:
    rural_only = ZONING_GML.replace(b"MANZANA", b"POLIGONO")
    with pytest.raises(UrbanAreaError, match="no urban block"):
        parse_urban_blocks(rural_only, "14042")


def test_the_download_link_is_looked_up_by_code_not_built() -> None:
    feed = (
        b'<link href="https://x/14/14041-MONTEMAYOR/A.ES.SDGC.CP.14041.zip"/>'
        b'<link href="https://x/14/14042-MONTILLA/A.ES.SDGC.CP.14042.zip"/>'
    )
    assert municipality_zip_url(feed, "14042").endswith("14042-MONTILLA/A.ES.SDGC.CP.14042.zip")
    with pytest.raises(UrbanAreaError, match="14021"):
        municipality_zip_url(feed, "14021")


def _grid(origin: tuple[float, float], blocks: int, side: float, street: float) -> list[Polygon]:
    """``blocks`` x ``blocks`` square blocks of ``side`` m with streets of ``street`` m."""
    x0, y0 = origin
    step = side + street
    return [
        box(x0 + i * step, y0 + j * step, x0 + i * step + side, y0 + j * step + side)
        for i in range(blocks)
        for j in range(blocks)
    ]


def _town(near_gap: float) -> UrbanBlocks:
    """A 3x3 town of 80 m blocks, a neighbourhood ``near_gap`` m east, a hamlet 3 km away."""
    town = _grid((0.0, 0.0), 3, 80.0, 10.0)  # 260 x 260 m
    near = _grid((260.0 + near_gap, 0.0), 2, 80.0, 10.0)  # 170 x 170 m
    hamlet = _grid((3500.0, 0.0), 2, 80.0, 10.0)
    return UrbanBlocks(ine="99999", crs="EPSG:25830", blocks=[*town, *near, *hamlet])


def test_the_streets_close_and_the_hamlet_stays_out() -> None:
    area = town_area(_town(near_gap=300.0), None, margin_m=0.0, join_m=500.0)
    # The streets between blocks are closed: the town and the neighbourhood
    # are two solid squares, nothing of the hamlet.
    assert area.town_km2 * 1e6 == pytest.approx(260.0**2 + 170.0**2, rel=1e-6)
    assert area.pieces_dropped == 1
    assert area.geometry.bounds[2] < 3000.0


def test_the_join_radius_decides_what_is_the_town() -> None:
    joined = town_area(_town(near_gap=300.0), None, margin_m=0.0, join_m=500.0)
    apart = town_area(_town(near_gap=300.0), None, margin_m=0.0, join_m=200.0)
    assert joined.pieces_dropped == 1 and apart.pieces_dropped == 2
    assert apart.town_km2 * 1e6 == pytest.approx(260.0**2, rel=1e-6)


def test_the_margin_grows_the_town_and_the_term_clips_it() -> None:
    blocks = UrbanBlocks(ine="99999", crs="EPSG:25830", blocks=_grid((0.0, 0.0), 3, 80.0, 10.0))
    grown = town_area(blocks, None, margin_m=100.0)
    # A 260 m square grown by 100 m: the square, four strips and four quarter
    # circles (the buffer rounds the outer corners).
    expected = 260.0**2 + 4 * 260.0 * 100.0 + 3.14159 * 100.0**2
    assert grown.geometry.area == pytest.approx(expected, rel=0.01)
    clipped = town_area(blocks, box(-1000.0, -1000.0, 130.0, 1000.0), margin_m=100.0)
    assert clipped.geometry.bounds[2] == pytest.approx(130.0)


def test_a_hole_inside_the_town_is_town() -> None:
    blocks = [b for b in _grid((0.0, 0.0), 5, 80.0, 10.0) if b.centroid.coords[0] != (220.0, 220.0)]
    area = town_area(UrbanBlocks(ine="9", crs="EPSG:25830", blocks=blocks), None, margin_m=0.0)
    assert area.town_km2 * 1e6 == pytest.approx(440.0**2, rel=1e-6)


def test_the_term_is_the_feature_with_the_municipal_code() -> None:
    square = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}
    collection = {
        "features": [
            {"properties": {"nationalCode": "3401141404299"}, "geometry": square},
            {"properties": {"nationalCode": "34011414042"}, "geometry": square},
        ]
    }
    assert term_from_features(collection, "14042").area == 1.0
    with pytest.raises(UrbanAreaError):
        term_from_features({"features": collection["features"][:1]}, "14042")


def test_the_output_is_lon_lat_geojson_with_its_provenance() -> None:
    blocks = UrbanBlocks(
        ine="14042",
        crs="EPSG:25830",
        blocks=_grid((354000.0, 4160000.0), 3, 80.0, 10.0),
    )
    area = town_area(blocks, None, margin_m=50.0)
    document = json.loads(to_wgs84_geojson(area, "montilla", "Catastro + IGN"))
    feature = document["features"][0]
    assert feature["properties"] == {
        "city": "montilla",
        "source": "Catastro + IGN",
        "margin_m": 50.0,
        "blocks": 9,
    }
    lon, lat = feature["geometry"]["coordinates"][0][0]
    assert -4.7 < lon < -4.6 and 37.5 < lat < 37.7
