"""A town's computation area from official cartography, not from a drawing.

The ``area`` of a city used to be drawn by hand in geojson.io, and a hand-drawn
hull of a town is mostly fields: Montilla's covered 17.7 km2 where the town is
4.4. The municipal term is the opposite mistake in Andalusia -- 169 km2 for
Montilla and 1,254 for Cordoba, nearly all of it olive groves and sierra.

What this module builds instead is the **town as the cadastre sees it**:

1. The **urban blocks** (``CadastralZoning`` of level ``MANZANA``) of the
   municipality, from the INSPIRE download the Direccion General del Catastro
   publishes per municipality (one zip, no bbox cap, no captcha). A block is
   the land between streets, so their union is the town minus its streets.
2. **Closing** the streets: a positive buffer of ``close_m`` and the same
   negative one (a morphological closing) joins blocks across a street
   without growing the outline. Holes are filled -- a park in the middle of
   town is town -- and specks below ``min_piece_m2`` dropped.
3. **The main town only**: the pieces within ``join_m`` of the largest one,
   transitively, are the town; each gets the margin. In Montilla two
   neighbourhoods sit 223 and 359 m from the centre and a hamlet 7.8 km away;
   in Lucena the near pieces are ~345 m out and the next ones from 1.3 km.
4. **Clipped to the municipal term** of the IGN (INSPIRE administrative
   units), so the margin never claims a neighbour's land.

The result goes out as GeoJSON in EPSG:4326 for ``shade-engine area --write``,
which prices it and edits the city YAML like any drawn area: this module
replaces the drawing, not the tool that judges it.

See shade-docs: learning/casco-urbano-del-catastro.md.
"""

import io
import json
import re
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final
from xml.etree import ElementTree

import httpx
import shapely
import shapely.ops
from pyproj import Transformer
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.geometry.base import BaseGeometry

CADASTRE_ATOM_URL: Final = (
    "https://www.catastro.hacienda.gob.es/INSPIRE/CadastralParcels/{province}/"
    "ES.SDGC.CP.atom_{province}.xml"
)
"""The cadastre's INSPIRE download feed of a province: one zip per municipality."""
IGN_AU_WFS_URL: Final = "https://www.ign.es/wfs-inspire/unidades-administrativas"
"""INSPIRE administrative units of the IGN: municipal terms among them."""
DEFAULT_URBAN_CACHE: Final = Path("data/cache/urban")
HTTP_TIMEOUT: Final = httpx.Timeout(120.0, connect=15.0)

CLOSE_M: Final = 30.0
"""Half the widest street the closing bridges. Montilla's avenues are under 60 m."""
JOIN_M: Final = 500.0
"""Pieces closer than this to the town are the town (see the module docstring)."""
MIN_PIECE_M2: Final = 20_000.0
"""Pieces below 2 ha after closing are specks: a lone block in the fields."""
SIMPLIFY_M: Final = 2.0
"""Douglas-Peucker tolerance, well under a pixel of margin; keeps the file small."""

_NS: Final = {
    "gml": "http://www.opengis.net/gml/3.2",
    "cp": "http://inspire.ec.europa.eu/schemas/cp/4.0",
    "gmd": "http://www.isotc211.org/2005/gmd",
}
_URBAN_LEVEL: Final = "MANZANA"


class UrbanAreaError(RuntimeError):
    """The official sources did not give a usable town; the message says why."""


@dataclass(frozen=True)
class UrbanBlocks:
    """The urban blocks of one municipality, in the CRS the cadastre gave them."""

    ine: str
    crs: str
    blocks: list[Polygon]


@dataclass(frozen=True)
class TownArea:
    """The computed area, in the blocks' CRS, plus what it was made from."""

    geometry: BaseGeometry
    crs: str
    blocks: int
    town_km2: float
    margin_m: float
    pieces_dropped: int


def municipality_zip_url(feed: bytes, ine: str) -> str:
    """The download link of municipality ``ine`` in its province's ATOM feed.

    The link carries the municipality's name (``14/14042-MONTILLA/...``), which
    is why it is looked up and not built.
    """
    text = feed.decode("iso-8859-1")
    for href in re.findall(r'href="([^"]+\.zip)"', text):
        if f"/{ine}-" in href and href.endswith(f".{ine}.zip"):
            return str(href)
    raise UrbanAreaError(f"municipality {ine} is not in the cadastre's feed of province {ine[:2]}")


def parse_urban_blocks(gml: bytes, ine: str) -> UrbanBlocks:
    """The ``MANZANA`` polygons of a ``cadastralzoning.gml``, holes included.

    The rural zoning (``POLIGONO``) is skipped: those are the cadastre's rural
    polygons, kilometres of fields each.
    """
    root = ElementTree.fromstring(gml)
    crs: str | None = None
    blocks: list[Polygon] = []
    for zone in root.iter(f"{{{_NS['cp']}}}CadastralZoning"):
        name = zone.find(".//cp:levelName//gmd:LocalisedCharacterString", _NS)
        if name is None or (name.text or "").strip() != _URBAN_LEVEL:
            continue
        for surface in zone.iter(f"{{{_NS['gml']}}}MultiSurface"):
            match = re.search(r"EPSG/0/(\d+)", surface.get("srsName", ""))
            if match is not None:
                crs = f"EPSG:{match.group(1)}"
        for patch in zone.iter(f"{{{_NS['gml']}}}PolygonPatch"):
            exterior = patch.find("gml:exterior//gml:posList", _NS)
            if exterior is None or not exterior.text:
                continue
            holes = [
                _ring(ring.text)
                for ring in patch.findall("gml:interior//gml:posList", _NS)
                if ring.text
            ]
            polygon = shapely.make_valid(Polygon(_ring(exterior.text), holes))
            blocks.extend(p for p in _polygons(polygon) if not p.is_empty)
    if not blocks:
        raise UrbanAreaError(f"no urban block (MANZANA) in the cadastral zoning of {ine}")
    if crs is None:
        raise UrbanAreaError(f"the cadastral zoning of {ine} declares no EPSG code")
    return UrbanBlocks(ine=ine, crs=crs, blocks=blocks)


def _ring(pos_list: str) -> list[tuple[float, float]]:
    values = [float(value) for value in pos_list.split()]
    return list(zip(values[0::2], values[1::2], strict=True))


def _polygons(geometry: BaseGeometry) -> list[Polygon]:
    """Every polygon inside a geometry, whatever ``make_valid`` or a union returned."""
    if isinstance(geometry, Polygon):
        return [geometry]
    return [part for g in getattr(geometry, "geoms", []) for part in _polygons(g)]


def town_area(
    blocks: UrbanBlocks,
    term: BaseGeometry | None,
    *,
    margin_m: float,
    join_m: float = JOIN_M,
    close_m: float = CLOSE_M,
    min_piece_m2: float = MIN_PIECE_M2,
) -> TownArea:
    """The main town plus ``margin_m``, clipped to ``term`` (same CRS as the blocks).

    Mitre joins on the closing, so a square block stays square instead of
    being rounded by ``close_m`` at every corner. Two pieces are joined when
    their buffers of ``join_m / 2`` touch, which is a distance under
    ``join_m``, and joining is transitive through the pieces in between.
    """
    union = shapely.ops.unary_union(blocks.blocks)
    closed = union.buffer(close_m, join_style="mitre").buffer(-close_m, join_style="mitre")
    pieces = [Polygon(p.exterior) for p in _polygons(closed)]
    kept = [p for p in pieces if p.area >= min_piece_m2]
    if not kept:
        raise UrbanAreaError(f"no piece of {blocks.ine}'s town reaches {min_piece_m2:.0f} m2")
    largest = max(kept, key=lambda p: p.area)
    reach = shapely.ops.unary_union([p.buffer(join_m / 2.0) for p in kept])
    cluster = next(p for p in _polygons(reach) if p.intersects(largest))
    members = [p for p in kept if p.intersects(cluster)]
    town = shapely.ops.unary_union(members)
    main: BaseGeometry = town.buffer(margin_m)
    if term is not None:
        main = main.intersection(term)
    main = main.simplify(SIMPLIFY_M, preserve_topology=True)
    dropped = len(kept) - len(members)
    return TownArea(
        geometry=main,
        crs=blocks.crs,
        blocks=len(blocks.blocks),
        town_km2=float(town.intersection(main).area) / 1e6,
        margin_m=margin_m,
        pieces_dropped=dropped,
    )


def term_from_features(collection: dict[str, Any], ine: str) -> BaseGeometry:
    """The municipal term among the IGN units a filter returned, in EPSG:4326.

    The national code of a municipality ends with its INE code (``34 01 14
    14042``: Spain, Andalusia, Cordoba, Montilla), and a filter on that suffix
    can also match a longer code of another level; the municipality is the one
    whose code is exactly eleven digits.
    """
    for feature in collection.get("features", []):
        code = str(feature.get("properties", {}).get("nationalCode", ""))
        if len(code) == 11 and code.endswith(ine):
            return shape(feature["geometry"])
    raise UrbanAreaError(f"the IGN returned no municipal term for {ine}")


def project(geometry: BaseGeometry, source: str, target: str) -> BaseGeometry:
    """``geometry`` from CRS ``source`` to ``target``, lon/lat order for EPSG:4326."""
    return shapely.ops.transform(
        Transformer.from_crs(source, target, always_xy=True).transform, geometry
    )


def to_wgs84_geojson(area: TownArea, city_id: str, source: str) -> str:
    """The area as a one-feature FeatureCollection in EPSG:4326, for ``area --write``."""
    geometry = project(area.geometry, area.crs, "EPSG:4326")
    if isinstance(geometry, Polygon | MultiPolygon):
        geometry = shapely.set_precision(geometry, 1e-7)
    feature = {
        "type": "Feature",
        "properties": {
            "city": city_id,
            "source": source,
            "margin_m": area.margin_m,
            "blocks": area.blocks,
        },
        "geometry": mapping(geometry),
    }
    return json.dumps({"type": "FeatureCollection", "features": [feature]}, indent=2) + "\n"


@dataclass
class OfficialSources:
    """Downloads with a cache: one zip and one term per municipality, kept on disk.

    The cache is the provenance as much as a speed-up: the area of a city can be
    rebuilt from the same bytes until somebody deletes them on purpose.
    """

    cache_dir: Path = DEFAULT_URBAN_CACHE
    get: Callable[..., httpx.Response] = httpx.get

    def _cached(self, path: Path, fetch: Callable[[], bytes]) -> bytes:
        if path.exists():
            return path.read_bytes()
        data = fetch()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return data

    def _download(self, url: str, **params: str) -> bytes:
        response = self.get(url, params=params or None, timeout=HTTP_TIMEOUT, follow_redirects=True)
        response.raise_for_status()
        return response.content

    def blocks(self, code: str) -> UrbanBlocks:
        """The urban blocks of the municipality the cadastre calls ``code``.

        The cadastre's code is the INE one for most municipalities but not for
        all: Cordoba capital is 14900 there and 14021 for the INE.
        """
        directory = self.cache_dir / code
        feed = self._cached(
            directory / f"atom_{code[:2]}.xml",
            lambda: self._download(CADASTRE_ATOM_URL.format(province=code[:2])),
        )
        url = municipality_zip_url(feed, code)
        package = self._cached(directory / url.rsplit("/", 1)[-1], lambda: self._download(url))
        # Read in memory, never extracted: a downloaded archive does not get to
        # choose where its members land.
        with zipfile.ZipFile(io.BytesIO(package)) as archive:
            names = [n for n in archive.namelist() if n.endswith(".cadastralzoning.gml")]
            if not names:
                raise UrbanAreaError(f"{url} has no cadastralzoning.gml")
            gml = archive.read(names[0])
        return parse_urban_blocks(gml, code)

    def term(self, ine: str) -> BaseGeometry:
        flt = (
            '<fes:Filter xmlns:fes="http://www.opengis.net/fes/2.0">'
            '<fes:PropertyIsLike wildCard="*" singleChar="." escapeChar="!">'
            "<fes:ValueReference>au:nationalCode</fes:ValueReference>"
            f"<fes:Literal>*{ine}</fes:Literal></fes:PropertyIsLike></fes:Filter>"
        )
        payload = self._cached(
            self.cache_dir / ine / "term-ign.json",
            lambda: self._download(
                IGN_AU_WFS_URL,
                service="WFS",
                version="2.0.0",
                request="GetFeature",
                typenames="au:AdministrativeUnit",
                outputFormat="application/geo+json",
                filter=flt,
            ),
        )
        return term_from_features(json.loads(payload), ine)
