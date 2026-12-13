"""Cadastral footprints over WFS: the parse, the window grid and the joins.

The service is the part of this that cannot be tested by reasoning about it, so
the document below is a real answer from ``wfsBU.aspx`` with the boilerplate
trimmed and nothing else touched -- namespaces, nesting and axis order included.
"""

from pathlib import Path

import httpx
import pytest
from shapely.geometry import Polygon

from shade_pipeline.cadastre import (
    CadastreError,
    CadastreSource,
    _buildings,
    _windows,
)
from shade_pipeline.events import Event

# Verbatim from the service, over Montalban de Cordoba: two nested namespaces,
# the geometry three levels down, and coordinates as easting/northing because
# the request named EPSG:25830.
REAL_ANSWER = b"""<?xml version="1.0" encoding="ISO-8859-1"?>
<FeatureCollection xmlns="http://www.opengis.net/wfs/2.0"
  xmlns:gml="http://www.opengis.net/gml/3.2"
  xmlns:bu-ext2d="http://inspire.jrc.ec.europa.eu/schemas/bu-ext2d/2.0"
  xmlns:bu-core2d="http://inspire.jrc.ec.europa.eu/schemas/bu-core2d/2.0">
 <member>
  <bu-ext2d:Building gml:id="ES.SDGC.BU.14040A01400111">
    <bu-core2d:conditionOfConstruction>functional</bu-core2d:conditionOfConstruction>
    <bu-ext2d:geometry>
     <bu-core2d:BuildingGeometry>
      <bu-core2d:geometry>
       <gml:Surface gml:id="Surface_1" srsName="urn:ogc:def:crs:EPSG::25830">
         <gml:patches>
          <gml:PolygonPatch>
           <gml:exterior>
            <gml:LinearRing>
             <gml:posList srsDimension="2" count="5">345138.36 4160819.06 345137.4 \
4160817.02 345131.8 4160819.64 345132.76 4160821.69 345138.36 4160819.06</gml:posList>
            </gml:LinearRing>
           </gml:exterior>
          </gml:PolygonPatch>
         </gml:patches>
       </gml:Surface>
      </bu-core2d:geometry>
     </bu-core2d:BuildingGeometry>
    </bu-ext2d:geometry>
  </bu-ext2d:Building>
 </member>
</FeatureCollection>
"""

BBOX_EXCEEDED = b"""<?xml version='1.0' encoding="ISO-8859-1" standalone="no"?>
<ExceptionReport xmlns="http://www.opengis.net/ows/1.1" version="2.0.0">
<Exception exceptionCode="OperationProcessingFailed">
<ExceptionText><![CDATA[Area of extension out of limits]]></ExceptionText>
</Exception>
</ExceptionReport>
"""


def _square(identifier: str, x: float, y: float, side: float = 10.0) -> str:
    ring = " ".join(
        f"{px} {py}"
        for px, py in [
            (x, y),
            (x + side, y),
            (x + side, y + side),
            (x, y + side),
            (x, y),
        ]
    )
    return f"""<member><bu-ext2d:Building gml:id="{identifier}"><bu-ext2d:geometry>
      <bu-core2d:BuildingGeometry><bu-core2d:geometry><gml:Surface><gml:patches>
      <gml:PolygonPatch><gml:exterior><gml:LinearRing>
      <gml:posList srsDimension="2">{ring}</gml:posList>
      </gml:LinearRing></gml:exterior></gml:PolygonPatch>
      </gml:patches></gml:Surface></bu-core2d:geometry></bu-core2d:BuildingGeometry>
      </bu-ext2d:geometry></bu-ext2d:Building></member>"""


def _collection(*members: str) -> bytes:
    return (
        '<?xml version="1.0"?><FeatureCollection xmlns="http://www.opengis.net/wfs/2.0" '
        'xmlns:gml="http://www.opengis.net/gml/3.2" '
        'xmlns:bu-ext2d="http://inspire.jrc.ec.europa.eu/schemas/bu-ext2d/2.0" '
        'xmlns:bu-core2d="http://inspire.jrc.ec.europa.eu/schemas/bu-core2d/2.0">'
        + "".join(members)
        + "</FeatureCollection>"
    ).encode()


def test_a_real_answer_parses_into_a_footprint_in_easting_northing() -> None:
    """The axis-order trap, fixed as a value rather than as a comment.

    Read the other way round this ring would land off the coast of Somalia, and
    nothing downstream would complain: it is a valid polygon either way.
    """
    found = _buildings(REAL_ANSWER)

    (identifier,) = found
    assert identifier == "ES.SDGC.BU.14040A01400111"
    x, y = found[identifier].exterior.coords[0]
    assert 345000 < x < 346500, "easting first"
    assert 4159000 < y < 4162000, "northing second"
    assert found[identifier].area == pytest.approx(13.97, abs=0.01)


def test_a_patio_arrives_as_a_hole() -> None:
    """An interior ring is a courtyard, and a courtyard filled in is a lie."""
    with_patio = _collection(
        """<member><bu-ext2d:Building gml:id="X"><bu-ext2d:geometry>
        <bu-core2d:BuildingGeometry><bu-core2d:geometry><gml:Surface><gml:patches>
        <gml:PolygonPatch>
        <gml:exterior><gml:LinearRing><gml:posList srsDimension="2">
        0 0 30 0 30 30 0 30 0 0</gml:posList></gml:LinearRing></gml:exterior>
        <gml:interior><gml:LinearRing><gml:posList srsDimension="2">
        10 10 20 10 20 20 10 20 10 10</gml:posList></gml:LinearRing></gml:interior>
        </gml:PolygonPatch></gml:patches></gml:Surface></bu-core2d:geometry>
        </bu-core2d:BuildingGeometry></bu-ext2d:geometry></bu-ext2d:Building></member>"""
    )

    (footprint,) = _buildings(with_patio).values()

    assert len(footprint.interiors) == 1
    assert footprint.area == pytest.approx(30 * 30 - 10 * 10)


def test_the_window_grid_leaves_no_gap() -> None:
    """A hole in the grid is a street of missing buildings nobody would notice."""
    bbox = (0.0, 0.0, 1048.0, 1954.0)

    windows = list(_windows(bbox, 500.0))

    assert len(windows) == 3 * 4
    covered = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in windows)
    assert covered == pytest.approx(1048.0 * 1954.0)
    assert max(x1 for _x0, _y0, x1, _y1 in windows) == 1048.0
    assert max(y1 for _x0, _y0, _x1, y1 in windows) == 1954.0


def test_a_building_on_the_seam_is_fetched_twice_and_drawn_once(tmp_path: Path) -> None:
    """Which is the whole reason the join is by ``gml:id`` and not by count.

    A WFS bbox filter returns what *intersects*, so the two windows either side
    of a wall both answer with it. Counting features would double it; the id
    makes the copy free.
    """
    seam = _collection(_square("ES.SDGC.BU.SEAM", 495.0, 10.0))
    transport = httpx.MockTransport(lambda _request: httpx.Response(200, content=seam))
    source = CadastreSource(cache_dir=tmp_path, client=httpx.Client(transport=transport))

    footprints = source.fetch((0.0, 0.0, 1000.0, 500.0), "EPSG:25830")

    assert len(footprints) == 1


def test_a_window_the_service_refuses_costs_only_that_window(tmp_path: Path) -> None:
    """Half a city drawn beats none: this layer is an aid, not an ingredient."""
    good = _collection(_square("ES.SDGC.BU.A", 10.0, 10.0))

    def answer(request: httpx.Request) -> httpx.Response:
        if "0.0,0.0" in str(request.url) or "0,0" in str(request.url):
            return httpx.Response(200, content=BBOX_EXCEEDED)
        return httpx.Response(200, content=good)

    source = CadastreSource(
        cache_dir=tmp_path, client=httpx.Client(transport=httpx.MockTransport(answer))
    )

    assert source.fetch((0.0, 0.0, 1000.0, 500.0), "EPSG:25830") != []


def test_an_exception_answer_is_never_written_to_the_cache(tmp_path: Path) -> None:
    """Or the block it covers goes missing for ever, and nothing ever fails.

    The service answers its bbox refusal with **HTTP 200** and an XML body, so a
    cache that writes first and parses after would keep replaying it as this
    window's answer on every later build.
    """
    calls = {"n": 0}

    def answer(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, content=BBOX_EXCEEDED)

    source = CadastreSource(
        cache_dir=tmp_path, client=httpx.Client(transport=httpx.MockTransport(answer))
    )

    assert source.fetch((0.0, 0.0, 400.0, 400.0), "EPSG:25830") == []
    assert list(tmp_path.glob("*.gml")) == []
    # A refused window is asked for in quarters down to the floor (400 -> 200
    # -> 100 m: 1 + 4 + 16). What the cache keeps is that the 400 and 200 m
    # windows were too big (a ``.split`` marker, not an answer), so the next
    # run goes straight to the 100 m ones -- and asks them again instead of
    # believing a file.
    first = calls["n"]
    source.fetch((0.0, 0.0, 400.0, 400.0), "EPSG:25830")
    assert first == 21
    assert calls["n"] == first + 16
    assert list(tmp_path.glob("*.gml")) == []


def test_the_service_being_down_is_an_empty_layer_and_not_a_failed_build(
    tmp_path: Path,
) -> None:
    """A cadastre outage must never stop a city from being rendered."""

    def refuse(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    source = CadastreSource(
        cache_dir=tmp_path, client=httpx.Client(transport=httpx.MockTransport(refuse))
    )

    assert source.fetch((0.0, 0.0, 400.0, 400.0), "EPSG:25830") == []


def test_the_bbox_cap_is_reported_in_the_services_own_words() -> None:
    """``Area of extension out of limits`` is the message that explains the grid."""
    with pytest.raises(CadastreError, match="Area of extension out of limits"):
        _buildings(BBOX_EXCEEDED)


def test_a_body_that_is_not_xml_is_not_silently_no_buildings() -> None:
    """An empty layer and a broken answer must not look the same from outside."""
    with pytest.raises(CadastreError, match="did not answer with XML"):
        _buildings(b"<html>proxy error</html")


def test_a_warm_cache_needs_no_network(tmp_path: Path) -> None:
    """What makes a rebuild repeatable, and a demo possible on a train."""
    source = CadastreSource(url="http://unreachable.invalid/wfs", cache_dir=tmp_path)
    (tmp_path / "bu-building-EPSG-25830-0-0-400-400.gml").write_bytes(
        _collection(_square("ES.SDGC.BU.CACHED", 10.0, 10.0))
    )

    footprints = source.fetch((0.0, 0.0, 400.0, 400.0), "EPSG:25830")

    assert len(footprints) == 1
    assert isinstance(footprints[0], Polygon)


def test_a_crs_the_service_cannot_be_asked_for_says_so(tmp_path: Path) -> None:
    source = CadastreSource(cache_dir=tmp_path)

    with pytest.raises(CadastreError, match="not an EPSG code"):
        source._download((0.0, 0.0, 10.0, 10.0), "ETRS89 / UTM 30N")


def test_the_report_counts_what_each_window_did(tmp_path: Path) -> None:
    """A layer with holes has to say so: from the outside it looks complete.

    Four windows of 400 m: one answered from disk, two fetched, and one the
    service refuses -- which is asked for in quarters (200 m, refused again)
    and then in sixteenths (100 m, below the floor: lost). The polygons are
    the same as before; what is new is that the numbers travel with them.
    """
    good = _collection(_square("ES.SDGC.BU.A", 10.0, 10.0))
    (tmp_path / "bu-building-EPSG-25830-0-0-400-400.gml").write_bytes(
        _collection(_square("ES.SDGC.BU.CACHED", 10.0, 10.0))
    )

    def answer(request: httpx.Request) -> httpx.Response:
        x0, y0 = request.url.params.get("bbox", "0,0").split(",")[:2]
        if float(x0) < 400.0 and float(y0) >= 400.0:
            return httpx.Response(200, content=BBOX_EXCEEDED)
        return httpx.Response(200, content=good)

    source = CadastreSource(
        cache_dir=tmp_path,
        window_m=400.0,
        client=httpx.Client(transport=httpx.MockTransport(answer)),
    )
    lines: list[str] = []

    report = source.fetch_report((0.0, 0.0, 800.0, 800.0), "EPSG:25830", progress=lines.append)

    # 3 leaves that answered + 16 sixteenths lost; the 1 + 4 split parents are
    # neither, and `windows` counts what was actually answered or lost.
    assert (report.windows, report.fetched, report.cached, report.failed) == (19, 2, 1, 16)
    assert report.split == 5
    assert report.answered == 3
    assert all("Area of extension out of limits" in line for line in report.failures)
    assert len(report.polygons) == 2
    assert sum("failed:" in line for line in lines) == 16
    assert sum("asking in quarters" in line for line in lines) == 5
    assert sum("(cached)" in line for line in lines) == 1
    assert lines[0].startswith("cadastre [1/4]")


def test_a_dropped_connection_is_retried_once_and_a_refusal_is_not(tmp_path: Path) -> None:
    """The network gets a second chance; the service's own answer does not.

    A dropped connection on a bad afternoon is worth one more try. ``Area of
    extension out of limits`` is the same answer every time, so asking again
    only doubles the wait -- and doubles the calls the cache test above pins.
    """
    good = _collection(_square("ES.SDGC.BU.A", 10.0, 10.0))
    calls = {"n": 0}

    def flaky(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("reset")
        return httpx.Response(200, content=good)

    source = CadastreSource(
        cache_dir=tmp_path, client=httpx.Client(transport=httpx.MockTransport(flaky))
    )
    report = source.fetch_report((0.0, 0.0, 400.0, 400.0), "EPSG:25830")
    assert (report.fetched, report.failed, calls["n"]) == (1, 0, 2)

    calls["n"] = 0

    def always_down(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ConnectError("reset")

    source = CadastreSource(
        cache_dir=tmp_path / "again",
        client=httpx.Client(transport=httpx.MockTransport(always_down)),
    )
    report = source.fetch_report((0.0, 0.0, 400.0, 400.0), "EPSG:25830")
    assert (report.fetched, report.failed, calls["n"]) == (0, 1, 2)
    assert "ConnectError" in report.failures[0]


def test_a_window_the_service_cannot_answer_in_time_is_asked_in_quarters(
    tmp_path: Path,
) -> None:
    """Montilla's centre: 66 s to the first byte for 500 m and 669 buildings.

    A flat timeout either drops the dense blocks or waits minutes on every
    stalled one. Splitting scales the wait with the density: the 400 m window
    times out, its four 200 m quarters answer, and the layer is whole.
    """
    good = _collection(_square("ES.SDGC.BU.A", 10.0, 10.0))
    asked: list[str] = []

    def dense(request: httpx.Request) -> httpx.Response:
        bbox = request.url.params["bbox"]
        asked.append(bbox)
        if bbox.startswith("0.0,0.0,400.0,400.0"):
            raise httpx.ReadTimeout("66 s to the first byte")
        return httpx.Response(200, content=good)

    source = CadastreSource(
        cache_dir=tmp_path, client=httpx.Client(transport=httpx.MockTransport(dense))
    )
    lines: list[str] = []

    report = source.fetch_report((0.0, 0.0, 400.0, 400.0), "EPSG:25830", progress=lines.append)

    assert (report.windows, report.fetched, report.failed, report.split) == (4, 4, 0, 1)
    assert len(asked) == 5
    assert asked[1].startswith("0.0,0.0,200.0,200.0")
    assert any("asking in quarters" in line for line in lines)
    # A quarter below the floor that still times out is lost, not split again.
    asked.clear()

    def always_slow(_request: httpx.Request) -> httpx.Response:
        asked.append("x")
        raise httpx.ReadTimeout("stalled")

    source = CadastreSource(
        cache_dir=tmp_path / "slow",
        client=httpx.Client(transport=httpx.MockTransport(always_slow)),
    )
    report = source.fetch_report((0.0, 0.0, 200.0, 200.0), "EPSG:25830")
    assert (report.windows, report.failed, report.split, len(asked)) == (4, 4, 1, 5)


def test_every_window_emits_a_progress_event(tmp_path: Path) -> None:
    """What the console draws its bar from: ``done`` and ``total`` per window."""
    good = _collection(_square("ES.SDGC.BU.A", 10.0, 10.0))
    source = CadastreSource(
        cache_dir=tmp_path,
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=good))
        ),
    )
    events: list[Event] = []

    source.fetch_report((0.0, 0.0, 1000.0, 500.0), "EPSG:25830", events=events.append)

    assert [(event.kind, event.payload["done"], event.payload["total"]) for event in events] == [
        ("window", 1, 2),
        ("window", 2, 2),
    ]
    assert all(event.step == "cadastre" for event in events)


NO_RECORDS_ANSWER = b"""<?xml version='1.0' encoding="ISO-8859-1" standalone="no"?>
<ExceptionReport xmlns="http://www.opengis.net/ows/1.1" version="2.0.0">
<Exception exceptionCode="OperationProcessingFailed">
<ExceptionText><![CDATA[No records founded for BBOX and SRS provided]]></ExceptionText>
</Exception>
</ExceptionReport>
"""


def test_a_window_split_once_is_not_asked_whole_again(tmp_path: Path) -> None:
    """Barcelona's rerun from a warm cache spent 41 minutes on timeouts it had seen.

    Each window split the first time was asked whole again on the next run,
    and only after its minute of timeout went to the quarters it already had.
    """
    good = _collection(_square("ES.SDGC.BU.A", 10.0, 10.0))
    asked: list[str] = []

    def dense(request: httpx.Request) -> httpx.Response:
        bbox = request.url.params["bbox"]
        asked.append(bbox)
        if bbox.startswith("0.0,0.0,400.0,400.0"):
            raise httpx.ReadTimeout("66 s to the first byte")
        return httpx.Response(200, content=good)

    source = CadastreSource(
        cache_dir=tmp_path, client=httpx.Client(transport=httpx.MockTransport(dense))
    )
    source.fetch_report((0.0, 0.0, 400.0, 400.0), "EPSG:25830")
    assert len(asked) == 5
    asked.clear()
    lines: list[str] = []

    report = source.fetch_report((0.0, 0.0, 400.0, 400.0), "EPSG:25830", progress=lines.append)

    assert asked == []
    assert (report.windows, report.cached, report.failed, report.split) == (4, 4, 0, 1)
    assert any("too big last time" in line for line in lines)


def test_no_records_is_an_empty_window_and_not_a_lost_one(tmp_path: Path) -> None:
    """The sea answers "no records": nothing to draw, nothing to ask again."""
    calls = {"n": 0}

    def sea(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, content=NO_RECORDS_ANSWER)

    source = CadastreSource(
        cache_dir=tmp_path, client=httpx.Client(transport=httpx.MockTransport(sea))
    )

    report = source.fetch_report((0.0, 0.0, 400.0, 400.0), "EPSG:25830")
    again = source.fetch_report((0.0, 0.0, 400.0, 400.0), "EPSG:25830")

    assert (report.windows, report.fetched, report.failed, report.polygons) == (1, 1, 0, ())
    assert (again.cached, again.failed, calls["n"]) == (1, 0, 1)
