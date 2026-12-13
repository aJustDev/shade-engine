"""Building footprints from the Spanish cadastre, as a second opinion.

This engine draws buildings from its own LiDAR (:mod:`shade_pipeline.outlines`),
and that drawing carries the LiDAR's own reading of the town: what the aircraft
saw in 2024, eaves included, sheds and all. The cadastre carries a different
one -- what is registered, wall by wall, kept up to date by an administration
whose job it is. Neither is the other's correction, and the viewer offers both
because they disagree in ways that are worth seeing.

**It is a drawing and only a drawing.** The shade keeps coming from the 1 m
LiDAR raster and nothing here ever touches it. In particular this is *not* the
footprint source of :mod:`shade_pipeline.footprints`, which uses OSM to fix
misclassified roofs before the sweep; swapping that would change every shadow
in the city and belongs to its own decision. See
``shade-docs: decisions/ADR-030-dos-fuentes-de-edificio.md``.

**The service.** ``BU.Building`` over the INSPIRE WFS 2.0 the Direccion General
del Catastro runs. Two things about it decide the shape of this module:

- **There is a cap on the bbox.** Asking for Montalban whole (1048 x 1954 m)
  comes back as ``Area of extension out of limits``; a 500 x 500 m window
  answers with 263 buildings and 1.2 MB. So a city is fetched as a grid of
  windows and the pieces are joined by ``gml:id``, which is what makes a
  building straddling two windows arrive once.
- **Axis order.** A WFS 2.0 honours the *authority* order of the CRS it is
  given, which for EPSG:4326 is (lat, lon) and not the (lon, lat) GeoJSON
  promises. Asking in the city's projected CRS sidesteps the whole argument:
  EPSG:25830 is (easting, northing) either way. Same rule and same reason as
  :class:`shade_pipeline.trees.WfsTreeSource`.

Attribution is not optional: the layer is published under the cadastre's terms
and the string travels in the manifest so the viewer shows it.

See ``shade-docs: learning/catastro-inspire.md``.
"""

import json
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final
from xml.etree import ElementTree

import httpx
from shapely.geometry import Polygon

from shade_core.config import Bbox
from shade_pipeline.events import EventSink, emit

CATASTRO_WFS_URL: Final = "http://ovc.catastro.meh.es/INSPIRE/wfsBU.aspx"

CATASTRO_ATTRIBUTION: Final = "Direccion General del Catastro"
"""What the viewer has to say when it draws this layer."""

DEFAULT_CADASTRE_CACHE: Final = Path("data/cache/cadastre")

WINDOW_M: Final = 500.0
"""Side of the request window, in metres.

The server refuses a bbox above some undocumented area with
``Area of extension out of limits``. 500 m is comfortably under it -- measured:
a 500 m window over Montalban's centre answers with 263 buildings and 1.2 MB --
and large enough that a city is tens of requests, not thousands.
"""

HTTP_TIMEOUT: Final = httpx.Timeout(60.0, connect=10.0)
"""Per request: ten seconds to connect, sixty to read.

It was 180 s flat, "same as the tree inventory's", and that number priced a
bad afternoon: over a connection losing half its packets each stalled window
sat out the full three minutes before being dropped, and a city is a hundred
of them. The service itself answers a 500 m window in two to four seconds when
it answers at all, so sixty is generous for the read and ten for the connect;
what is slow gets one more try (:data:`RETRIES`) instead of a longer wait.
"""

RETRIES: Final = 1
"""Extra attempts for a window whose failure is the network's, not the service's.

A dropped connection or a 5xx is retried once; an ``ExceptionReport`` -- the
bbox cap, a malformed request -- is not, because the same question gets the
same answer. A **timeout** is not retried either: it is split (see
:data:`MIN_WINDOW_M`), because a window the service needs more than a minute
to answer is a window that is too big for it, and asking again just waits
twice.
"""

MIN_WINDOW_M: Final = 125.0
"""The smallest window worth asking for; below it a failure is final.

A window can be too big for the service in two ways that look nothing alike
from outside: refused outright (``Area of extension out of limits``) or
answered so slowly that the read times out. Measured on Montilla's centre:
a 500 m window with 669 buildings takes **66 s to the first byte** and 3.1 MB,
so a flat timeout either drops the dense blocks (60 s) or waits three minutes
on every stalled one (180 s). Splitting the window in four instead scales the
wait with the density, and 125 m is two halvings below the 500 m default --
an eighth of the area -- past which a failure is not about size.
"""

SPLIT_SUFFIX: Final = ".split"
"""Marker of a window the service found too big, beside where its answer would be."""

NO_RECORDS: Final = "No records founded"
"""How the service says a window holds no building (sea, a field): an empty answer.

It comes as an ``ExceptionReport``, like a refusal, but it is not one: asking
again gets the same nothing. Read as zero buildings it is cached like any other
answer, instead of being re-asked on every run and reported as a lost window
(132 of Barcelona's 1.113, all of them sea or 8 m slivers of the bbox edge).
"""

CADASTRE_FILENAME: Final = "cadastre.geojson"
"""The layer, under ``tiles/``, next to the LiDAR outlines it is compared to."""

CADASTRE_SUMMARY_FILENAME: Final = "cadastre.json"
"""How the layer was fetched, under ``tiles/`` beside it.

Written by the step and copied into the manifest by whoever writes the
manifest, because the two happen in different processes at different times:
the tile render rewrites ``index.json`` whole, and a summary that only lived
there would be lost on the next render. What it says is the honest quality
signal for the layer -- a ``cadastre.geojson`` missing a third of its windows
looks exactly like a complete one from the outside.
"""

MIN_AREA_M2: Final = 5.0
"""Below this a cadastral polygon is a porch or a slip, not a building to draw."""

_GML_ID: Final = "{http://www.opengis.net/gml/3.2}id"


@dataclass(frozen=True)
class CadastreResult:
    """The layer, and how much of the city it actually covers.

    ``failed`` is the number this exists for. The fetch drops a window that
    fails and keeps the rest -- half a city drawn beats none -- but a layer with
    holes is indistinguishable from a complete one once it is a GeoJSON on
    disk, so the count has to travel with it. Same reasoning as
    :class:`shade_pipeline.outlines.OutlineSet` recording how many polygons
    fell back to the traced staircase.
    """

    polygons: tuple[Polygon, ...]
    windows: int
    fetched: int
    """Windows the service answered on this run."""
    cached: int
    """Windows answered from disk, from an earlier run."""
    failed: int
    failures: tuple[str, ...]
    """One line per failed window: the rectangle and the reason, for the log."""
    split: int = 0
    """Windows the service could not take whole and were asked for in quarters."""

    @property
    def answered(self) -> int:
        return self.fetched + self.cached

    def summary(self) -> dict[str, Any]:
        """What goes into ``cadastre.json`` and, from there, into the manifest."""
        return {
            "windows": self.windows,
            "fetched": self.fetched,
            "cached": self.cached,
            "failed": self.failed,
            "split": self.split,
            "buildings": len(self.polygons),
        }


@dataclass(frozen=True)
class CadastreSource:
    """``BU.Building`` polygons over a projected bbox, cached on disk.

    ``client`` exists so tests can answer without a network; left unset the
    module makes its own requests, like every other source here.
    """

    url: str = CATASTRO_WFS_URL
    cache_dir: Path = DEFAULT_CADASTRE_CACHE
    window_m: float = WINDOW_M
    client: httpx.Client | None = field(default=None, compare=False)

    def fetch(self, bbox: Bbox, crs: str) -> list[Polygon]:
        """Every registered building over ``bbox``, in ``crs``, deduplicated.

        The polygons alone; :meth:`fetch_report` is the same fetch with the
        counts and the progress, and is what the chain step calls.
        """
        return list(self.fetch_report(bbox, crs).polygons)

    def fetch_report(
        self,
        bbox: Bbox,
        crs: str,
        *,
        progress: Callable[[str], None] | None = None,
        events: EventSink | None = None,
    ) -> CadastreResult:
        """The fetch, window by window, saying what each one did.

        A window that fails -- the service is down, or refuses that particular
        rectangle -- takes its own window with it and not the layer: this is an
        aid, and half a city drawn is better than none. It is **counted** and
        named in the log, because the alternative was twenty silent minutes
        and five windows gone without a trace (2026-09-04, Montilla).

        **Only what parsed gets cached**, and the ordering is the whole point:
        an ``Area of extension out of limits`` written to disk would be replayed
        as this window's answer on every later run, and the city would go on
        missing the same block for ever without anything ever failing.

        What *is* remembered of a window that was too big is that it was: a
        ``.split`` marker beside where its answer would be. Without it a warm
        cache asked every split window whole again and sat through its
        timeout before reaching the quarters it already had -- 41 minutes of
        Barcelona's 2026-12-13 rerun, for no new byte.
        """
        say = progress if progress is not None else lambda _message: None
        pending = list(_windows(bbox, self.window_m))
        found: dict[str, Polygon] = {}
        fetched = cached = split = done = 0
        failures: list[str] = []
        started = time.monotonic()

        def window_event() -> None:
            elapsed = time.monotonic() - started
            emit(
                events,
                "cadastre",
                "window",
                done=done,
                total=done + len(pending),
                eta_s=round(elapsed / done * len(pending), 1),
            )

        while pending:
            window = pending.pop(0)
            done += 1
            total = done + len(pending)
            path = self.cache_dir / _cache_name(window, crs)
            marker = path.with_suffix(SPLIT_SUFFIX)
            from_disk = path.exists()
            if not from_disk and marker.exists() and _side(window) > MIN_WINDOW_M:
                pending[0:0] = _quarters(window)
                split += 1
                say(
                    f"cadastre [{done}/{total + 4}] {_label(window)} too big last time; "
                    f"asking in quarters"
                )
                window_event()
                continue
            try:
                payload = path.read_bytes() if from_disk else self._download(window, crs)
                buildings = _buildings(payload)
            except (httpx.HTTPError, CadastreError, OSError) as error:
                reason = _reason(error)
                if _too_big(error) and _side(window) > MIN_WINDOW_M:
                    # Front of the queue, so the block finishes before the sweep
                    # moves on and the log reads as one story per window.
                    pending[0:0] = _quarters(window)
                    split += 1
                    marker.parent.mkdir(parents=True, exist_ok=True)
                    marker.touch()
                    say(
                        f"cadastre [{done}/{total + 4}] {_label(window)} {reason}; "
                        f"asking in quarters"
                    )
                else:
                    failures.append(f"{_label(window)}: {reason}")
                    say(f"cadastre [{done}/{total}] {_label(window)} failed: {reason}")
            else:
                found.update(buildings)
                if from_disk:
                    cached += 1
                else:
                    fetched += 1
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(payload)
                say(
                    f"cadastre [{done}/{total}] {_label(window)} {len(buildings)} buildings"
                    + (" (cached)" if from_disk else "")
                )
            window_event()
        return CadastreResult(
            polygons=tuple(polygon for polygon in found.values() if polygon.area >= MIN_AREA_M2),
            windows=fetched + cached + len(failures),
            fetched=fetched,
            cached=cached,
            failed=len(failures),
            failures=tuple(failures),
            split=split,
        )

    def _download(self, window: Bbox, crs: str) -> bytes:
        urn = _urn(crs)
        min_x, min_y, max_x, max_y = window
        params = {
            "service": "WFS",
            "version": "2.0.0",
            "request": "GetFeature",
            "TYPENAMES": "BU.Building",
            "SRSNAME": urn,
            "bbox": f"{min_x},{min_y},{max_x},{max_y},{urn}",
        }
        get = self.client.get if self.client is not None else httpx.get
        for attempt in range(RETRIES + 1):
            try:
                response = get(self.url, params=params, timeout=HTTP_TIMEOUT, follow_redirects=True)
                response.raise_for_status()
            except httpx.HTTPError as error:
                if attempt == RETRIES or not _retryable(error):
                    raise
                continue
            return bytes(response.content)
        raise AssertionError("unreachable: the loop returns or raises")


def _retryable(error: httpx.HTTPError) -> bool:
    """A transport failure, or a server that says it is the one having trouble.

    Not a timeout: that is the window's size talking, and it gets split.
    """
    if isinstance(error, httpx.TimeoutException):
        return False
    if isinstance(error, httpx.TransportError):
        return True
    return isinstance(error, httpx.HTTPStatusError) and error.response.status_code >= 500


def _too_big(error: Exception) -> bool:
    """The two ways the service says a window is more than it will answer."""
    if isinstance(error, httpx.TimeoutException):
        return True
    return isinstance(error, CadastreError) and "out of limits" in str(error)


def _side(window: Bbox) -> float:
    min_x, min_y, max_x, max_y = window
    return max(max_x - min_x, max_y - min_y)


def _quarters(window: Bbox) -> list[Bbox]:
    """The window cut in four at its midpoints, in the same column-major order."""
    min_x, min_y, max_x, max_y = window
    mid_x = (min_x + max_x) / 2.0
    mid_y = (min_y + max_y) / 2.0
    return [
        (min_x, min_y, mid_x, mid_y),
        (min_x, mid_y, mid_x, max_y),
        (mid_x, min_y, max_x, mid_y),
        (mid_x, mid_y, max_x, max_y),
    ]


def _reason(error: Exception) -> str:
    """One line for the log: the class when the message is empty (timeouts are)."""
    text = str(error).strip()
    return f"{type(error).__name__}: {text}" if text else type(error).__name__


def _label(window: Bbox) -> str:
    """The window as ``x0,y0-x1,y1`` in whole metres, short enough for a log line."""
    min_x, min_y, max_x, max_y = window
    return f"{round(min_x)},{round(min_y)}-{round(max_x)},{round(max_y)}"


def read_summary(tiles_dir: Path) -> dict[str, Any] | None:
    """``cadastre.json`` as written by the step, or None when there is none."""
    path = tiles_dir / CADASTRE_SUMMARY_FILENAME
    if not path.exists():
        return None
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else None


def manifest_entries(tiles_dir: Path, version: int) -> dict[str, Any]:
    """The manifest keys the layer earns, exactly when its file is on disk.

    Shared by the tile render (which builds the manifest from scratch) and by
    :func:`declare_in_manifest` (which patches one that exists), so the two
    cannot disagree about what "having a cadastre layer" means. ``version`` is
    the ``?v=`` cache buster the render stamps every URL with.
    """
    if not (tiles_dir / CADASTRE_FILENAME).exists():
        return {}
    entries: dict[str, Any] = {"cadastre_url": f"{CADASTRE_FILENAME}?v={version}"}
    summary = read_summary(tiles_dir)
    if summary is not None:
        entries["cadastre"] = summary
    return entries


class CadastreError(RuntimeError):
    """The service answered, and what it said was not buildings."""


def _urn(crs: str) -> str:
    """``EPSG:25830`` -> the URN form the service wants in both places.

    The bbox parameter carries its own CRS, and it has to be the same one the
    features come back in or the numbers are read against the wrong axes.
    """
    match = re.fullmatch(r"EPSG:(\d+)", crs.strip(), flags=re.IGNORECASE)
    if match is None:
        raise CadastreError(f"{crs!r} is not an EPSG code this service can be asked for")
    return f"urn:ogc:def:crs:EPSG::{match.group(1)}"


def _cache_name(window: Bbox, crs: str) -> str:
    """A cache filename that says what is in it: CRS and rounded window."""
    safe = re.sub(r"[^A-Za-z0-9]+", "-", crs).strip("-")
    return f"bu-building-{safe}-" + "-".join(str(round(value)) for value in window) + ".gml"


def _windows(bbox: Bbox, window_m: float) -> Iterator[Bbox]:
    """``bbox`` cut into request-sized rectangles, covering it entirely.

    No overlap is added: a WFS bbox filter selects features that *intersect*
    the rectangle, so a building on the seam comes back from both windows and
    the ``gml:id`` join drops the copy.
    """
    min_x, min_y, max_x, max_y = bbox
    x = min_x
    while x < max_x:
        y = min_y
        while y < max_y:
            yield (x, y, min(x + window_m, max_x), min(y + window_m, max_y))
            y += window_m
        x += window_m


def _local(tag: str) -> str:
    """The tag without its namespace: this document has six of them."""
    return tag.rsplit("}", 1)[-1]


def _buildings(payload: bytes) -> dict[str, Polygon]:
    """``{gml:id: polygon}`` for every building in one WFS response."""
    try:
        root = ElementTree.fromstring(payload)
    except ElementTree.ParseError as error:
        raise CadastreError(f"the service did not answer with XML: {error}") from error
    if _local(root.tag) == "ExceptionReport":
        text = " ".join(
            node.text or "" for node in root.iter() if _local(node.tag).endswith("Text")
        )
        if NO_RECORDS in text:
            return {}
        raise CadastreError(text.strip() or "the service returned an exception with no text")

    found: dict[str, Polygon] = {}
    for element in root.iter():
        if _local(element.tag) != "Building":
            continue
        identifier = element.get(_GML_ID)
        if identifier is None:
            continue
        parts = [patch for patch in _patches(element) if not patch.is_empty]
        if not parts:
            continue
        # A building registered as several patches is one entry with one id;
        # the largest is the one that carries its shape.
        found[identifier] = max(parts, key=lambda patch: patch.area)
    return found


def _patches(building: ElementTree.Element) -> Iterator[Polygon]:
    """Each ``PolygonPatch`` under a building, holes included."""
    for patch in building.iter():
        if _local(patch.tag) != "PolygonPatch":
            continue
        shell: list[tuple[float, float]] | None = None
        holes: list[list[tuple[float, float]]] = []
        for boundary in patch:
            coordinates = _positions(boundary)
            if coordinates is None:
                continue
            if _local(boundary.tag) == "exterior":
                shell = coordinates
            elif _local(boundary.tag) == "interior":
                holes.append(coordinates)
        if shell is None or len(shell) < 4:
            continue
        polygon = Polygon(shell, [hole for hole in holes if len(hole) >= 4])
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if polygon.geom_type == "Polygon" and not polygon.is_empty:
            yield polygon


def _positions(boundary: ElementTree.Element) -> list[tuple[float, float]] | None:
    """The ring under ``boundary`` as (x, y) pairs, in the CRS it was asked in.

    ``srsDimension`` is read rather than assumed: the cadastre ships 2D today,
    and a 3D ring parsed two-at-a-time would come out as a spiral of nonsense
    rather than as an error.
    """
    for node in boundary.iter():
        if _local(node.tag) != "posList" or not node.text:
            continue
        stride = int(node.get("srsDimension", "2"))
        values = [float(value) for value in node.text.split()]
        return [(values[index], values[index + 1]) for index in range(0, len(values), stride)]
    return None
