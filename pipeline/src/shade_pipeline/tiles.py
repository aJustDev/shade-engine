"""Per-instant shade overlays as raster PMTiles (see shade-docs: learning/map-tiles-pmtiles.md).

Web maps consume square 256 px tiles addressed by z/x/y in Web Mercator
(EPSG:3857): at zoom z the world is a 2^z x 2^z grid, x grows east and y
grows *south*. PMTiles packs a whole tile pyramid into one static file with
a Hilbert-ordered directory at the front, so a browser fetches any tile
with plain HTTP range requests -- the COG trick applied to web pyramids,
and the reason serving these needs no tile server, only Caddy.

Zoom bounds: Web Mercator inflates distances by 1/cos(lat) (see
shade-docs: learning/web-mercator.md), so at Cordoba's latitude (37.9 N) zoom 17
is 156543/2^17 * cos(37.9) = 0.94 m/px -- our native 1 m resolution -- and zoom
12 (~30 m/px) fits the whole city on two tiles. The pyramid nevertheless goes
to zoom 19, because a tile is no longer a resampled verdict: the horizon margin
travels to the tile grid as a continuous field and the sign is taken there (see
:func:`write_pyramid`), so the levels past the raster carry sub-pixel boundary
position rather than magnified texels. That is what stops a shadow edge from
being a staircase of whole metres, and it is the only reason to render them.

Each instant becomes TWO cast-shade files sharing one color -- buildings
(plus "other") and tree shadow -- independently toggleable (hiding the
trees set shows the streets-without-trees scenario), while the crowns
themselves live in a single static ``canopy.pmtiles`` per city: the
vertical projection of ``canopy.tif``, identical at every hour. The split
follows the physics: under-canopy shade never moves (opaque-crown
assumption), cast shadows rotate with the sun. Tiles for a fixed sun
position are immutable, which is what makes the static approach work (and
cacheable forever). The engine itself is never consulted at view time.

The PNG palette keeps a distinct index per state even where colors
coincide, so a decoded tile still knows which pixels are tree shadow;
recoloring is a palette edit away, no re-render needed.
"""

import io
import itertools
import json
import math
import tempfile
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta, tzinfo
from pathlib import Path
from typing import BinaryIO, Final
from zoneinfo import ZoneInfo

import mercantile
import numpy as np
import numpy.typing as npt
import rasterio
from affine import Affine
from PIL import Image
from pmtiles.tile import Compression, TileType, zxy_to_tileid
from pmtiles.writer import Writer
from pvlib.solarposition import declination_spencer71
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

from shade_core.artifacts import (
    COVERAGE_FILENAME,
    DSM_FILENAME,
    HORIZON_EVERGREEN_FILENAME,
    HORIZON_NOVEG_FILENAME,
    LANDCOVER_FILENAME,
    load_metadata,
)
from shade_core.config import Bbox, CityConfig
from shade_core.shade import LEAF_HABIT_CAVEAT, OPAQUE_CANOPY_CAVEAT, Landcover, LeafHabit
from shade_core.solar import SunPosition, sun_position
from shade_pipeline import strips
from shade_pipeline.area import read_area, wgs84_geometry
from shade_pipeline.budget import (
    check_scratch_space,
    check_worker_budget,
    cpu_budget,
    estimate_mask_distances_bytes,
    estimate_stack_disk_bytes,
    estimate_tiles_worker_bytes,
    rss_snapshot,
    warn_if_serial_is_tight,
)
from shade_pipeline.cadastre import CATASTRO_ATTRIBUTION
from shade_pipeline.cadastre import manifest_entries as cadastre_manifest_entries
from shade_pipeline.events import EventSink, emit
from shade_pipeline.grid import grid_shape, transform_from_bbox
from shade_pipeline.outlines import building_outlines, outlines_geojson
from shade_pipeline.progress import format_bytes, format_duration
from shade_pipeline.relief import DEFAULT_SMOOTH_SIGMA_PX, hillshade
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
    block_cache_env,
    compose_state,
    npy_shape,
    read_npy_rows,
    uncovered_rows,
    write_mask_distances,
)

DEFAULT_MIN_ZOOM: Final = 12
DEFAULT_MAX_ZOOM: Final = 19
"""Deepest zoom rendered: ~0.23 m/px at lat 37.9, four times the raster.

It used to be 17, because 17 is the native 1 m and anything past it could only
repeat pixels. Since the verdict is thresholded on the tile grid rather than at
1 m (see :func:`write_pyramid`), the deeper levels carry real sub-pixel
position instead of magnified texels, which is where a shadow edge stops being
a staircase. Two levels cost about 4x the pyramid on disk -- measured, not
16x, because the added tiles are mostly flat and compress to nothing.
"""
TILE_SIZE: Final = 256


TileState = npt.NDArray[np.uint8]
"""One tile's state codes, ``TILE_SIZE`` square."""
TILES_DIRNAME: Final = "tiles"
MANIFEST_FILENAME: Final = "index.json"
BASEMAP_FILENAME: Final = "basemap.pmtiles"
PARTIAL_SUFFIX: Final = ".partial"
"""Appended while an archive is being written; removed by the rename that ends it."""
RENDER_STATE_FILENAME: Final = "render.json"
"""What the pyramids in this directory were rendered from, for :func:`build_tiles`.

Existence of a ``.pmtiles`` says it finished; this says it finished *from the
artifacts and zoom range being asked for now*. Without it a resumed render
would happily keep pyramids built at another ``--max-zoom``, or from the
rasters of a previous build of the same city."""

_WEB_MERCATOR_CIRCUMFERENCE: Final = 2.0 * math.pi * 6378137.0

OVERLAY_ALPHA: Final = 200
SHADE_COLOR: Final = (36, 48, 94, OVERLAY_ALPHA)  # deep indigo: any cast shade
CANOPY_COLOR: Final = (31, 90, 74, OVERLAY_ALPHA)  # green-teal: static tree crowns

SHADE_COLORS: Final[dict[int, tuple[int, int, int, int]]] = {
    STATE_SUN: (0, 0, 0, 0),  # sun = transparent: the overlay only paints shade
    STATE_SHADE_BUILDING: SHADE_COLOR,
    # Cast tree shadow renders exactly like building shade (indigo): its own
    # palette index survives in the file, only the color coincides.
    STATE_SHADE_VEGETATION: SHADE_COLOR,
    STATE_SHADE_OTHER: SHADE_COLOR,
    STATE_OUTSIDE: (0, 0, 0, 0),
}
CANOPY_COLORS: Final[dict[int, tuple[int, int, int, int]]] = {
    STATE_SUN: (0, 0, 0, 0),
    STATE_SHADE_BUILDING: (0, 0, 0, 0),
    STATE_SHADE_VEGETATION: CANOPY_COLOR,
    STATE_SHADE_OTHER: (0, 0, 0, 0),
    STATE_OUTSIDE: (0, 0, 0, 0),
}

CANOPY_TILES_FILENAME: Final = "canopy.pmtiles"

BUILDINGS_COLOR: Final = (61, 67, 80, OVERLAY_ALPHA)  # slate grey: LiDAR footprint
BUILDINGS_COLORS: Final[dict[int, tuple[int, int, int, int]]] = {
    STATE_SUN: (0, 0, 0, 0),
    STATE_SHADE_BUILDING: BUILDINGS_COLOR,
    STATE_SHADE_VEGETATION: (0, 0, 0, 0),
    STATE_SHADE_OTHER: (0, 0, 0, 0),
    STATE_OUTSIDE: (0, 0, 0, 0),
}
BUILDINGS_TILES_FILENAME: Final = "buildings.pmtiles"

RELIEF_NONE: Final = 0
RELIEF_TONES: Final = (1, 2, 3, 4)
RELIEF_STATES: Final = (RELIEF_NONE, *RELIEF_TONES)
"""The relief's own palette vocabulary: nothing, then four tones dark to light.

Plain slot numbers and not shade verdicts. They collide with ``STATE_SUN`` and
friends by value and mean nothing of the sort -- which is exactly why the
palette became a property of each output instead of a module constant.
"""

RELIEF_COLORS: Final[dict[int, tuple[int, int, int, int]]] = {
    RELIEF_NONE: (0, 0, 0, 0),
    1: (22, 24, 30, OVERLAY_ALPHA),
    2: (39, 42, 51, OVERLAY_ALPHA),
    3: (58, 63, 75, OVERLAY_ALPHA),
    4: (90, 97, 116, OVERLAY_ALPHA),
}
"""Four steps below the slate grey of the flat footprint, shadow to highlight.

Four and not a continuous ramp because the tiles are paletted PNGs and the
whole recolouring machinery depends on that. Compared side by side against a
continuous hillshade of Montalban the difference at map scale is small, and it
falls on the right side: the quantized version is flatter, which is what a layer
that sits *under* the shade overlay wants.

And *below* it, deliberately. Rendered at the brightness of the flat footprint
and composited under the winter shade of Montalban, the roofs won the picture:
the eye went to the texture and the indigo in the streets became the quiet part,
which is backwards for a map about shade. These are that first set at 75%, which
keeps every party wall legible and gives the streets back.
"""

RELIEF_EDGES: Final = (0.45, 0.62, 0.78)
"""Illumination cuts between the four tones, on the [0, 1] the hillshade gives.

Not evenly spaced: flat roofs sit at ``sin(45 deg) = 0.707`` and would otherwise
all land in one bucket, taking the roofscape with them.
"""

RELIEF_SMOOTH_SIGMA_PX: Final = DEFAULT_SMOOTH_SIGMA_PX
"""Re-exported so the render's own knobs read together; see the constant."""

RELIEF_TILES_FILENAME: Final = "relief.pmtiles"
STATIC_FILENAMES: Final = {
    "canopy": CANOPY_TILES_FILENAME,
    "buildings": BUILDINGS_TILES_FILENAME,
    "relief": RELIEF_TILES_FILENAME,
}
"""The hour-independent sets, and the file each one writes."""

OUTLINES_FILENAME: Final = "outlines.geojson"
"""Our own building outlines, as vectors (:mod:`shade_pipeline.outlines`).

Not a tile set, and deliberately not part of :data:`STATIC_FILENAMES`: it is
one file for the whole city, written by the parent instead of by a render
worker. A raster at 1 m cannot draw a straight wall at any zoom, and this is
the layer that can.
"""


OUTLINE_COLOR: Final = (150, 160, 178, 255)  # slate, brighter than the relief it sits on
CADASTRE_COLOR: Final = (216, 158, 92, 255)  # ochre: a second opinion, told apart by hue

CAST_KINDS: Final = ("building", "trees")
"""The two disjoint cast-shade sets every instant wrote before fase 14, in filename order."""

# Fase 14: one cast-shade set per instant whose palette index says *what*
# shades each pixel, so the client can draw any combination of the layer
# toggles and of the leaf state of the chosen date from the same file. Eight
# classes, ``skyline | trees << 1``, so the PNG stays at 4 bits a pixel (PIL
# writes 4 bits for a palette of 16 entries or fewer):
CAST_SKYLINE: Final = 1
"""Bit 0: the skyline without trees -- buildings and terrain -- shades the pixel."""
TREES_NONE: Final = 0
"""No tree shades it, or the crown overhead paints it in the canopy layer."""
TREES_ALWAYS: Final = 1
"""Evergreen trees shade it, outside any crown: tree shade all year."""
TREES_LEAFY: Final = 2
"""Only deciduous trees shade it, outside any crown: tree shade when they have leaves."""
TREES_LEAFLESS: Final = 3
"""Under a deciduous crown, and evergreen trees shade it: with leaves the crown
paints it, without them the evergreen cast shade shows through."""
CAST_OUTSIDE: Final = 8
"""A roof, or a pixel the build never computed: no claim at all, never painted.

Kept apart from 0 (nothing shades it) for the same reason ``STATE_OUTSIDE`` is
kept apart from ``STATE_SUN`` in the old sets: both are transparent, but only
one of them says the sun reaches the ground there."""
CAST_CLASSES: Final = (*range(8), CAST_OUTSIDE)
"""The cast palette's vocabulary: ``skyline | trees << 1`` for every pair, then outside.

Nine entries, so the PNG stays at 4 bits a pixel."""
CAST_BLANK: Final = frozenset({0, CAST_OUTSIDE})
"""A tile holding nothing else is skipped above the lowest zoom."""


def cast_class_is_painted(index: int, *, skyline: bool, trees: bool, leaves: bool) -> bool:
    """Whether a client with these toggles, on a date with or without leaves, paints a class.

    The rule the viewer applies, written once here so the default palette, the
    preview and the tests agree with it.
    """
    if index == CAST_OUTSIDE:
        return False
    tree_part = index >> 1
    tree_shade = (
        tree_part == TREES_ALWAYS
        or (tree_part == TREES_LEAFY and leaves)
        or (tree_part == TREES_LEAFLESS and not leaves)
    )
    return (skyline and bool(index & CAST_SKYLINE)) or (trees and tree_shade)


CAST_COLORS: Final[dict[int, tuple[int, int, int, int]]] = {
    index: (
        SHADE_COLOR
        if cast_class_is_painted(index, skyline=True, trees=True, leaves=True)
        else (0, 0, 0, 0)
    )
    for index in CAST_CLASSES
}
"""Colours baked into the file: every toggle on, with leaves. The client
recolours by index, so this is only what a client that does not decode sees."""

CANOPY_CLASS_NONE: Final = 0
CANOPY_CLASS_EVERGREEN: Final = 1
CANOPY_CLASS_DECIDUOUS: Final = 2
CANOPY_CLASS_OUTSIDE: Final = 3
CANOPY_CLASSES: Final = (
    CANOPY_CLASS_NONE,
    CANOPY_CLASS_EVERGREEN,
    CANOPY_CLASS_DECIDUOUS,
    CANOPY_CLASS_OUTSIDE,
)
"""The crowns by habit, for a client to hide the deciduous ones when bare."""
CANOPY_CLASS_COLORS: Final[dict[int, tuple[int, int, int, int]]] = {
    CANOPY_CLASS_NONE: (0, 0, 0, 0),
    CANOPY_CLASS_EVERGREEN: CANOPY_COLOR,
    CANOPY_CLASS_DECIDUOUS: CANOPY_COLOR,
    CANOPY_CLASS_OUTSIDE: (0, 0, 0, 0),
}

# The 2026 declination-ladder preset: 7 canonical dates at ~even solar
# declination steps (-23.4 to +23.4 in ~7.8 deg rungs), each rendered hourly
# within safe daylight (both boundary hours verified > 1.4 deg of apparent
# elevation at Cordoba and Montilla; more-eastern cities would shift solar
# time and should re-check). Why declination and not calendar weeks: a fixed
# instant's shade depends only on the sun's (azimuth, elevation), which
# depend only on declination and local solar time -- and declination is
# SYMMETRIC around the solstices (May 4 == Aug 9, Mar 21 == Sep 22...), so 7
# rungs cover the whole year and any calendar date maps to its declination
# twin with < ~4 deg of error at the rung midpoint (see the manifest
# ``ladder`` field, which ships that mapping). Entries: (date, first hour,
# last hour), civil local hours; ZoneInfo resolves each date's DST offset.
LADDER_PRESET_2026: Final[tuple[tuple[str, int, int], ...]] = (
    ("2026-02-07", 9, 18),  # decl -15.6 (CET)
    ("2026-03-01", 8, 18),  # decl -7.9 (CET)
    ("2026-03-21", 8, 19),  # decl ~0: equinox (CET)
    ("2026-04-10", 8, 20),  # decl +7.7 (CEST)
    ("2026-05-04", 8, 21),  # decl +15.7 (CEST)
    ("2026-06-21", 8, 21),  # decl +23.4: summer solstice (CEST)
    ("2026-12-21", 9, 17),  # decl -23.4: winter solstice (CET)
)

# PNG palette: state code -> palette index; colors and per-index alpha (tRNS
# chunk) travel with every tile. Browsers decode paletted PNG natively and
# the flat-color tiles compress to a few KB each.
PALETTE_STATES: Final = (
    STATE_SUN,
    STATE_SHADE_BUILDING,
    STATE_SHADE_VEGETATION,
    STATE_SHADE_OTHER,
    STATE_OUTSIDE,
)


def palette_bytes(
    colors: Mapping[int, tuple[int, int, int, int]],
    states: Sequence[int] = PALETTE_STATES,
) -> tuple[bytes, bytes]:
    """(RGB palette, per-index alpha) PNG chunks for a state->RGBA mapping.

    ``states`` fixes the order, because the order *is* the file format: the
    index written into every pixel is a position in this tuple. A set with its
    own vocabulary passes its own -- the relief has four tones and no verdict
    -- and everything that reads those tiles back has to be told the same
    tuple. Defaulted, so the three shade sets are unchanged byte for byte.
    """
    rgb = bytes(channel for state in states for channel in colors[state][:3])
    trns = bytes(colors[state][3] for state in states)
    return rgb, trns


def palette_index(states: Sequence[int] = PALETTE_STATES) -> npt.NDArray[np.uint8]:
    """state code -> palette position, as a 256-entry lookup."""
    index = np.zeros(256, dtype=np.uint8)
    for position, state in enumerate(states):
        index[state] = position
    return index


def transparent_states(
    colors: Mapping[int, tuple[int, int, int, int]],
    states: Sequence[int] = PALETTE_STATES,
) -> npt.NDArray[np.bool_]:
    """Which state codes paint nothing, as a 256-entry lookup.

    Read from the palette rather than named: a tile is empty when everything in
    it is invisible *in this file's colours*, which is not the same question as
    "is it sunlit".

    It changes nothing for the sets that existed before it -- verified on
    Montalban, byte for byte -- and that is not luck: the canopy palette does
    declare building shade transparent, but its composer never emits that state,
    so the old test on ``STATE_SUN | STATE_OUTSIDE`` was exactly right for
    everything then being written. What it buys is the relief, whose "nothing
    here" is its own code and would otherwise have been skipped correctly only
    by the coincidence of numbering it zero.
    """
    lookup = np.zeros(256, dtype=np.bool_)
    for state in states:
        lookup[state] = colors[state][3] == 0
    return lookup


_INDEX_OF_STATE: Final = palette_index()


def season_preset_instants(tz: tzinfo) -> list[datetime]:
    """The 2026 declination-ladder preset as aware datetimes in the city's zone.

    The fixed ladder of 83 instants, drawn for the Andalusian cities. Renders
    and graphs use :func:`city_ladder_instants` since 2026-12-12; this stays
    because the bench reproduces published figures over exactly these.

    DST trap: the preset straddles the March/October changes (Spain runs
    UTC+1 in March/December, UTC+2 in June/September). ``ZoneInfo`` resolves
    each date's offset; never bake a fixed offset into a list of instants
    that crosses a DST boundary.
    """
    return [
        datetime.fromisoformat(f"{day}T{hour:02d}:00").replace(tzinfo=tz)
        for day, first, last in LADDER_PRESET_2026
        for hour in range(first, last + 1)
    ]


def city_ladder(config: CityConfig) -> list[tuple[str, int, int]]:
    """The ladder's seven dates with **this city's** daylight hours, (date, first, last).

    ``LADDER_PRESET_2026`` fixed the hours once, in civil time, for the
    Andalusian cities it was drawn for. Civil time is the same across a time
    zone and the sun is not: Barcelona sits 7 degrees east of Cordoba on the
    same clock, so its sun sets ~28 minutes earlier, and on 4 May at 21:00 it is
    2.2 degrees below the horizon -- a night instant that the render and the
    graph rightly refuse. Fixed hours also left out hours with sun in every
    city (07:00 on 21 June, 18:00 on 21 December in Cordoba).

    So the hours of each rung are the whole local hours at which the sun is up
    over the centre of the city's bbox -- the same single sun ``build_tiles``
    renders and validates with -- and every city gets its own count (86 in
    Barcelona and in the Andalusian cities alike, with different hours). The
    dates, and so the declination mapping in :func:`declination_ladder`, stay
    the same for everyone. Everything downstream reads the hours a city really
    has: the manifest lists its instants, and the route graph records its
    columns in its own ladder (``shade-docs: decisions/ADR-033``).
    """
    west, south, east, north = bounds_wgs84(config.crs, config.bbox)
    lat, lon = (south + north) / 2.0, (west + east) / 2.0
    zone = ZoneInfo(config.timezone)
    rungs = []
    for day, _first, _last in LADDER_PRESET_2026:
        lit = [
            hour
            for hour in range(24)
            if sun_position(
                lat, lon, datetime.fromisoformat(f"{day}T{hour:02d}:00").replace(tzinfo=zone)
            ).is_up
        ]
        rungs.append((day, lit[0], lit[-1]))
    return rungs


def city_ladder_instants(config: CityConfig) -> list[datetime]:
    """:func:`city_ladder` as aware instants in the city's zone, rung by rung, hour by hour."""
    zone = ZoneInfo(config.timezone)
    return [
        datetime.fromisoformat(f"{day}T{hour:02d}:00").replace(tzinfo=zone)
        for day, first, last in city_ladder(config)
        for hour in range(first, last + 1)
    ]


def declination_ladder() -> list[dict[str, object]]:
    """The manifest ``ladder``: each rung's declination and the dates it covers.

    Every 2026 calendar day is assigned to the rung with the closest solar
    declination (Spencer 1971 series, the same approximation family pvlib
    uses for fast solar position). Because declination is symmetric around
    the solstices, most rungs cover two date ranges (one per half-year):
    August 9 maps to the May 4 rung, October days to the March ones. The
    client resolves any picked date to its rung through ``covers``.
    """

    def decl(day: date) -> float:
        return float(np.degrees(declination_spencer71(day.timetuple().tm_yday)))

    rungs = [date.fromisoformat(day) for day, _first, _last in LADDER_PRESET_2026]
    rung_decl = {day: decl(day) for day in rungs}
    year = [date(2026, 1, 1) + timedelta(days=n) for n in range(365)]
    assigned = {day: min(rungs, key=lambda rung: abs(decl(day) - rung_decl[rung])) for day in year}
    covers: dict[date, list[list[str]]] = {day: [] for day in rungs}
    run_start = year[0]
    for previous, day in itertools.pairwise(year):
        if assigned[day] is not assigned[previous]:
            covers[assigned[previous]].append([run_start.isoformat(), previous.isoformat()])
            run_start = day
    covers[assigned[year[-1]]].append([run_start.isoformat(), year[-1].isoformat()])
    return [
        {
            "date": day.isoformat(),
            "declination_deg": round(rung_decl[day], 2),
            "covers": covers[day],
        }
        for day in rungs
    ]


def bounds_wgs84(crs: str, bbox: Bbox) -> Bbox:
    """(west, south, east, north) in degrees covering a projected bbox.

    Transforms all four corners and takes the envelope: projected edges
    curve in lon/lat, so transforming only two corners can clip the extent.
    """
    transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    min_x, min_y, max_x, max_y = bbox
    lons, lats = transformer.transform([min_x, max_x, min_x, max_x], [min_y, min_y, max_y, max_y])
    return (min(lons), min(lats), max(lons), max(lats))


def _encode_png(
    state_tile: npt.NDArray[np.uint8],
    palette: tuple[bytes, bytes],
    index: npt.NDArray[np.uint8] = _INDEX_OF_STATE,
) -> bytes:
    rgb, trns = palette
    image = Image.fromarray(index[state_tile], mode="P")
    image.putpalette(rgb)
    buffer = io.BytesIO()
    # No ``optimize``: it searched for the smallest zlib stream and was half of
    # a render once the warp got its cache back. Measured on one instant of
    # montilla-test: 8.6 s -> 1.1 s for 11% more bytes (4.03 -> 4.46 MiB), with
    # the same pixels. Accepted on 2026-12-12; PNG is lossless either way.
    image.save(buffer, format="PNG", transparency=trns)
    return buffer.getvalue()


@contextmanager
def _as_dataset(
    bands: npt.NDArray[np.floating] | npt.NDArray[np.uint8],
    transform: Affine,
    crs: str,
    nodata: float | None,
) -> Generator[rasterio.DatasetReader]:
    """A (bands, rows, cols) stack as an in-memory GTiff, open for reading.

    In RAM, for a reason that no longer holds. It was measured as 68 s from a
    ``MemoryFile`` against 137 s from a temporary GTiff on ``cordoba-test``, but
    with the block cache at 512 bytes (see :data:`shade_raster.GDAL_CACHE_MB`): the warper
    re-decoded every block for every tile, and the file system paid for it
    twice. With the real cache the two cost the same -- S8.2 measured -0.5% on
    ``montilla-test`` and -0.2% on Montilla, same PMTiles -- and the file takes
    this copy out of anonymous memory (Montilla's write phase, 1,391 to 891
    MiB). S8.3 moves the stack to disk, strip by strip; until then the copy is
    one extra stack while the pyramid is written, which
    :mod:`shade_pipeline.budget` prices.

    Tiled in ``TILE_SIZE`` blocks and not in GTiff's default strips: a strip is
    a whole row of the city, so the cache a tile needs to warp would grow with
    the city's width (ten times larger in Barcelona than in ``montilla-test``).
    Same output, and the same speed on the measured instant.
    """
    count, rows, cols = bands.shape
    with MemoryFile() as memory:
        with memory.open(
            **_stack_profile(count, rows, cols, bands.dtype.name, transform, crs, nodata)
        ) as dataset:
            dataset.write(bands)
        with memory.open() as source:
            yield source


def _stack_profile(
    count: int, rows: int, cols: int, dtype: str, transform: Affine, crs: str, nodata: float | None
) -> dict[str, object]:
    """How a warp source is created, in memory or on disk: one profile for both.

    The warper decides how to chunk and what counts as nodata from the source's
    properties -- size, geotransform, dtype, band count, nodata, tiling -- and
    never from how its bytes got there. Sharing this is what makes a stack
    written strip by strip to disk the same source as one written whole to a
    ``MemoryFile``, and so the same PMTiles.
    """
    return {
        "driver": "GTiff",
        "width": cols,
        "height": rows,
        "count": count,
        "dtype": dtype,
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
        "tiled": True,
        "blockxsize": TILE_SIZE,
        "blockysize": TILE_SIZE,
    }


@dataclass(frozen=True)
class PyramidOutput:
    """One file a warp pass produces: where it goes and how a tile is made."""

    path: Path
    compose: Callable[[npt.NDArray[np.float32] | None, npt.NDArray[np.uint8] | None], TileState]
    colors: Mapping[int, tuple[int, int, int, int]]
    metadata: dict[str, object] | None = None
    states: tuple[int, ...] = PALETTE_STATES
    """The palette's vocabulary and its order; see :func:`palette_bytes`."""
    blank_values: frozenset[int] | None = None
    """When set, a tile is blank only if every pixel holds one of these values.

    The default rule -- blank when everything is transparent in the file's own
    colours -- is wrong for the cast set by causes: a class can be invisible in
    the baked colours and visible to a client on a leafless date."""


def write_pyramids(
    outputs: Sequence[PyramidOutput],
    *,
    continuous: npt.NDArray[np.float32] | None,
    categorical: npt.NDArray[np.uint8] | None,
    categorical_nodata: float | None = None,
    transform: Affine,
    crs: str,
    bounds: Bbox,
    min_zoom: int = DEFAULT_MIN_ZOOM,
    max_zoom: int = DEFAULT_MAX_ZOOM,
) -> list[tuple[int, int]]:
    """Warp the sources once and write every output from it; (written, skipped) each.

    Zooms are walked ascending and tiles within a zoom in Hilbert (tileid)
    order, so each writer stays clustered. Per zoom one ``WarpedVRT`` per source
    reprojects onto a Web Mercator grid anchored on the tile lattice, and every
    tile is a plain 256 px window read.

    **The verdict is composed per tile, not before.** ``continuous`` carries
    fields whose sign is the answer (the horizon margin, the signed distance of
    a mask); they are resampled and only then compared against zero by each
    output's ``compose``, so the boundary lands at a sub-pixel position and its
    corners come out rounded instead of stepping in whole metres.
    ``categorical`` carries labels, which have no meaningful average and travel
    nearest.

    Resampling of the continuous stack follows the direction of the zoom:
    ``bilinear`` where a zoom is finer than the raster (the case this exists
    for) and ``average`` where it is coarser, because a 2x2 bilinear probe of a
    downsample aliases thin shadows that an area mean keeps.

    **Several outputs share one pass on purpose.** An instant's two cast-shade
    sets differ only in how the same composed state is folded, and warping is
    what the phase costs -- rendering them separately would resample every tile
    of the city twice for nothing.

    Fully transparent tiles (all sun or outside) are skipped above
    ``min_zoom``: an absent tile renders as nothing, and most of a pyramid
    is sun. At ``min_zoom`` tiles are always written -- the writer cannot
    finalize an empty archive, and deduplication stores the shared blank
    PNG only once.
    """
    # GDAL's block cache defaults to 5% of physical RAM *per process*, which on
    # a render pool is several GiB of budget nobody asked for. Capped, but not
    # removed: neighbouring tiles share source blocks, and without a cache the
    # warper decodes them again for every tile (see shade_raster.GDAL_CACHE_MB).
    with ExitStack() as stack:
        stack.enter_context(block_cache_env())
        fields_source = (
            None
            if continuous is None
            else stack.enter_context(_as_dataset(continuous, transform, crs, float("nan")))
        )
        labels_source = (
            None
            if categorical is None
            else stack.enter_context(_as_dataset(categorical, transform, crs, categorical_nodata))
        )
        return _warp_pyramids(
            outputs,
            fields_source=fields_source,
            labels_source=labels_source,
            categorical_nodata=categorical_nodata,
            source_resolution=abs(transform.a),
            bounds=bounds,
            min_zoom=min_zoom,
            max_zoom=max_zoom,
        )


def _pmtiles_writer(handle: BinaryIO, spool_dir: Path | None) -> Writer:
    """A PMTiles writer whose tile spool lives in ``spool_dir``, not in ``/tmp``.

    The library's writer keeps every tile it is given in a ``TemporaryFile``
    until ``finalize`` copies them after the directory, and that file goes to
    the default temporary directory. Where ``/tmp`` is a tmpfs -- this machine:
    29 GB -- those bytes are RAM that no process's peak shows, one archive per
    output per worker, and a wide render pool can fill it (found in S8.3, fixed
    in S8.4). The render units spool beside their stack, on disk; the output
    is the same bytes either way.
    """
    writer = Writer(handle)
    if spool_dir is not None:
        writer.tile_f.close()
        # Owned by the writer, like the one it replaces: finalize closes it.
        writer.tile_f = tempfile.TemporaryFile(dir=spool_dir)  # noqa: SIM115
    return writer


def _warp_pyramids(
    outputs: Sequence[PyramidOutput],
    *,
    fields_source: rasterio.DatasetReader | None,
    labels_source: rasterio.DatasetReader | None,
    categorical_nodata: float | None,
    source_resolution: float,
    bounds: Bbox,
    min_zoom: int,
    max_zoom: int,
    spool_dir: Path | None = None,
) -> list[tuple[int, int]]:
    """The warp pass of :func:`write_pyramids`, from sources already open.

    The render units open their stacks from disk and come in here directly;
    :func:`write_pyramids` builds in-memory ones from arrays first. The caller
    owns the GDAL environment. ``spool_dir`` is where the PMTiles writers keep
    tile bytes until they finalize (see :func:`_pmtiles_writer`).
    """
    west, south, east, north = bounds
    palettes = [palette_bytes(output.colors, output.states) for output in outputs]
    indexes = [palette_index(output.states) for output in outputs]
    invisible = [transparent_states(output.colors, output.states) for output in outputs]
    counts = [[0, 0] for _ in outputs]
    ground_scale = math.cos(math.radians((south + north) / 2.0))
    sources: list[tuple[rasterio.DatasetReader, bool, float | None]] = []
    if fields_source is not None:
        sources.append((fields_source, True, float("nan")))
    if labels_source is not None:
        # Nodata is the caller's call, and the two paths need opposite
        # answers: a lone state raster wants STATE_OUTSIDE beyond its edge,
        # while the render path must NOT mask 255, which is a real blocker
        # class (NO_BLOCKER). There the continuous NaN marks what is off
        # the raster, so the fill value never gets read.
        sources.append((labels_source, False, categorical_nodata))
    with ExitStack() as stack:
        # Written under a scratch name and renamed once finalized, so the real
        # filename only ever exists on a complete archive. A PMTiles writer
        # lays its directory down in `finalize`, which means an interrupted
        # render used to leave a plausible-looking file (often 0 bytes) exactly
        # where a finished one belongs -- and nothing downstream could tell
        # them apart. This is what makes resuming a render a question of
        # whether the path exists.
        partials = [output.path.with_name(output.path.name + PARTIAL_SUFFIX) for output in outputs]
        writers = [
            _pmtiles_writer(stack.enter_context(open(path, "wb")), spool_dir) for path in partials
        ]
        for zoom in range(min_zoom, max_zoom + 1):
            tiles = sorted(
                mercantile.tiles(west, south, east, north, [zoom]),
                key=lambda t: int(zxy_to_tileid(t.z, t.x, t.y)),
            )
            x0 = min(t.x for t in tiles)
            y0 = min(t.y for t in tiles)
            resolution = _WEB_MERCATOR_CIRCUMFERENCE / (2**zoom * TILE_SIZE)
            upsampling = resolution * ground_scale <= source_resolution
            corner = mercantile.xy_bounds(x0, y0, zoom)
            grid = {
                "crs": "EPSG:3857",
                "transform": from_origin(corner.left, corner.top, resolution, resolution),
                "width": (max(t.x for t in tiles) - x0 + 1) * TILE_SIZE,
                "height": (max(t.y for t in tiles) - y0 + 1) * TILE_SIZE,
            }
            with ExitStack() as warps:
                vrts = [
                    warps.enter_context(
                        WarpedVRT(
                            source,
                            resampling=(
                                (Resampling.bilinear if upsampling else Resampling.average)
                                if smooth
                                else Resampling.nearest
                            ),
                            nodata=nodata,
                            **grid,
                        )
                    )
                    for source, smooth, nodata in sources
                ]
                fields = vrts[0] if fields_source is not None else None
                labels = vrts[-1] if labels_source is not None else None
                for tile in tiles:
                    window = Window(
                        (tile.x - x0) * TILE_SIZE,
                        (tile.y - y0) * TILE_SIZE,
                        TILE_SIZE,
                        TILE_SIZE,
                    )
                    read_fields = None if fields is None else fields.read(window=window)
                    read_labels = None if labels is None else labels.read(window=window)
                    tileid = int(zxy_to_tileid(tile.z, tile.x, tile.y))
                    for index, output in enumerate(outputs):
                        data = output.compose(read_fields, read_labels)
                        blank = (
                            bool(np.isin(data, list(output.blank_values)).all())
                            if output.blank_values is not None
                            else bool(invisible[index][data].all())
                        )
                        if blank and zoom > min_zoom:
                            counts[index][1] += 1
                            continue
                        writers[index].write_tile(
                            tileid, _encode_png(data, palettes[index], indexes[index])
                        )
                        counts[index][0] += 1
        header = {
            "tile_type": TileType.PNG,
            # PNG is already compressed; a GZIP wrapper here would make
            # clients "decompress" bytes that are not further encoded.
            "tile_compression": Compression.NONE,
            "min_lon_e7": round(west * 1e7),
            "min_lat_e7": round(south * 1e7),
            "max_lon_e7": round(east * 1e7),
            "max_lat_e7": round(north * 1e7),
            "center_zoom": (min_zoom + max_zoom) // 2,
            "center_lon_e7": round((west + east) / 2 * 1e7),
            "center_lat_e7": round((south + north) / 2 * 1e7),
        }
        for writer, output in zip(writers, outputs, strict=True):
            writer.finalize(header, output.metadata or {})
    # Outside the ExitStack, so every handle is closed before the rename: on a
    # single filesystem `replace` is atomic, and a reader either sees the old
    # archive or the new one, never a half-written directory.
    for partial, output in zip(partials, outputs, strict=True):
        partial.replace(output.path)
    return [(written, skipped) for written, skipped in counts]


def write_instant_pmtiles(
    path: Path,
    state: npt.NDArray[np.uint8],
    transform: Affine,
    crs: str,
    bounds: Bbox,
    *,
    min_zoom: int = DEFAULT_MIN_ZOOM,
    max_zoom: int = DEFAULT_MAX_ZOOM,
    metadata: dict[str, object] | None = None,
    colors: Mapping[int, tuple[int, int, int, int]] = SHADE_COLORS,
) -> tuple[int, int]:
    """Pyramid from a finished state raster: categorical, nearest, no threshold.

    The plain case, for callers that already hold the verdict. The render path
    does not take it -- it hands :func:`write_pyramid` the continuous fields
    precisely so the verdict is not fixed at 1 m.
    """

    def take_state(
        _fields: npt.NDArray[np.float32] | None, labels: npt.NDArray[np.uint8] | None
    ) -> TileState:
        assert labels is not None
        band: TileState = labels[0]
        return band

    (result,) = write_pyramids(
        [PyramidOutput(path=path, compose=take_state, colors=colors, metadata=metadata)],
        continuous=None,
        categorical=state[np.newaxis, ...],
        categorical_nodata=float(STATE_OUTSIDE),
        transform=transform,
        crs=crs,
        bounds=bounds,
        min_zoom=min_zoom,
        max_zoom=max_zoom,
    )
    return result


@dataclass(frozen=True)
class RenderJob:
    """One unit of rendering: an instant (two files) or a static set (one).

    Deliberately self-contained and picklable. Unlike the horizon sweep, whose
    workers inherit city-sized rasters through ``fork``, everything a tile
    worker needs fits in a message and it opens the artifacts itself -- so any
    start method works and nothing has to survive a fork after GDAL has run.
    """

    artifact_dir: Path
    tiles_dir: Path
    transform: Affine
    crs: str
    bounds: Bbox
    min_zoom: int
    max_zoom: int
    city_name: str
    attribution: tuple[str, ...]
    when: datetime | None = None
    sun: SunPosition | None = None
    static: str | None = None
    work_dir: Path | None = None
    """The render's work directory: the roof and crown distances that
    :func:`write_mask_distances` left, and a scratch subdirectory per unit for
    its stack. `build_tiles` fills it in, once per render; None makes the unit
    make its own, distances included, which is what a direct caller gets."""
    by_cause: bool = False
    """The artifacts have the skylines by cause (fase 14): one cast set per
    instant with the causes in its palette, and crowns by habit."""
    strip_rows: int | None = None
    """Rows per strip of the stack; None is :func:`strips.strip_rows`'s default.

    In the job and not a module constant because pool workers are fresh
    interpreters: a monkeypatched constant would never reach them. The output
    is the same for any height, which is what the tests pin."""

    @property
    def label(self) -> str:
        return self.static if self.static is not None else f"{self.when:%Y%m%dT%H%M}"

    @property
    def filenames(self) -> tuple[str, ...]:
        """The archives this unit is responsible for.

        Derived from the job rather than reported by the render, so the parent
        can ask whether a unit is already on disk without opening a raster --
        and so the two answers cannot drift apart, because the render names its
        outputs from here too.
        """
        if self.static is not None:
            return (STATIC_FILENAMES[self.static],)
        if self.by_cause:
            return (f"shade-{self.label}.pmtiles",)
        return tuple(f"shade-{self.label}-{kind}.pmtiles" for kind in CAST_KINDS)

    @property
    def urls(self) -> tuple[tuple[str, str], ...]:
        """(manifest key, filename) of an instant's archives."""
        if self.static is not None:
            return ()
        if self.by_cause:
            return (("cast", self.filenames[0]),)
        return tuple(zip(CAST_KINDS, self.filenames, strict=True))

    def is_rendered(self) -> bool:
        """True when every archive of this unit exists under its final name."""
        return all((self.tiles_dir / name).exists() for name in self.filenames)


@dataclass(frozen=True)
class FileSummary:
    """One finished pyramid, for the progress line and the totals."""

    filename: str
    written: int
    skipped: int
    size: int


@dataclass(frozen=True)
class RenderResult:
    """What a finished unit reports back: its files, its timings, its identity.

    Instants carry ``when``, ``sun`` and the bare filenames they wrote; the
    manifest entry itself is assembled by the parent, which is the one holding
    the cache-busting version and the legacy aliases. Static sets carry none of
    that.
    """

    label: str
    files: tuple[FileSummary, ...]
    elapsed_s: float
    state_s: float
    when: datetime | None = None
    sun: SunPosition | None = None
    peak_rss_b: int | None = None
    """The worker's high-water mark after this unit, so the parent can compare
    what a worker really touched against :func:`budget.estimate_tiles_worker_bytes`.
    None where there is no procfs, or for a reused unit nobody rendered."""
    urls: tuple[tuple[str, str], ...] = ()
    reused: bool = False
    """True when the archives were already on disk and this run did not touch them.

    Such a unit still has to appear in ``results``: the manifest is assembled
    from them, so a resumed render that dropped them would publish a timeline
    missing every instant it did not personally write."""

    @property
    def written(self) -> int:
        return sum(summary.written for summary in self.files)

    @property
    def skipped(self) -> int:
        return sum(summary.skipped for summary in self.files)

    @property
    def size(self) -> int:
        return sum(summary.size for summary in self.files)


def _reused_result(job: RenderJob) -> RenderResult:
    """The report a unit would have made, read off the archives already there.

    Written and skipped tile counts come back as zero because this run wrote
    none; the totals line reports reuse separately rather than inventing
    numbers it cannot know.
    """
    names = job.filenames
    files = tuple(FileSummary(name, 0, 0, (job.tiles_dir / name).stat().st_size) for name in names)
    return RenderResult(
        # Statics label themselves by filename and instants by id; matched here
        # so a resumed run's progress lines read like an ordinary one's.
        label=names[0] if job.static is not None else job.label,
        files=files,
        elapsed_s=0.0,
        state_s=0.0,
        when=job.when,
        sun=job.sun,
        urls=job.urls,
        reused=True,
    )


def render_state(min_zoom: int, max_zoom: int, built_at: datetime) -> dict[str, object]:
    """What a pyramid directory was rendered from; compared verbatim on resume.

    Deliberately about *inputs*, not outputs: the build timestamp changes
    whenever the city's rasters are rebuilt, and the zoom range changes what
    every archive contains. It does not fingerprint the pipeline's own code, so
    ``--resume`` after editing the render is the caller's judgement call --
    which is why resuming is opt-in and not the default.
    """
    return {
        "artifact_built_at": built_at.isoformat(),
        "min_zoom": min_zoom,
        "max_zoom": max_zoom,
    }


def read_render_state(tiles_dir: Path) -> dict[str, object] | None:
    """The recorded render state of a tiles directory, or None if absent/unreadable."""
    path = tiles_dir / RENDER_STATE_FILENAME
    try:
        loaded: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return None
    return loaded


def render_unit(job: RenderJob) -> RenderResult:
    """Produce a unit's pyramids and report on them; the unit of work.

    The same function on both paths -- called directly in serial, submitted to
    the pool in parallel -- so the two cannot drift apart.
    """
    # The whole unit under the pinned cache, not only its warp: GDALSetCacheMax
    # is sticky and rasterio's Env does not restore it on exit, so until S8.3 a
    # worker's first unit read its fields with GDAL's default of 5% of RAM and
    # only the later ones with GDAL_CACHE_MB.
    with block_cache_env():
        result = _render_static(job) if job.static is not None else _render_instant(job)
    # Stamped here, on the way out of the worker, because this is the one place
    # every unit passes through and the peak is only meaningful after the work.
    snapshot = rss_snapshot()
    return replace(result, peak_rss_b=None if snapshot is None else snapshot["peak"])


Plan = tuple[
    str,
    Callable[[npt.NDArray[np.float32] | None, npt.NDArray[np.uint8] | None], TileState],
    str,
    Mapping[int, tuple[int, int, int, int]],
]
"""One output of a unit: (filename, compose, label, colors)."""


def _outputs(job: RenderJob, plans: Sequence[Plan], states: tuple[int, ...]) -> list[PyramidOutput]:
    """The pyramids a unit writes, from its plans; shared with the tests' reference path."""
    blank_values = CAST_BLANK if states == CAST_CLASSES else None
    return [
        PyramidOutput(
            path=job.tiles_dir / filename,
            compose=compose,
            colors=colors,
            metadata={
                "name": f"{job.city_name} {label}",
                "attribution": " / ".join(job.attribution),
            },
            states=states,
            blank_values=blank_values,
        )
        for filename, compose, label, colors in plans
    ]


def _instant_plans(job: RenderJob) -> list[Plan]:
    """An instant's cast shade: one set by causes, or the two disjoint sets of before."""
    assert job.when is not None
    if job.by_cause:
        (name,) = job.filenames
        label = f"shade (causes) {job.when.isoformat()}"
        return [(name, _cast_cause_compose(), label, CAST_COLORS)]
    return [
        (name, _cast_shade_compose(kind), f"shade ({kind}) {job.when.isoformat()}", SHADE_COLORS)
        for kind, name in zip(CAST_KINDS, job.filenames, strict=True)
    ]


def _mask_compose(
    present: int,
) -> Callable[[npt.NDArray[np.float32] | None, npt.NDArray[np.uint8] | None], TileState]:
    """Tile from one signed-distance band: inside the mask gets ``present``.

    The threshold is the whole point of doing it here: a mask resampled as a
    label steps in whole source pixels, while the zero crossing of its
    resampled distance lands between them and rounds the corners.
    """

    def compose(
        fields: npt.NDArray[np.float32] | None, labels: npt.NDArray[np.uint8] | None
    ) -> TileState:
        assert fields is not None and labels is not None
        distance = fields[0]
        state = np.where(distance > 0.0, np.uint8(present), np.uint8(STATE_SUN)).astype(np.uint8)
        state[np.isnan(distance) | (labels[0] != 0)] = STATE_OUTSIDE
        return state

    return compose


def _static_plan(job: RenderJob) -> tuple[list[Plan], tuple[int, ...]]:
    """A static set's single output and the palette vocabulary it uses."""
    (filename,) = job.filenames
    if job.static == "relief":
        return [(filename, _relief_compose(), "building relief", RELIEF_COLORS)], RELIEF_STATES
    if job.static == "canopy" and job.by_cause:
        compose = _canopy_cause_compose()
        return [(filename, compose, "tree canopy", CANOPY_CLASS_COLORS)], CANOPY_CLASSES
    if job.static == "canopy":
        compose = _mask_compose(STATE_SHADE_VEGETATION)
        return [(filename, compose, "tree canopy", CANOPY_COLORS)], PALETTE_STATES
    compose = _mask_compose(STATE_SHADE_BUILDING)
    return [(filename, compose, "buildings (lidar)", BUILDINGS_COLORS)], PALETTE_STATES


def _write(
    job: RenderJob,
    plans: Sequence[Plan],
    *,
    stack: tuple[Path, Path],
    states: tuple[int, ...] = PALETTE_STATES,
) -> list[FileSummary]:
    """Write every plan in a single warp pass over the unit's stack on disk."""
    fields_path, labels_path = stack
    with rasterio.open(fields_path) as fields, rasterio.open(labels_path) as labels:
        results = _warp_pyramids(
            _outputs(job, plans, states),
            fields_source=fields,
            labels_source=labels,
            categorical_nodata=None,
            source_resolution=abs(job.transform.a),
            bounds=job.bounds,
            min_zoom=job.min_zoom,
            max_zoom=job.max_zoom,
            # The tile spool beside the stack, in the unit's own scratch.
            spool_dir=fields_path.parent,
        )
    return [
        FileSummary(filename, written, skipped, (job.tiles_dir / filename).stat().st_size)
        for (filename, _compose, _label, _colors), (written, skipped) in zip(
            plans, results, strict=True
        )
    ]


@contextmanager
def _unit_dirs(job: RenderJob) -> Generator[tuple[Path, Path]]:
    """(work, unit): the render's work directory, and this unit's scratch inside it.

    The unit's subdirectory holds its stack and goes away when the unit ends,
    failed or not, so a render keeps at most one stack per worker on disk. A
    job without a work directory (a direct caller) gets a temporary one with
    the distances computed in it, beside ``v1/`` like the render's.
    """
    with ExitStack() as stack:
        if job.work_dir is None:
            work = Path(
                stack.enter_context(
                    tempfile.TemporaryDirectory(
                        dir=Path(job.artifact_dir).parent, prefix=".tiles-work-"
                    )
                )
            )
            write_mask_distances(job.artifact_dir, work)
        else:
            work = job.work_dir
        unit = Path(
            stack.enter_context(tempfile.TemporaryDirectory(dir=work, prefix=f"{job.label}-"))
        )
        yield work, unit


def _write_stack(
    unit: Path,
    job: RenderJob,
    *,
    rows: int,
    cols: int,
    fields_count: int,
    labels_count: int,
    produce: Callable[[int, int], tuple[npt.NDArray[np.float32], npt.NDArray[np.uint8]]],
) -> tuple[Path, Path]:
    """The unit's warp sources as two tiled GTiffs, written a strip of rows at a time.

    ``produce(start, stop)`` returns the strip's continuous bands (float32,
    NaN off the raster) and its labels (uint8). Only one strip is ever in
    memory; the warper later reads the files through GDAL's block cache, which
    S8.2 measured as costing the same as the old in-memory stack. Both files
    are closed before this returns, and that matters: GDAL keeps dirty blocks
    per handle, and the warp opens new ones.
    """
    height = job.strip_rows or strips.strip_rows(rows, cols)
    fields_path, labels_path = unit / "fields.tif", unit / "labels.tif"
    fields_profile = _stack_profile(
        fields_count, rows, cols, "float32", job.transform, job.crs, float("nan")
    )
    labels_profile = _stack_profile(labels_count, rows, cols, "uint8", job.transform, job.crs, None)
    with (
        rasterio.open(fields_path, "w", **fields_profile, bigtiff="IF_SAFER") as fields,
        rasterio.open(labels_path, "w", **labels_profile, bigtiff="IF_SAFER") as labels,
    ):
        for start, stop in strips.strip_spans(rows, height):
            continuous, categorical = produce(start, stop)
            window = Window(0, start, cols, stop - start)
            fields.write(continuous, window=window)
            labels.write(categorical, window=window)
    return fields_path, labels_path


@contextmanager
def _open_optional(path: Path) -> Generator[rasterio.DatasetReader | None]:
    """The dataset at ``path`` if it exists, else None (``coverage.tif`` is optional)."""
    if not path.exists():
        yield None
        return
    with rasterio.open(path) as dataset:
        yield dataset


RELIEF_HALO_ROWS: Final = int(4.0 * RELIEF_SMOOTH_SIGMA_PX + 0.5) + 1 + 2
"""Rows of DSM read beyond each relief strip, so the strip is exact.

The illumination is focal, not local: a gaussian of radius ``int(4 * sigma +
0.5)`` (scipy's default truncation, 5 px at sigma 1.2) and then a central
difference, one more row each side. Rows that far from the edge of what was
read come out bit for bit as in the whole raster; two more are slack. The
reflection at the raster's own top and bottom is the same either way, because
a strip that touches them reads no halo there.
"""


def _illumination_rows(
    dsm: rasterio.DatasetReader, start: int, stop: int, resolution_m: float
) -> npt.NDArray[np.float32]:
    """The relief's illumination for rows ``start:stop``, from a haloed DSM window."""
    rows, cols = dsm.height, dsm.width
    top, bottom = max(0, start - RELIEF_HALO_ROWS), min(rows, stop + RELIEF_HALO_ROWS)
    surface = dsm.read([1], window=Window(0, top, cols, bottom - top))[0]
    lit = hillshade(surface, resolution_m, smooth_sigma_px=RELIEF_SMOOTH_SIGMA_PX)
    return lit[start - top : stop - top]


def _render_static(job: RenderJob) -> RenderResult:
    """The three hour-independent sets: crowns, LiDAR footprint and relief.

    No roof mask on the canopy: a crown overhanging a roof is still a tree.
    The relief is the buildings again, shaded by their own height instead of
    filled flat: two neighbours sharing a party wall are one blob in a mask,
    which has no interior, and the DSM gives them back their shape. Its
    illumination is computed on the artifact's own grid in the city's
    projected CRS and travels as a continuous field for the warp to resample;
    computing it after the reprojection would measure slopes against a Web
    Mercator metre, which is not one (:mod:`shade_pipeline.relief`).
    """
    start = time.monotonic()
    directory = Path(job.artifact_dir)
    plans, states = _static_plan(job)
    with (
        _unit_dirs(job) as (work, unit),
        _open_optional(directory / COVERAGE_FILENAME) as coverage,
        ExitStack() as sources,
    ):
        produce: Callable[[int, int], tuple[npt.NDArray[np.float32], npt.NDArray[np.uint8]]]
        if job.static == "relief":
            dsm = sources.enter_context(rasterio.open(directory / DSM_FILENAME))
            rows, cols = dsm.height, dsm.width
            resolution_m = abs(dsm.transform.a)

            def produce(a: int, b: int) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.uint8]]:
                lit = _illumination_rows(dsm, a, b, resolution_m)
                roof = read_npy_rows(work / ROOF_DISTANCE_FILENAME, a, b)
                return np.stack([lit, roof]), uncovered_rows(coverage, a, b, cols)[np.newaxis]

            fields_count = 2
            labels_count = 1
        else:
            name = CANOPY_DISTANCE_FILENAME if job.static == "canopy" else ROOF_DISTANCE_FILENAME
            rows, cols = npy_shape(work / name)
            with_habit = job.static == "canopy" and job.by_cause

            def produce(a: int, b: int) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.uint8]]:
                distance = read_npy_rows(work / name, a, b)
                uncovered = uncovered_rows(coverage, a, b, cols)
                if with_habit:
                    habit = _crown_habit_rows(work, a, b, cols)
                    return distance[np.newaxis], np.stack([uncovered, habit])
                return distance[np.newaxis], uncovered[np.newaxis]

            fields_count = 1
            labels_count = 2 if with_habit else 1
        stack = _write_stack(
            unit,
            job,
            rows=rows,
            cols=cols,
            fields_count=fields_count,
            labels_count=labels_count,
            produce=produce,
        )
        (summary,) = _write(job, plans, stack=stack, states=states)
    return RenderResult(
        label=summary.filename,
        files=(summary,),
        elapsed_s=time.monotonic() - start,
        state_s=0.0,
    )


def _relief_compose() -> Callable[
    [npt.NDArray[np.float32] | None, npt.NDArray[np.uint8] | None], TileState
]:
    """One tile of the relief: four tones inside the footprint, nothing outside.

    The illumination is cut into tones *after* resampling, for the reason every
    verdict here is composed per tile: thresholding first and resampling the
    result would average tone numbers, and a tone halfway between two others
    means nothing.
    """

    def compose(
        fields: npt.NDArray[np.float32] | None, labels: npt.NDArray[np.uint8] | None
    ) -> TileState:
        assert fields is not None and labels is not None
        illumination, distance = fields
        tone = np.digitize(illumination, RELIEF_EDGES).astype(np.uint8) + np.uint8(1)
        inside = (distance > 0.0) & np.isfinite(illumination) & (labels[0] == 0)
        state: TileState = np.where(inside, tone, np.uint8(RELIEF_NONE)).astype(np.uint8)
        return state

    return compose


def _crown_habit_rows(work: Path, start: int, stop: int, cols: int) -> npt.NDArray[np.uint8]:
    """The nearest crown's habit for rows ``start:stop``; all unknown if it was not written."""
    path = work / CROWN_HABIT_FILENAME
    if not path.exists():
        return np.zeros((stop - start, cols), dtype=np.uint8)
    rows: npt.NDArray[np.uint8] = read_npy_rows(path, start, stop).astype(np.uint8)
    return rows


def _crowns(
    canopy_distance: npt.NDArray[np.float32], crown_habit: npt.NDArray[np.uint8]
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """(under an evergreen crown, under a deciduous crown) on the tile grid.

    Deciduous only where the habit says so: a crown with no recorded habit is
    the declared default, evergreen, as in the point engine.
    """
    under = canopy_distance > 0.0
    deciduous = under & (crown_habit == LeafHabit.DECIDUOUS)
    return under & ~deciduous, deciduous


def _cast_cause_compose() -> Callable[
    [npt.NDArray[np.float32] | None, npt.NDArray[np.uint8] | None], TileState
]:
    """One tile of the cast set by causes: ``skyline | trees << 1`` per pixel.

    Every margin is thresholded on the tile's own grid, as the old sets did,
    so each cause keeps its sub-pixel edge. The tree part follows the rule
    that the canopy layer paints what lies under a crown that has leaves:

    - under an evergreen crown: nothing (the crown is always there);
    - under a deciduous crown: :data:`TREES_LEAFLESS` if evergreen trees shade
      it, so it shows when the crown is bare, else nothing;
    - outside the crowns: :data:`TREES_ALWAYS` if evergreen trees shade it,
      :data:`TREES_LEAFY` if only deciduous ones do.

    Roofs and what was never computed are :data:`CAST_OUTSIDE`.
    """

    def compose(
        fields: npt.NDArray[np.float32] | None, labels: npt.NDArray[np.uint8] | None
    ) -> TileState:
        assert fields is not None and labels is not None
        margin_noveg, margin_evergreen, margin_deciduous, roof_distance, canopy_distance = fields
        uncovered, crown_habit = labels
        evergreen = margin_evergreen > 0.0
        deciduous = margin_deciduous > 0.0
        crown_evergreen, crown_deciduous = _crowns(canopy_distance, crown_habit)
        outside_crowns = ~(crown_evergreen | crown_deciduous)
        trees = np.zeros(evergreen.shape, dtype=np.uint8)
        trees[outside_crowns & deciduous] = TREES_LEAFY
        trees[outside_crowns & evergreen] = TREES_ALWAYS
        trees[crown_deciduous & evergreen] = TREES_LEAFLESS
        state: TileState = ((margin_noveg > 0.0).astype(np.uint8) | (trees << 1)).astype(np.uint8)
        # NaN marks what the warp filled beyond the raster.
        state[(roof_distance > 0.0) | np.isnan(margin_noveg) | (uncovered != 0)] = CAST_OUTSIDE
        return state

    return compose


def _canopy_cause_compose() -> Callable[
    [npt.NDArray[np.float32] | None, npt.NDArray[np.uint8] | None], TileState
]:
    """One tile of the crowns by habit: evergreen, deciduous, or nothing."""

    def compose(
        fields: npt.NDArray[np.float32] | None, labels: npt.NDArray[np.uint8] | None
    ) -> TileState:
        assert fields is not None and labels is not None
        distance = fields[0]
        uncovered, crown_habit = labels
        crown_evergreen, crown_deciduous = _crowns(distance, crown_habit)
        state: TileState = np.zeros(distance.shape, dtype=np.uint8)
        state[crown_evergreen] = CANOPY_CLASS_EVERGREEN
        state[crown_deciduous] = CANOPY_CLASS_DECIDUOUS
        state[np.isnan(distance) | (uncovered != 0)] = CANOPY_CLASS_OUTSIDE
        return state

    return compose


def _cast_shade_compose(
    kind: str,
) -> Callable[[npt.NDArray[np.float32] | None, npt.NDArray[np.uint8] | None], TileState]:
    """One tile of a cast-shade set, thresholded on the tile's own grid.

    Two disjoint sets of the same color, cut by "would this hold without the
    trees" and not by which obstacle won the argmax -- which is why
    ``STATE_SHADE_BOTH`` goes in the building set. Hiding the trees set is then
    literally the street without its trees, and hiding the buildings set is the
    shade the trees *add*. Disjoint matters: both files paint at
    ``OVERLAY_ALPHA``, so an overlap would double-darken.
    """

    def compose(
        fields: npt.NDArray[np.float32] | None, labels: npt.NDArray[np.uint8] | None
    ) -> TileState:
        assert fields is not None and labels is not None
        margin, margin_noveg, roof_distance, canopy_distance = fields
        blocker, uncovered = labels
        under_canopy = canopy_distance > 0.0
        # NaN marks what the warp filled beyond the raster: sunlit is precisely
        # the wrong answer where there is no data, and neither is roof.
        state = compose_state(
            shaded=margin > 0.0,
            holds=margin_noveg > 0.0,
            blocker=blocker,
            under_canopy=under_canopy,
            roof=roof_distance > 0.0,
            outside=np.isnan(margin) | (uncovered != 0),
        )
        # Under-canopy pixels move to the static canopy layer: the per-instant
        # sets keep only *cast* shade. Dropped pixels become STATE_SUN,
        # keeping STATE_OUTSIDE strictly for roofs and uncovered pixels. Under
        # a crown that also sits in a building's shadow the state is BOTH,
        # which stays: felling that tree would not put the pixel in the sun.
        state[under_canopy & (state == STATE_SHADE_VEGETATION)] = STATE_SUN
        if kind == "building":
            state[state == STATE_SHADE_VEGETATION] = STATE_SUN
            state[state == STATE_SHADE_BOTH] = STATE_SHADE_BUILDING
        else:
            state[(state != STATE_SHADE_VEGETATION) & (state != STATE_OUTSIDE)] = STATE_SUN
        return state

    return compose


def _render_instant(job: RenderJob) -> RenderResult:
    """One instant: its continuous fields, then its two disjoint cast-shade sets.

    Nothing here decides sol/sombra. The fields go to the pyramid as they are
    and the comparison happens per tile, which is what puts the shadow edge at
    a sub-pixel position instead of on the 1 m lattice. They are produced a
    strip of rows at a time into a stack on disk (S8.3), so what an instant
    holds in memory is one strip and not the city.
    """
    assert job.when is not None and job.sun is not None  # the parent validated both
    start = time.monotonic()
    directory = Path(job.artifact_dir)
    with _unit_dirs(job) as (work, unit), InstantSources(directory, job.sun) as sources:
        cols = sources.cols

        def produce_causes(a: int, b: int) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.uint8]]:
            continuous = np.stack(
                [
                    *sources.cause_fields(a, b),
                    read_npy_rows(work / ROOF_DISTANCE_FILENAME, a, b),
                    read_npy_rows(work / CANOPY_DISTANCE_FILENAME, a, b),
                ]
            )
            categorical = np.stack(
                [uncovered_rows(sources.coverage, a, b, cols), _crown_habit_rows(work, a, b, cols)]
            )
            return continuous, categorical

        def produce(a: int, b: int) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.uint8]]:
            margin, margin_noveg, blocker = sources.fields(a, b)
            continuous = np.stack(
                [
                    margin,
                    margin_noveg,
                    read_npy_rows(work / ROOF_DISTANCE_FILENAME, a, b),
                    read_npy_rows(work / CANOPY_DISTANCE_FILENAME, a, b),
                ]
            )
            categorical = np.stack([blocker, uncovered_rows(sources.coverage, a, b, cols)])
            return continuous, categorical

        stack = _write_stack(
            unit,
            job,
            rows=sources.rows,
            cols=cols,
            fields_count=5 if job.by_cause else 4,
            labels_count=2,
            produce=produce_causes if job.by_cause else produce,
        )
        state_s = time.monotonic() - start
        # Both sets in one pass: they fold the same composed state differently,
        # and warping the city twice to do that is the whole cost of the phase.
        files = _write(
            job,
            _instant_plans(job),
            stack=stack,
            states=CAST_CLASSES if job.by_cause else PALETTE_STATES,
        )

    return RenderResult(
        label=job.label,
        files=tuple(files),
        elapsed_s=time.monotonic() - start,
        state_s=state_s,
        when=job.when,
        sun=job.sun,
        urls=job.urls,
    )


def _render_parallel(jobs: list[RenderJob], workers: int) -> Generator[RenderResult]:
    """Yield finished units as they land, out of order.

    No start-method pinning, unlike the sweep: a job is a message, so there is
    nothing to inherit. A dead worker (usually the OOM killer) ends the render
    loudly rather than leaving a manifest that promises files nobody wrote.
    """
    executor = ProcessPoolExecutor(max_workers=workers)
    try:
        futures = [executor.submit(render_unit, job) for job in jobs]
        try:
            for future in as_completed(futures):
                yield future.result()
        except BrokenProcessPool as exc:
            raise RuntimeError(
                f"a tile render worker died (of {workers}); the usual cause is the "
                "OOM killer -- retry with fewer --workers"
            ) from exc
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def write_vector_layers(
    config: CityConfig,
    artifact_dir: Path,
    tiles_dir: Path,
    *,
    progress: Callable[[str], None],
) -> None:
    """Write the LiDAR outlines: our own building shapes, as vectors.

    Not a tile pyramid, so it does not go through the render pool: seconds of
    work on the parent. The cadastre used to be written here too, after the
    render, and a network fetch at the tail of an hour of tiles turned out to
    be the wrong place for it -- it is its own step now
    (:mod:`shade_pipeline.cadastre_layer`), and the manifest below only asks
    the directory whether its layer is there.
    """
    with rasterio.open(artifact_dir / LANDCOVER_FILENAME) as src:
        mask = src.read(1) == Landcover.BUILDING
        transform = src.transform
    outlines = building_outlines(mask, transform)
    (tiles_dir / OUTLINES_FILENAME).write_text(
        outlines_geojson(outlines.polygons, config.crs) + "\n", encoding="utf-8"
    )
    progress(
        f"{OUTLINES_FILENAME}: {len(outlines.polygons)} outlines "
        f"({outlines.regularized} regularized, {outlines.fell_back} left as traced), "
        f"{outlines.area_m2 / 1e4:.1f} ha"
    )


def build_tiles(
    config: CityConfig,
    artifact_dir: str | Path,
    instants: Sequence[datetime],
    *,
    min_zoom: int = DEFAULT_MIN_ZOOM,
    max_zoom: int = DEFAULT_MAX_ZOOM,
    workers: int = 1,
    resume: bool = False,
    progress: Callable[[str], None] | None = None,
    events: EventSink | None = None,
    strip_rows: int | None = None,
) -> Path:
    """Render two cast-shade PMTiles per instant, a static canopy set, and the manifest.

    The per-instant sets carry cast shadow only -- ``building`` (plus
    "other") and ``trees`` -- in one shared color; under-canopy pixels are
    excluded from both: they belong to the static *canopy* set, the crowns'
    vertical projection, written once per city because it is identical at
    every hour. Building interiors are masked transparent in the cast sets
    -- nobody stands on a roof, and the basemap already draws the buildings
    -- turning the overlay into street-level shade only.

    The manifest is what the web client consumes: available instants (with
    the naive local ``at`` string ready for the API's ``?at=`` parameter),
    relative tile URLs with a ``?v=`` epoch (cache busting against
    long-lived immutable caching), bounds, colors, the declination
    ``ladder`` (any calendar date -> its rung) and attribution. It stays
    ``schema_version`` 2 with additive fields: ``urls.{building,trees}``,
    ``canopy_url``, ``relief_url``, ``ladder`` and ``model_caveats`` are the
    current contract,
    while the
    legacy ``url``/``urls.building`` (cast building shade, same semantics
    as the original split) and ``urls.vegetation`` (pointing at the static
    canopy) keep a deployed schema-2 client rendering sensibly without
    changes. Output lands under ``<artifact_dir>/tiles/``; the basemap is cut
    by its own chain step (:mod:`shade_pipeline.basemap`) and ``basemap_url``
    appears only when that file is actually on disk.

    ``resume`` skips units whose archives are already on disk, and only when
    ``render.json`` says they came from these artifacts and this zoom range.
    It is off by default because that file tracks the *inputs* and not the
    pipeline code that read them: continuing an interrupted render is exactly
    what it is for, re-running after editing the renderer is not. A render of
    83 instants is six hours, and before this the nineteenth failure threw away
    the eighteen units that had succeeded.
    """
    echo = progress if progress is not None else lambda _message: None
    metadata = load_metadata(artifact_dir)
    transform = transform_from_bbox(metadata.bbox, metadata.resolution_m)
    west, south, east, north = bounds_wgs84(metadata.crs, metadata.bbox)
    center_lon = (west + east) / 2.0
    center_lat = (south + north) / 2.0

    ordered = sorted(instants)
    tiles_dir = Path(artifact_dir) / TILES_DIRNAME
    tiles_dir.mkdir(parents=True, exist_ok=True)
    by_cause = all(
        (Path(artifact_dir) / name).exists()
        for name in (HORIZON_NOVEG_FILENAME, HORIZON_EVERGREEN_FILENAME)
    )
    common = {
        "artifact_dir": Path(artifact_dir),
        "tiles_dir": tiles_dir,
        "transform": transform,
        "crs": metadata.crs,
        "bounds": (west, south, east, north),
        "min_zoom": min_zoom,
        "max_zoom": max_zoom,
        "city_name": config.name,
        "attribution": tuple(metadata.attribution),
        "strip_rows": strip_rows,
        "by_cause": by_cause,
    }

    # Validate every instant in the parent, before a single worker exists: a
    # naive datetime or a night sun should cost nothing, not a phase.
    jobs = [RenderJob(**common, static=name) for name in STATIC_FILENAMES]
    for when in ordered:
        if when.tzinfo is None:
            raise ValueError(f"naive instant {when.isoformat()}; attach the city timezone")
        # One sun for the whole city: across an 8 km bbox the sun's position
        # varies by well under the horizon quantization step.
        sun = sun_position(center_lat, center_lon, when)
        if not sun.is_up:
            raise ValueError(
                f"{when.isoformat()}: sun elevation is {sun.elevation_deg:.1f} deg "
                "(night); pick a daylight instant"
            )
        jobs.append(RenderJob(**common, when=when, sun=sun))

    # What this render is about to produce, and what a later one compares
    # against to decide whether anything on disk can be trusted.
    state = render_state(min_zoom, max_zoom, metadata.built_at)
    pending = jobs
    reused: list[RenderResult] = []
    if resume:
        recorded = read_render_state(tiles_dir)
        if recorded == state:
            pending = [job for job in jobs if not job.is_rendered()]
            reused = [_reused_result(job) for job in jobs if job.is_rendered()]
        elif recorded is None:
            echo("resume: no render.json in the tiles directory; rendering every unit")
        else:
            echo(
                "resume: the tiles on disk came from other inputs "
                "(rebuilt artifacts or another zoom range); rendering every unit"
            )
    if reused:
        echo(f"resume: {len(reused)} of {len(jobs)} units already rendered")
        emit(events, "tiles", "resumed", reused=len(reused), total=len(jobs))
    # Written now rather than on success, and that is the whole point: an
    # interrupted render has to leave behind what it was rendering, or the
    # resume it exists for has nothing to compare against.
    (tiles_dir / RENDER_STATE_FILENAME).write_text(
        json.dumps(state, indent=2) + "\n", encoding="utf-8"
    )

    workers = max(1, workers)
    rows, cols = grid_shape(metadata.bbox, metadata.resolution_m)
    per_worker = estimate_tiles_worker_bytes(rows, cols)
    if workers > 1:
        # Before the pool exists, never after. Since S8.3 this footprint is
        # one strip and not the city, but the lever is still fewer workers.
        check_worker_budget(workers, per_worker)
    else:
        # ...and when there is no lever left, say so anyway, so the serial
        # path never walks into the OOM killer in silence.
        warn_if_serial_is_tight(per_worker, progress)
    if pending:
        # The render's one global computation, the two signed distances, runs
        # in this process before any worker exists; since S8.3 it, and not a
        # worker, is the peak of a render. And every worker now keeps its
        # unit's stack on disk, so the scratch has to hold one per worker
        # plus the distances.
        warn_if_serial_is_tight(estimate_mask_distances_bytes(rows, cols), progress)
        check_scratch_space(
            Path(artifact_dir).parent,
            8 * rows * cols + min(workers, len(pending)) * estimate_stack_disk_bytes(rows, cols),
            hint="; free some, or use fewer --workers",
        )

    build_start = time.monotonic()
    total_written = 0
    total_skipped = 0
    peak_rss_b = 0
    total_bytes = sum(result.size for result in reused)
    version = int(time.time())
    if not pending:
        echo("nothing to render; rewriting the manifest from the tiles already there")
    elif workers > 1:
        echo(f"rendering {len(pending)} units on {workers} workers")
    else:
        echo(
            f"rendering {len(pending)} units serially "
            f"({cpu_budget()} cores available; --workers N to parallelise)"
        )
    emit(events, "tiles", "started", units=len(pending), reused=len(reused), workers=workers)

    results: list[RenderResult] = list(reused)
    # The roof and crown distances do not depend on the sun, so they are
    # computed here once instead of in each of the 83 instants and again in
    # the static sets (S8.1). The directory sits beside v1/ and never inside
    # it: publish sends v1/ and v1/tiles/ whole, and this is a working file,
    # not an artifact. The parent pays one pair of distance transforms (~40 B
    # per pixel, once, before any worker exists), under a single worker's peak.
    with tempfile.TemporaryDirectory(dir=Path(artifact_dir).parent, prefix=".tiles-work-") as work:
        if pending:
            distances_start = time.monotonic()
            write_mask_distances(artifact_dir, work)
            echo(
                "roof and crown distances computed once in "
                f"{format_duration(time.monotonic() - distances_start)}"
            )
            pending = [replace(job, work_dir=Path(work)) for job in pending]
        producer: Generator[RenderResult] = (
            (render_unit(job) for job in pending)
            if workers == 1
            else _render_parallel(pending, workers)
        )
        with closing(producer) as finished:
            for done, result in enumerate(finished, start=1):
                results.append(result)
                total_written += result.written
                total_skipped += result.skipped
                total_bytes += result.size
                for summary in result.files:
                    echo(
                        f"[{done}/{len(pending)}] {summary.filename}: "
                        f"{summary.written} tiles written, "
                        f"{summary.skipped} transparent skipped ({format_bytes(summary.size)})"
                    )
                # Reported on completion, not on start: with N units in flight
                # there is no meaningful "current" one. The ETA is held back until
                # the first full batch has landed, because until then the elapsed
                # time covers units that have not finished.
                if result.peak_rss_b is not None:
                    peak_rss_b = max(peak_rss_b, result.peak_rss_b)
                line = (
                    f"[{done}/{len(pending)}] {result.label} done in "
                    f"{format_duration(result.elapsed_s)} "
                    f"(state raster in {format_duration(result.state_s)})"
                )
                eta_s = None
                if done >= workers:
                    average = (time.monotonic() - build_start) / done
                    eta_s = average * (len(pending) - done)
                    line += f", eta {format_duration(eta_s)}"
                echo(line)
                emit(
                    events,
                    "tiles",
                    "unit",
                    label=result.label,
                    done=done,
                    total=len(pending),
                    elapsed_s=round(result.elapsed_s, 1),
                    eta_s=None if eta_s is None else round(eta_s, 1),
                )

    # Phases on the structured channel, as `build` has: the console reads the
    # latest one, and until now the tail of this step -- vectors, manifest --
    # ran under a bar that said "86 of 86" and nothing else.
    emit(
        events, "tiles", "phase", name="render", elapsed_s=round(time.monotonic() - build_start, 1)
    )
    vectors_start = time.monotonic()
    write_vector_layers(config, Path(artifact_dir), tiles_dir, progress=echo)
    emit(
        events,
        "tiles",
        "phase",
        name="outlines",
        elapsed_s=round(time.monotonic() - vectors_start, 1),
    )
    cadastre_entries = cadastre_manifest_entries(tiles_dir, version)
    extra_attribution = (CATASTRO_ATTRIBUTION,) if cadastre_entries else ()

    canopy_url = f"{CANOPY_TILES_FILENAME}?v={version}"
    buildings_url = f"{BUILDINGS_TILES_FILENAME}?v={version}"
    relief_url = f"{RELIEF_TILES_FILENAME}?v={version}"

    # Chronological, not order of arrival: workers finish out of order and the
    # client reads this list as a timeline.
    rendered = [
        (item, item.when, item.sun)
        for item in results
        if item.when is not None and item.sun is not None
    ]
    rendered.sort(key=lambda triple: triple[1])
    entries: list[dict[str, object]] = []
    for item, moment, position in rendered:
        # urls.vegetation points a schema-2 client's toggle at the static
        # canopy, and url is the legacy alias of the building set. The ?v=
        # lands here because the parent is the one holding the version. A
        # schema-3 manifest carries only the cast set by causes.
        urls = {} if by_cause else {"vegetation": canopy_url}
        urls.update({kind: f"{name}?v={version}" for kind, name in item.urls})
        offset = f"{moment:%z}"
        entries.append(
            {
                "id": item.label,
                "date": f"{moment:%Y-%m-%d}",
                "time": f"{moment:%H:%M}",
                "at": moment.replace(tzinfo=None).isoformat(timespec="minutes"),
                "utc_offset": f"{offset[:3]}:{offset[3:]}",
                **({} if by_cause else {"url": urls["building"]}),
                "urls": urls,
                "sun": {
                    "azimuth_deg": round(position.azimuth_deg, 2),
                    "elevation_deg": round(position.elevation_deg, 2),
                },
            }
        )

    manifest: dict[str, object] = {
        "schema_version": 3 if by_cause else 2,
        "city": config.id,
        "name": config.name,
        "timezone": config.timezone,
        "bounds_wgs84": [round(value, 6) for value in (west, south, east, north)],
        "center_wgs84": [round(center_lon, 6), round(center_lat, 6)],
        "min_zoom": min_zoom,
        "max_zoom": max_zoom,
        "tile_size": TILE_SIZE,
        "colors": {
            "shade": _hex(SHADE_COLOR),
            "canopy": _hex(CANOPY_COLOR),
            "buildings": _hex(BUILDINGS_COLOR),
            "relief": _hex(RELIEF_COLORS[RELIEF_TONES[-1]]),
            "outline": _hex(OUTLINE_COLOR),
            "cadastre": _hex(CADASTRE_COLOR),
            # Legacy keys for schema-2 clients: building/other equal the
            # unified shade color; shade_vegetation is the color of the file
            # their vegetation toggle now points at (the static canopy).
            "shade_building": _hex(SHADE_COLORS[STATE_SHADE_BUILDING]),
            "shade_vegetation": _hex(CANOPY_COLOR),
            "shade_other": _hex(SHADE_COLORS[STATE_SHADE_OTHER]),
            "alpha": round(OVERLAY_ALPHA / 255.0, 2),
        },
        "canopy_url": canopy_url,
        "buildings_url": buildings_url,
        # Additive like the two above, and the reason the client can prefer the
        # relief without asking anything: a city rendered before this existed
        # simply does not offer the key, and the flat footprint stays the
        # answer for it.
        "relief_url": relief_url,
        # The vector layers, present exactly when their file is -- same promise
        # as basemap_url. A city rendered before these existed simply does not
        # offer the keys and the viewer keeps drawing the raster footprint.
        **(
            {"outlines_url": f"{OUTLINES_FILENAME}?v={version}"}
            if (tiles_dir / OUTLINES_FILENAME).exists()
            else {}
        ),
        **cadastre_entries,
        # Additive, and absent for a city without an area. bounds_wgs84 is the
        # rectangle the rasters cover; this is the part of it that was actually
        # computed, which is what a client should veil.
        **(
            {"coverage": wgs84_geometry(read_area(Path(config.area), config.crs))}
            if config.area is not None
            else {}
        ),
        "ladder": declination_ladder(),
        **(_cause_manifest_entries(config) if by_cause else {}),
        # Present exactly when the file is. The key is a promise the client
        # believes: given it, the viewer declares a PMTiles source and, when
        # that source 404s, draws black rather than falling back to OSM. Written
        # unconditionally, it turned a missing basemap into an unreadable map
        # instead of a plainer one.
        **({"basemap_url": BASEMAP_FILENAME} if (tiles_dir / BASEMAP_FILENAME).exists() else {}),
        "instants": entries,
        "generated_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        # Additive, and always present: a client painting these tiles has no
        # other way to learn what the colours assume. Sibling of attribution
        # because it is the same kind of obligation -- what has to travel with
        # the picture for it to be honest.
        "model_caveats": [LEAF_HABIT_CAVEAT if by_cause else OPAQUE_CANOPY_CAVEAT],
        # The cadastre's credit joins the artifact's own: it is a condition of
        # using the layer, not a courtesy, and the viewer reads this list.
        "attribution": [*metadata.attribution, *extra_attribution],
    }
    (tiles_dir / MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    # Only after the manifest: an archive of the shade that no instant of it
    # names is dead weight, and `publish` would upload it all the same. A city
    # rendered by causes over its schema-2 render left 172 of them behind in
    # Barcelona, 13 GiB for the fibre to carry for nothing (fase 14, step 10).
    named = {name for item, _, _ in rendered for _, name in item.urls}
    orphans = [path for path in tiles_dir.glob("shade-*.pmtiles") if path.name not in named]
    if orphans:
        freed = sum(path.stat().st_size for path in orphans)
        for path in orphans:
            path.unlink()
        echo(
            f"removed {len(orphans)} shade archives no instant of this manifest names "
            f"({format_bytes(freed)})"
        )
    elapsed = time.monotonic() - build_start
    echo(
        f"tiles done in {format_duration(elapsed)} "
        f"({len(ordered)} instants, "
        f"{(1 if by_cause else 2) * len(ordered) + len(STATIC_FILENAMES)} pmtiles, "
        f"{format_bytes(total_bytes)}, {total_written} tiles written, "
        f"{total_skipped} skipped" + (f", {len(reused)} units reused" if reused else "") + ")"
    )
    if peak_rss_b:
        # The self-check that keeps TILES_STRIP_BYTES_PER_PIXEL honest: what a worker
        # really touched, beside what the budget assumed for it. A peak above
        # the model is the number to put in budget.py next; a peak far below it
        # is workers left on the table.
        echo(
            f"peak worker RSS {format_bytes(peak_rss_b)} against "
            f"{format_bytes(per_worker)} modelled ({100.0 * peak_rss_b / per_worker:.0f}%)"
        )
    emit(
        events,
        "tiles",
        "finished",
        instants=len(ordered),
        units=len(pending),
        reused=len(reused),
        bytes=total_bytes,
        elapsed_s=round(elapsed, 1),
        directory=str(tiles_dir),
        peak_rss_b=peak_rss_b or None,
        modelled_rss_b=per_worker,
    )
    return tiles_dir


def _cause_manifest_entries(config: CityConfig) -> dict[str, object]:
    """What a schema-3 client needs to colour the sets by causes.

    The class tables say what every palette index means, so the client does
    not have to know the bit layout; the calendar says when the deciduous
    trees have leaves. A city with no inventory has no deciduous tree and no
    calendar to declare: the key is left out and the client treats every date
    as leafy, which changes nothing there.
    """
    trees = {
        TREES_NONE: "none",
        TREES_ALWAYS: "always",
        TREES_LEAFY: "with_leaves",
        TREES_LEAFLESS: "without_leaves",
    }
    entries: dict[str, object] = {
        "cast_classes": [
            *(
                {
                    "index": index,
                    "skyline": bool(index & CAST_SKYLINE),
                    "trees": trees[index >> 1],
                }
                for index in range(8)
            ),
            {"index": CAST_OUTSIDE, "skyline": False, "trees": "none", "outside": True},
        ],
        "canopy_classes": [
            {"index": CANOPY_CLASS_NONE, "crown": None},
            {"index": CANOPY_CLASS_EVERGREEN, "crown": "evergreen"},
            {"index": CANOPY_CLASS_DECIDUOUS, "crown": "deciduous"},
            {"index": CANOPY_CLASS_OUTSIDE, "crown": None, "outside": True},
        ],
    }
    if config.leaf_habit is not None:
        calendar = config.leaf_habit.calendar
        entries["leaf_calendar"] = {"leaf_on": calendar.leaf_on, "leaf_off": calendar.leaf_off}
    return entries


def _hex(color: tuple[int, int, int, int]) -> str:
    red, green, blue, _alpha = color
    return f"#{red:02x}{green:02x}{blue:02x}"
