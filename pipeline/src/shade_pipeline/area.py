"""Plan a city's computation area before spending hours building it.

A city's ``bbox`` is a rectangle, and a rectangle that covers a city covers a
lot of what is not the city. Declaring an ``area`` polygon keeps the same
raster georeference and marks which pixels are worth sweeping, so the cost
follows the shape of the town instead of the shape of its bounding box.

Drawing the polygon is somebody else's job: geojson.io and QGIS already do it
well and for free. What this module does is the arithmetic nobody wants to do
by hand -- project it, snap the bbox to whole pixels, count the sweep tiles it
saves, price it in minutes and memory, and say which PNOA tiles are still
missing from the cache -- so the choice of area is made against numbers rather
than against a hunch.

Coordinates arrive in EPSG:4326 (RFC 7946 says GeoJSON is lon/lat degrees, and
that is what a drawing tool exports). They are projected into the city CRS
immediately: areas, distances and pixel counts in degrees are meaningless.
See ``shade-docs: learning/geojson.md`` and ``learning/crs.md``.
"""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import rasterio.features
import shapely
import shapely.ops
from pyproj import CRS, Transformer
from pyproj.aoi import AreaOfInterest
from pyproj.database import query_utm_crs_info
from pyproj.exceptions import CRSError
from shapely.geometry import mapping, shape
from shapely.geometry.base import BaseGeometry

from shade_core.config import Bbox, CityConfig
from shade_pipeline.budget import (
    available_bytes,
    estimate_sweep_worker_bytes,
    estimate_tiles_worker_bytes,
    workers_that_fit,
)
from shade_pipeline.cnig import TILE_KM, expected_tiles, parse_tile_name
from shade_pipeline.grid import buffer_pixels, grid_shape, transform_from_bbox
from shade_pipeline.horizon import tile_jobs
from shade_pipeline.progress import format_bytes, format_duration

WGS84: Final = "EPSG:4326"
DEFAULT_TILE_SIZES: Final = (128, 256, 512)

SWEEP_PX_PER_CORE_S: Final = 27340.0
"""Inner pixels one core sweeps per second, at the reference configuration.

Measured on ``montilla-test`` (1489 x 860 px, 64 sectors, 500 m radius,
1 m/px, ``--tile-size 256``, 24 tiles): **57.5 s serial**, so 27,340 px/s.
Cost per pixel is proportional to sectors times samples per sector, which is
what the ``REFERENCE_*`` constants below normalise against.

**This number belongs to a machine**, named in :data:`SWEEP_REFERENCE` and
printed with every estimate. The previous value, 1,340 px/s, was the old
laptop *before* the fase 13 kernel (ADR-026/027, 8.4x), and on 2026-09-04 it
priced a 94 s sweep at 47m 30s. Measured by ``bench/bench_sweep_rate.py``,
which is how to recalibrate it on the next machine.
"""
SWEEP_REFERENCE: Final = "Ryzen 9 9955HX3D under WSL2, 12 cores / 24 threads, 2026-09-04"
"""Where :data:`SWEEP_PX_PER_CORE_S` and the parallel terms were measured."""

PARALLEL_PENALTY: Final = 0.04
"""Amdahl-style term over the physical cores: x2.84 on 3, x5.49 on 6, x8.33 on 12.

Sweep workers share memory bandwidth, so twelve of them are not twelve times
one. The fit is exact at 12 and a little pessimistic at 3 and 6, which is the
right side to be wrong on for a number a person plans an afternoon around.
"""
REFERENCE_CORES: Final = 12
"""Physical cores of the reference machine; workers past it are hyperthreads."""
SMT_WORTH: Final = 0.25
"""What a worker beyond :data:`REFERENCE_CORES` is worth, in cores.

Measured: 24 workers on 12 cores give x9.52 against x8.33 for 12, so the second
thread of a core adds about a quarter of a core to this kernel. Cheap to use,
not worth planning around.
"""
TILE_SIZE_FACTOR: Final = {128: 1.29, 256: 1.0, 512: 0.96}
"""Seconds per swept pixel relative to tile 256, serial, same machine and kernel.

128 pays for its pad: every tile reads 500 px around itself, and at 128 that is
seventy-eight times the tile's own area. 512 is *faster* per pixel by 4%; the
"512 runs about 12% slower" this used to quote in prose was the old kernel's
cache behaviour. What still favours 256 is not the kernel: more tiles balance
better across workers and skip more of the area's outside (ADR-020).
"""
REFERENCE_SECTORS: Final = 64
REFERENCE_SAMPLES: Final = 500.0
"""``max_distance_m / resolution_m`` of the timed build: samples per sector."""

ARTIFACT_BYTES_PER_COVERED_PIXEL: Final = 230
"""Compressed size of a finished artifact directory, per covered pixel.

Cordoba's 56 Mpx build writes about 8.6 GB of COGs, nearly all of it the three
horizon cubes. Per *covered* pixel, not per swept one: a tile the area only
grazes is swept whole but written masked, and a masked pixel is a run of zeros
that compresses to nothing. Checked against a masked montilla-test build (517k
covered px, 71.4 MiB written): 7% high, which is the direction a plan wants.

Half as much again for fase 14 (ADR-034): the two cubes of tree columns
compress no better than the full one did, because a tree 400 m away still
raises every sector a little, and the full one is gone. ``barcelona-test``
went from 104.4 to 155.1 MiB (x1.49) for its 1 Mpx; the blocker classes of
the vegetation-free horizon halve (5.4 -> 2.8 MiB). A city with no inventory
has no deciduous cube, so this errs high there.
"""


def sweep_cube_count(config: CityConfig) -> int:
    """How many horizon cubes a build of this city sweeps into scratch.

    The vegetation-free horizon and its blocker classes; the evergreen tree
    columns for every city (a city with no inventory is all evergreen); and
    the deciduous ones when the city declares a leaf habit inventory, which is
    a guess before the build: the sweep skips that cube if no cell turns out
    deciduous. The full horizon is no longer swept (ADR-034): it is the
    maximum of the other three.
    """
    return 3 + (1 if config.leaf_habit is not None else 0)


class AreaError(ValueError):
    """The drawn geometry cannot serve as a computation area; the message says why."""


@dataclass(frozen=True)
class DrawnArea:
    """One polygon, in the city's CRS and in WGS84, plus how it arrived."""

    projected: BaseGeometry
    wgs84: BaseGeometry
    features: int
    repaired: bool

    @property
    def area_km2(self) -> float:
        return float(self.projected.area) / 1e6


@dataclass(frozen=True)
class TileSaving:
    """What one sweep tile size costs against a given area."""

    tile_size: int
    total: int
    swept: int
    total_px: int
    swept_px: int

    @property
    def skipped(self) -> int:
        return self.total - self.swept

    @property
    def saved(self) -> float:
        """Fraction of the grid's pixels the sweep never visits."""
        return 1.0 - (self.swept_px / self.total_px) if self.total_px else 0.0


@dataclass(frozen=True)
class LidarNeed:
    """PNOA tiles the padded bbox needs, and which are already downloaded."""

    tile_km: int
    needed: int
    cached: int
    missing: tuple[str, ...]


@dataclass(frozen=True)
class AreaPlan:
    """Everything the report prints: no formatting, no I/O."""

    city_id: str
    source: Path
    area: DrawnArea
    bbox: Bbox
    previous_bbox: Bbox
    rows: int
    cols: int
    covered_px: int
    savings: tuple[TileSaving, ...]
    tile_size: int
    workers: int
    sweep_worker_bytes: int
    sweep_workers_fit: int | None
    tiles_worker_bytes: int
    tiles_workers_fit: int | None
    scratch_bytes: int
    scratch_cubes: int
    lidar: LidarNeed
    cache_dir: Path
    area_path: Path
    config_path: Path

    @property
    def box_km2(self) -> float:
        min_x, min_y, max_x, max_y = self.bbox
        return (max_x - min_x) * (max_y - min_y) / 1e6

    @property
    def chosen(self) -> TileSaving:
        """The saving at ``tile_size``, which is the one the estimates use."""
        for saving in self.savings:
            if saving.tile_size == self.tile_size:
                return saving
        raise AssertionError("the chosen tile size is always among the savings")


def _iter_geometries(raw: object, source: Path) -> list[dict[str, Any]]:
    """Every geometry in a GeoJSON document, whatever wrapper it came in."""
    if not isinstance(raw, dict):
        raise AreaError(f"{source}: the top level of a GeoJSON document is an object")
    kind = raw.get("type")
    if kind == "FeatureCollection":
        features = raw.get("features")
        if not isinstance(features, list):
            raise AreaError(f"{source}: FeatureCollection without a features array")
        return [
            feature["geometry"]
            for feature in features
            if isinstance(feature, dict) and isinstance(feature.get("geometry"), dict)
        ]
    if kind == "Feature":
        geometry = raw.get("geometry")
        return [geometry] if isinstance(geometry, dict) else []
    if kind is None:
        raise AreaError(f"{source}: no 'type' field; this is not GeoJSON")
    return [raw]


def _reject_projected(geometry: BaseGeometry, source: Path) -> None:
    """Refuse meters wearing the clothes of degrees.

    A polygon exported in UTM has eastings in the hundreds of thousands. Read
    as lon/lat it silently lands off the planet and every later number is
    nonsense, so the check happens at the door.
    """
    min_x, min_y, max_x, max_y = geometry.bounds
    if abs(min_x) > 180 or abs(max_x) > 180 or abs(min_y) > 90 or abs(max_y) > 90:
        raise AreaError(
            f"{source}: coordinates {geometry.bounds} are outside lon/lat range; "
            "GeoJSON is EPSG:4326 by RFC 7946 -- pass --geojson-crs if the file "
            "really is projected"
        )


def _reproject(geometry: BaseGeometry, source_crs: str, target_crs: str) -> BaseGeometry:
    if source_crs == target_crs:
        return geometry
    transformer = Transformer.from_crs(source_crs, target_crs, always_xy=True)
    return shapely.transform(
        geometry,
        lambda coords: np.stack(transformer.transform(coords[:, 0], coords[:, 1]), axis=1),
    )


def read_area(path: Path, city_crs: str, *, source_crs: str = WGS84) -> DrawnArea:
    """Load a drawn area and hand it back in both CRSs.

    Several features are merged: drawing tools happily produce one polygon per
    click, and the union is what the build will mask with.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise AreaError(f"{path}: cannot be read ({exc})") from exc
    except json.JSONDecodeError as exc:
        raise AreaError(f"{path}: not valid JSON ({exc})") from exc

    parts = [shape(geometry) for geometry in _iter_geometries(raw, path)]
    if not parts:
        raise AreaError(f"{path}: no geometry inside")
    merged = shapely.union_all(parts)
    repaired = not merged.is_valid
    if repaired:
        # Self-intersections are what a hand-drawn ring produces when the last
        # vertex crosses the first; make_valid keeps the intent and the
        # predicates below stay meaningful.
        merged = shapely.make_valid(merged)
    if merged.is_empty or merged.area <= 0:
        raise AreaError(f"{path}: the geometry encloses no area (a point or a line is not an area)")
    if source_crs == WGS84:
        _reject_projected(merged, path)
    return DrawnArea(
        projected=_reproject(merged, source_crs, city_crs),
        wgs84=_reproject(merged, source_crs, WGS84),
        features=len(parts),
        repaired=repaired,
    )


def snap_bbox(bounds: Bbox, resolution_m: float) -> Bbox:
    """The smallest bbox on the pixel lattice that still contains ``bounds``.

    Snapping to absolute multiples of the resolution (not just to a whole
    number of pixels from an arbitrary origin) means two cities, or two
    successive areas of the same city, land on the same lattice and their
    pixels can be compared without resampling.
    """
    min_x, min_y, max_x, max_y = bounds
    return (
        math.floor(min_x / resolution_m) * resolution_m,
        math.floor(min_y / resolution_m) * resolution_m,
        math.ceil(max_x / resolution_m) * resolution_m,
        math.ceil(max_y / resolution_m) * resolution_m,
    )


def tile_saving(
    geometry: BaseGeometry, bbox: Bbox, resolution_m: float, tile_size: int
) -> TileSaving:
    """How many sweep tiles the area lets the build skip at this tile size.

    The build skips a tile with no covered pixel, and coverage is rasterized
    with ``all_touched``, so "has a covered pixel" is exactly "the polygon
    touches the tile" -- the geometric test used here.

    The saving is quantized by the tile: an area that leaves a sliver in a
    tile pays for the whole tile. That is why the report prices several sizes
    instead of assuming one.
    """
    rows, cols = grid_shape(bbox, resolution_m)
    min_x, _, _, max_y = bbox
    jobs = np.asarray(tile_jobs((0, rows, 0, cols), tile_size), dtype=np.int64)
    t0, t1, u0, u1 = jobs.T
    boxes = shapely.box(
        min_x + u0 * resolution_m,
        max_y - t1 * resolution_m,
        min_x + u1 * resolution_m,
        max_y - t0 * resolution_m,
    )
    shapely.prepare(geometry)
    hits = shapely.intersects(geometry, boxes)
    pixels = (t1 - t0) * (u1 - u0)
    return TileSaving(
        tile_size=tile_size,
        total=len(jobs),
        swept=int(hits.sum()),
        total_px=int(pixels.sum()),
        swept_px=int(pixels[hits].sum()),
    )


def coverage_mask(geometry: BaseGeometry, bbox: Bbox, resolution_m: float) -> npt.NDArray[np.bool_]:
    """Burn the area onto the city grid: True where the build has data.

    ``all_touched`` on purpose. Rasterizing a polygon is always an
    approximation -- the drawn edge is a straight line, the burnt one a
    staircase of whole pixels -- so the only choice is which way to err.
    Erring outward keeps a street the user drew inside the area, and costs
    nothing: those pixels get swept anyway as part of their tile. Erring
    inward would silently drop them. See
    ``shade-docs: learning/rasterizacion-de-poligonos.md``.
    """
    rows, cols = grid_shape(bbox, resolution_m)
    burnt: npt.NDArray[np.uint8] = rasterio.features.rasterize(
        [(geometry, 1)],
        out_shape=(rows, cols),
        transform=transform_from_bbox(bbox, resolution_m),
        all_touched=True,
        dtype="uint8",
    )
    return burnt.astype(bool)


def sweep_seconds(
    swept_px: int,
    sectors: int,
    max_distance_m: float,
    resolution_m: float,
    workers: int,
    tile_size: int = 256,
) -> float:
    """Estimated sweep time, normalized off the measured reference build.

    Cost per pixel is proportional to sectors (one pass each) times samples per
    sector (``max_distance / resolution``), so a city with a different radius
    or resolution scales off the same measurement; the tile size scales it by
    :data:`TILE_SIZE_FACTOR`. Workers past the reference machine's cores count
    as :data:`SMT_WORTH` of a core each, and a pool can never be faster than
    the number of tiles allows: six tiles on twelve workers is six workers.

    Checked against the one real sweep of the day it was fitted: Montilla, 314
    tiles of 256 on 12 workers, 94 s measured against 90 s estimated.
    """
    per_pixel = (
        (sectors / REFERENCE_SECTORS)
        * ((max_distance_m / resolution_m) / REFERENCE_SAMPLES)
        * TILE_SIZE_FACTOR.get(tile_size, 1.0)
    )
    tiles = max(1, math.ceil(swept_px / (tile_size * tile_size)))
    rounds = math.ceil(tiles / workers)
    busy = min(float(workers), tiles / rounds)
    effective = min(busy, REFERENCE_CORES) + SMT_WORTH * max(0.0, busy - REFERENCE_CORES)
    speedup = effective / (1.0 + PARALLEL_PENALTY * (effective - 1))
    return swept_px * per_pixel / (SWEEP_PX_PER_CORE_S * speedup)


def lidar_needs(bbox: Bbox, buffer_m: float, tile_km: int, cache_dir: Path) -> LidarNeed:
    """PNOA tiles the padded bbox needs, and which are already in the cache.

    Names the missing ones with the same ``PNOA-*-<e>-<n>-*.laz`` pattern the
    downloader's own error uses, so a hand download is a copy and paste.
    """
    expected = expected_tiles(bbox, buffer_m, tile_km)
    cached: set[tuple[int, int]] = set()
    if cache_dir.is_dir():
        tiles = [
            *cache_dir.glob("*.laz", case_sensitive=False),
            *cache_dir.glob("*.las", case_sensitive=False),
        ]
        for path in tiles:
            key = parse_tile_name(path.name)
            if key is not None and key in expected:
                cached.add(key)
    return LidarNeed(
        tile_km=tile_km,
        needed=len(expected),
        cached=len(cached),
        missing=tuple(f"PNOA-*-{east}-{north}-*.laz" for east, north in sorted(expected - cached)),
    )


def plan_area(
    config: CityConfig,
    area: DrawnArea,
    source: Path,
    *,
    tile_size: int,
    workers: int,
    cache_dir: Path,
    area_path: Path,
    config_path: Path,
    tile_sizes: tuple[int, ...] = DEFAULT_TILE_SIZES,
) -> AreaPlan:
    """Every number the report needs, computed once."""
    resolution = config.resolution_m
    bbox = snap_bbox(area.projected.bounds, resolution)
    rows, cols = grid_shape(bbox, resolution)
    sizes = tuple(sorted({*tile_sizes, tile_size}))
    savings = tuple(tile_saving(area.projected, bbox, resolution, size) for size in sizes)
    # The same burn the build will do, so the pixel count in the report is the
    # one that ends up in metadata.json rather than an approximation of it.
    covered_px = int(coverage_mask(area.projected, bbox, resolution).sum())
    pad = buffer_pixels(config.horizon_max_distance_m, resolution)
    cubes = sweep_cube_count(config)
    sweep_bytes = estimate_sweep_worker_bytes(
        config.horizon_sectors, tile_size, pad, habit_cubes=cubes - 2, full=False
    )
    tiles_bytes = estimate_tiles_worker_bytes(rows, cols)
    return AreaPlan(
        city_id=config.id,
        source=source,
        area=area,
        bbox=bbox,
        previous_bbox=config.bbox,
        rows=rows,
        cols=cols,
        covered_px=covered_px,
        savings=savings,
        tile_size=tile_size,
        workers=workers,
        sweep_worker_bytes=sweep_bytes,
        sweep_workers_fit=workers_that_fit(sweep_bytes),
        tiles_worker_bytes=tiles_bytes,
        tiles_workers_fit=workers_that_fit(tiles_bytes),
        scratch_bytes=cubes * config.horizon_sectors * rows * cols,
        scratch_cubes=cubes,
        lidar=lidar_needs(
            bbox,
            pad * resolution,
            TILE_KM.get(config.sources.get("pnoa_series", "LIDA3"), 1),
            cache_dir,
        ),
        cache_dir=cache_dir,
        area_path=area_path,
        config_path=config_path,
    )


def _fits(count: int | None) -> str:
    if count is None:
        return "this machine does not say how much memory is available"
    available = available_bytes()
    room = f" in {available / 2**30:.1f} GiB" if available is not None else ""
    if count == 0:
        # The answer a planner has to act on: this phase cannot run here at
        # all, not even serially. Reporting it as "1 fits" would send the
        # build straight into the OOM killer hours later.
        return f"NOT EVEN ONE FITS{room} -- this phase cannot run on this machine"
    return f"up to {count} workers fit{room}"


def format_plan(plan: AreaPlan, config: CityConfig) -> str:
    """The human report; every estimate says so."""
    area = plan.area
    lines = [
        f"{plan.city_id}: area from {plan.source}",
        f"  {area.features} feature(s), {area.area_km2:.2f} km2 in {config.crs}"
        + (" (self-intersecting; repaired)" if area.repaired else ""),
        "",
        "bbox snapped to whole pixels",
        f"  {bbox_literal(plan.bbox)}",
        f"  {plan.cols} x {plan.rows} px at {config.resolution_m:g} m "
        f"({plan.rows * plan.cols / 1e6:.1f} Mpx), box {plan.box_km2:.2f} km2",
        f"  {plan.covered_px:,} px inside the area, "
        f"{100.0 * plan.covered_px / (plan.rows * plan.cols):.0f}% of the box",
    ]
    if plan.bbox != plan.previous_bbox:
        lines.append(f"  note: {plan.config_path} still says {bbox_literal(plan.previous_bbox)}")

    lines += [
        "",
        f"sweep (estimates; rate measured on {SWEEP_REFERENCE})",
    ]
    for saving in plan.savings:
        serial = sweep_seconds(
            saving.swept_px,
            config.horizon_sectors,
            config.horizon_max_distance_m,
            config.resolution_m,
            1,
            saving.tile_size,
        )
        parallel = sweep_seconds(
            saving.swept_px,
            config.horizon_sectors,
            config.horizon_max_distance_m,
            config.resolution_m,
            plan.workers,
            saving.tile_size,
        )
        marker = " <-" if saving.tile_size == plan.tile_size else ""
        lines.append(
            f"  tile {saving.tile_size:>3}: {saving.swept} of {saving.total} tiles swept, "
            f"{100.0 * saving.saved:.0f}% of the pixels skipped, "
            f"{format_duration(serial)} serial, "
            f"{format_duration(parallel)} on {plan.workers} workers{marker}"
        )
    lines.append(
        "  (per pixel, 512 is 4% faster than 256 and 128 is 29% slower; "
        "workers past 12 are hyperthreads and count a quarter each)"
    )
    lines.append(
        f"  memory at tile {plan.tile_size}: {format_bytes(plan.sweep_worker_bytes)} per worker, "
        f"{_fits(plan.sweep_workers_fit)}"
    )

    lines += [
        "",
        "tiles",
        f"  {format_bytes(plan.tiles_worker_bytes)} per worker, {_fits(plan.tiles_workers_fit)}",
        "",
        "disk",
        f"  scratch {format_bytes(plan.scratch_bytes)} "
        f"({plan.scratch_cubes} cubes of {config.horizon_sectors} x {plan.rows} x {plan.cols})",
        f"  artifacts about "
        f"{format_bytes(ARTIFACT_BYTES_PER_COVERED_PIXEL * plan.covered_px)} (estimate)",
        "",
        f"lidar ({config.sources.get('pnoa_series', 'LIDA3')}, {plan.lidar.tile_km} km tiles)",
        f"  {plan.lidar.needed} tiles cover the padded bbox, "
        f"{plan.lidar.cached} already under {plan.cache_dir}",
    ]
    if plan.lidar.missing:
        lines.append(f"  missing: {', '.join(plan.lidar.missing)}")

    lines += [
        "",
        f"{plan.config_path}",
        f"  bbox: {bbox_literal(plan.bbox)}",
        f"  area: {plan.area_path}",
        f"  applying this invalidates any artifacts already built for {plan.city_id}",
    ]
    return "\n".join(lines)


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def bbox_literal(bbox: Bbox) -> str:
    """A bbox as the YAML flow sequence the city files already use."""
    return "[" + ", ".join(_number(value) for value in bbox) + "]"


def _rounded(value: object) -> object:
    """Round every coordinate to 6 decimals: ~0.1 m of longitude, plenty."""
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, (list, tuple)):
        return [_rounded(item) for item in value]
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    return value


def wgs84_geometry(area: DrawnArea) -> object:
    """The area as a GeoJSON geometry in lon/lat, rounded for transport.

    Six decimals is ~0.1 m of longitude: far finer than an area drawn by hand
    over a basemap, and it keeps the manifest the web client downloads small.
    """
    return _rounded(mapping(area.wgs84))


def area_geojson(area: DrawnArea, city_id: str) -> str:
    """The normalized area as a one-feature FeatureCollection in EPSG:4326.

    Whatever came in -- several features, a bare geometry, a projected file --
    goes out as one polygon in the CRS the rest of the pipeline assumes.
    """
    feature = {
        "type": "Feature",
        "properties": {"city": city_id},
        "geometry": wgs84_geometry(area),
    }
    return json.dumps({"type": "FeatureCollection", "features": [feature]}, indent=2) + "\n"


_BBOX_LINE = re.compile(r"^bbox:\s*\[[^\]]*\](.*)$")
_AREA_LINE = re.compile(r"^area:\s*(\S*)(.*)$")


def _easting_first(code: str) -> bool:
    """Whether a projected CRS orders its axes (x, y) and not (y, x).

    The EPSG database offers both, and returns the transposed one first: asking
    for UTM zone 30N over Spain gives ``EPSG:3042`` -- ``ETRS89 / UTM zone 30N
    (N-E)``, northing first -- before ``EPSG:25830``. They are the same
    projection with the axes swapped, so writing the first into a city file
    would put a bbox of ``[x, y, x, y]`` into a CRS that reads it as
    ``[y, x, y, x]``. Detected by asking the axis, not by matching the ``(N-E)``
    suffix, which is not guaranteed to be there.
    """
    try:
        axes = CRS.from_epsg(int(code)).axis_info
    except CRSError, ValueError:
        return False
    return bool(axes) and axes[0].direction.lower() == "east"


def utm_crs(lat: float, lon: float, datum: str = "ETRS89") -> tuple[str, str]:
    """The projected CRS a point belongs in, as ``("EPSG:25830", "UTM zone 30N")``.

    The most consequential field of a city file and the easiest to get wrong by
    hand: ``bbox`` is expressed in it, in meters. Pick the neighbouring zone and
    every distance is quietly stretched; pick the transposed variant and every
    coordinate is swapped. See ``shade-docs: learning/crs.md``.
    """
    margin = 0.01
    interest = AreaOfInterest(lon - margin, lat - margin, lon + margin, lat + margin)
    found = query_utm_crs_info(datum_name=datum, area_of_interest=interest)
    if not found:
        # Outside the datum's area of use (ETRS89 is Europe): fall back to the
        # global one rather than refusing, and report which was used.
        found = query_utm_crs_info(datum_name="WGS 84", area_of_interest=interest)
    usable = [candidate for candidate in found if _easting_first(candidate.code)]
    if not usable:
        raise AreaError(f"no easting-first UTM zone covers {lat}, {lon}")
    best = usable[0]
    return f"EPSG:{best.code}", best.name


def check_area_of_use(drawn: DrawnArea, crs: str) -> None:
    """Refuse a polygon that falls outside the CRS it is about to be measured in.

    Every projected CRS declares the region it is valid over, and projecting
    outside it does not fail -- it returns numbers. A polygon over Cordoba
    projected into UTM zone 31N comes back with an easting of -185,284, which is
    not merely wrong but impossible: UTM eastings carry a 500 km false origin
    precisely so they never go negative.

    Nothing downstream can catch this. The bbox is self-consistent, the rasters
    are the right shape, and the first complaint arrives hours later from the
    LiDAR download, about tiles that do not exist. So it is caught at the door,
    on both paths that can set a CRS: the console's new-city screen and the
    preflight of every chain run.
    """
    try:
        area = CRS.from_user_input(crs).area_of_use
    except CRSError as error:
        raise AreaError(f"{crs} is not a CRS this system knows: {error}") from error
    if area is None:
        return
    west, south, east, north = area.bounds
    min_lon, min_lat, max_lon, max_lat = drawn.wgs84.bounds
    if west <= min_lon and max_lon <= east and south <= min_lat and max_lat <= north:
        return
    centre_lon = (min_lon + max_lon) / 2.0
    centre_lat = (min_lat + max_lat) / 2.0
    try:
        suggestion, name = utm_crs(centre_lat, centre_lon)
        advice = f"; that area belongs in {suggestion} ({name})"
    except AreaError:
        advice = ""
    raise AreaError(
        f"the area sits at lon {min_lon:.3f}..{max_lon:.3f}, lat {min_lat:.3f}..{max_lat:.3f}, "
        f"outside what {crs} is defined for (lon {west}..{east}, lat {south}..{north}){advice}"
    )


def plan_city(
    config: CityConfig,
    *,
    tile_size: int = 512,
    workers: int = 1,
    cache_dir: Path | None = None,
    config_path: Path | None = None,
) -> AreaPlan:
    """Price a city exactly as it is configured, polygon or no polygon.

    ``plan_area`` needs a drawn area because that is what the ``area`` command
    is for. A city that declares none computes its whole bbox, so the honest
    equivalent is the box itself: same arithmetic, coverage of 100%, one code
    path. This is the single cost model -- the console's live panel and the
    chain's preflight both read it, so they cannot disagree.
    """
    if config.area is not None:
        drawn = read_area(Path(config.area), config.crs)
        # Here rather than only at registration: a city file can also be
        # hand-edited, and this is the last cheap moment to notice.
        check_area_of_use(drawn, config.crs)
        source = Path(config.area)
    else:
        box = shapely.box(*config.bbox)
        to_wgs84 = Transformer.from_crs(config.crs, WGS84, always_xy=True)
        drawn = DrawnArea(
            projected=box,
            wgs84=shapely.ops.transform(to_wgs84.transform, box),
            features=1,
            repaired=False,
        )
        source = config_path or Path(f"{config.id}.yaml")
    return plan_area(
        config,
        drawn,
        source,
        tile_size=tile_size,
        workers=workers,
        cache_dir=cache_dir if cache_dir is not None else Path("data/lidar") / config.id,
        area_path=Path(config.area) if config.area else Path(f"cities/{config.id}/area.geojson"),
        config_path=config_path or Path(f"cities/{config.id}.yaml"),
    )


def rewrite_config(text: str, bbox: Bbox, area_path: Path) -> str:
    """Set ``bbox`` and ``area`` in a city YAML, touching nothing else.

    Deliberately textual rather than a parse-and-dump round trip: every
    ``cities/*.yaml`` is hand-annotated, and a YAML dumper would silently
    delete every one of those comments. Trailing comments on the two edited
    lines survive too.
    """
    lines = text.split("\n")
    at_bbox = [index for index, line in enumerate(lines) if _BBOX_LINE.match(line)]
    if len(at_bbox) != 1:
        raise AreaError(
            f"expected exactly one top-level 'bbox:' line to rewrite, found {len(at_bbox)}"
        )
    index = at_bbox[0]
    bbox_match = _BBOX_LINE.match(lines[index])
    assert bbox_match is not None
    lines[index] = f"bbox: {bbox_literal(bbox)}{bbox_match.group(1)}"

    at_area = [position for position, line in enumerate(lines) if _AREA_LINE.match(line)]
    if len(at_area) > 1:
        raise AreaError(f"found {len(at_area)} top-level 'area:' lines; expected at most one")
    if at_area:
        area_match = _AREA_LINE.match(lines[at_area[0]])
        assert area_match is not None
        lines[at_area[0]] = f"area: {area_path}{area_match.group(2)}"
    else:
        lines.insert(index + 1, f"area: {area_path}")
    return "\n".join(lines)


__all__ = [
    "AreaError",
    "AreaPlan",
    "DrawnArea",
    "LidarNeed",
    "TileSaving",
    "area_geojson",
    "bbox_literal",
    "check_area_of_use",
    "coverage_mask",
    "format_plan",
    "lidar_needs",
    "plan_area",
    "plan_city",
    "read_area",
    "rewrite_config",
    "snap_bbox",
    "sweep_seconds",
    "tile_saving",
    "utm_crs",
    "wgs84_geometry",
]
