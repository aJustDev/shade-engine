"""Read per-city raster artifacts back into the in-memory engine types.

The pipeline writes six COGs plus a metadata JSON per city version
(``data/cities/<id>/v1/``); this module is the reading side. Two paths:
:func:`load_scene` reads whole arrays (tests, small fixtures) and
:class:`SceneReader` serves point queries through windowed reads with a
bounded block cache (the API path).

Georeference contract (see shade-docs: learning/cog.md and crs.md): artifacts are
north-up rasters with square pixels in the city's projected CRS, transform
``(res, 0, x_min, 0, -res, y_max)`` -- the same (x_min, y_max) origin and
southward rows as :class:`shade_core.horizon.HorizonGrid`. Band k+1 of the
horizon and blocker-class cubes is sector k (azimuth ``k * 360 / sectors``,
0 = North, clockwise). The cubes store uint8-quantized angles; the
dequantization scale travels in their ``angle_max_deg`` tag so the files stay
self-describing.

Two layouts of the horizon, and both readers accept either:

- **by cause** (ADR-034, every build since fase 14): ``horizon_noveg.tif``,
  ``horizon_evergreen.tif``, ``horizon_deciduous.tif`` when there are
  deciduous trees, and ``blocker_class.tif`` with the classes of the
  vegetation-free horizon. There is no ``horizon.tif``: the full skyline is
  the maximum of the other three, and no verdict asks for it. The
  vegetation-free horizon is the georeference anchor and the scene's
  ``horizon``.
- **legacy** (until every city is rebuilt): ``horizon.tif`` with the classes
  of its argmax, and ``horizon_noveg.tif`` when the build was recent enough.
"""

import json
import math
import threading
from collections import OrderedDict
from datetime import date, datetime
from pathlib import Path
from types import TracebackType
from typing import Final

import numpy as np
import numpy.typing as npt
import rasterio
from pydantic import BaseModel
from rasterio.windows import Window

from shade_core.config import Bbox
from shade_core.horizon import HorizonGrid
from shade_core.shade import ShadeScene

DSM_FILENAME: Final = "dsm.tif"
DTM_FILENAME: Final = "dtm.tif"
LANDCOVER_FILENAME: Final = "landcover.tif"
CANOPY_FILENAME: Final = "canopy.tif"
HORIZON_FILENAME: Final = "horizon.tif"
HORIZON_NOVEG_FILENAME: Final = "horizon_noveg.tif"
BLOCKER_CLASS_FILENAME: Final = "blocker_class.tif"
COVERAGE_FILENAME: Final = "coverage.tif"
TREE_INVENTORY_FILENAME: Final = "tree_inventory.tif"
HORIZON_EVERGREEN_FILENAME: Final = "horizon_evergreen.tif"
"""The horizon of the evergreen tree columns alone (fase 14)."""
HORIZON_DECIDUOUS_FILENAME: Final = "horizon_deciduous.tif"
"""The horizon of the deciduous tree columns alone; absent when there are none."""
LEAF_HABIT_FILENAME: Final = "leaf_habit.tif"
"""The :class:`~shade_core.shade.LeafHabit` of every vegetation cell (fase 14)."""
METADATA_FILENAME: Final = "metadata.json"


class HorizonBuildParams(BaseModel):
    """Sweep parameters recorded at build time.

    ``height_datum_m`` is the elevation the sweep subtracted before computing
    in float32. Nothing reads it at runtime -- the cubes are angles -- but
    without it a cube cannot be reproduced, so it travels with the artifact.
    Optional because artifacts built before the datum existed do not carry it.

    ``step_mode`` now only ever says ``"exact"``: [[ADR-028]] withdrew the
    ``geometric`` schedule from the engine. The field stays because metadata is
    the record of what was done, not a mirror of what the current code can do --
    the cities already on disk were built by a version where the mode was a
    choice, and dropping the field would leave them unable to say how they were
    made.
    """

    sectors: int
    max_distance_m: float
    observer_height_m: float
    angle_max_deg: float
    step_mode: str
    tile_size: int
    height_datum_m: float | None = None


class LandcoverBuildParams(BaseModel):
    """How the build decided which cell is a building and which a crown.

    Optional in :class:`BuildMetadata`: artifacts written before the
    classification had knobs simply do not carry it.
    """

    building_margin_m: float
    footprints: str | None = None
    footprint_count: int = 0
    footprint_relabelled: int = 0
    roof_tolerance_m: float | None = None


class DeclutterBuildParams(BaseModel):
    """How much of the DSM the build rewrote before sweeping it.

    Optional in :class:`BuildMetadata`, and its absence is meaningful: an
    artifact without it holds the raw surface the LiDAR recorded, which is
    what every build before ADR-022 shipped.
    """

    linear_px: int
    slab_px: int
    protrusion_m: float
    opening_px: int
    max_base_m: float
    slab_roughness_max_m: float


class CoverageBuildParams(BaseModel):
    """Which pixels of the bbox the build actually computed.

    Optional in :class:`BuildMetadata`: a city with no ``area`` in its config
    computed all of them, which is what its absence means.
    """

    source: str
    covered_px: int
    covered_fraction: float


class TreeInventoryBuildParams(BaseModel):
    """The municipal tree inventory the build audited its canopy against.

    Optional in :class:`BuildMetadata`: a city that publishes no inventory, or
    an artifact built before the audit existed, simply does not carry it.
    """

    source: str
    layers: list[str]
    specimens: int
    dense_radius_m: float
    near_radius_m: float
    corroborated_px: int
    judged_px: int


class LeafHabitBuildParams(BaseModel):
    """Where the leaf habit of the vegetation came from, and how much was guessed.

    Every build since fase 14 carries it: a city without an inventory is all
    evergreen by declaration, and says so here (``source`` None). The
    checksums pin the inputs that live outside git: the inventory CSVs sit in
    ``data/``, and the table is versioned but can be edited by hand.
    """

    source: list[str] | None
    """The inventory files read, or None when the city declares none."""
    source_sha256: dict[str, str] = {}
    table: str | None = None
    table_sha256: str | None = None
    radius_m: float | None = None
    default: str
    trees: int = 0
    """Inventoried trees inside the padded window with a resolved habit."""
    trees_unresolved: int = 0
    cells_by_nearest_tree: int = 0
    cells_by_patch: int = 0
    cells_by_default: int = 0
    cells_evergreen: int = 0
    cells_deciduous: int = 0
    """Vegetation cells of the padded window by rule and by habit."""


class ArtifactInput(BaseModel):
    """One source file that fed the build."""

    name: str
    points: int
    created: date | None = None
    """``creation_date`` from the file's own LAS header. **Not the flight date.**

    Optional because artifacts built before the field existed do not carry it,
    and because a source without a header date is allowed to say so.
    """


class SourceDates(BaseModel):
    """The span of dates the source files declare for themselves.

    **This is not when the LiDAR was flown**, and the difference matters enough
    to be worth a name. It is ``creation_date`` in the LAS header, which the
    provider writes when it generates the file: PNOA's third coverage stamps
    every tile of Montilla, Montalban and Cuesta Blanca with the same
    2024-11-23 (40 tiles, three municipalities), so it is a batch mark and not
    a survey date. A flight does not cover three towns in one day.

    What it is good for is the question people actually ask -- "how old is this
    data" -- answered with a lower bound the artifact can prove, instead of the
    prose in ``sources`` and ``attribution`` that nobody can query. The flight
    year, when it matters, is in the CNIG tile names carried by
    :class:`ArtifactInput` (``PNOA-2024-AND-...``).
    """

    earliest: date
    latest: date


class BuildMetadata(BaseModel):
    """Contents of ``metadata.json``: everything needed to trust an artifact.

    Three of these fields are versions and they answer different questions, so
    they move independently:

    - ``artifact_version`` ("v1") is the *layout*, and it is also a path
      segment: ``data/cities/<id>/v1/``.
    - ``schema_version`` is *this file*: which fields it carries. Additive
      fields do not move it -- a reader that does not know one simply drops it.
    - ``engine_version`` is *the numbers inside the rasters*. Same layout, same
      fields, different values.

    Only the last one tells you whether a city has to be rebuilt, and it is the
    one that used to be missing entirely.
    """

    schema_version: int
    city_id: str
    artifact_version: str
    engine_version: int | None = None
    """Which engine computed the cubes; None means older than the field.

    Optional and additive, like ``source_dates``: the artifacts already on disk
    were written before it existed and have to keep loading. See
    :data:`shade_core.engine.ARTIFACT_ENGINE_VERSION`.
    """
    built_at: datetime
    crs: str
    bbox: Bbox
    resolution_m: float
    horizon: HorizonBuildParams
    landcover_classes: dict[str, int]
    landcover: LandcoverBuildParams | None = None
    declutter: DeclutterBuildParams | None = None
    coverage: CoverageBuildParams | None = None
    tree_inventory: TreeInventoryBuildParams | None = None
    leaf_habit: LeafHabitBuildParams | None = None
    no_blocker_value: int
    software: dict[str, str]
    inputs: list[ArtifactInput]
    source_dates: SourceDates | None = None
    attribution: list[str]


def load_metadata(artifact_dir: str | Path) -> BuildMetadata:
    raw = json.loads((Path(artifact_dir) / METADATA_FILENAME).read_text(encoding="utf-8"))
    return BuildMetadata.model_validate(raw)


def load_horizon(path: str | Path) -> HorizonGrid:
    """Dequantize a horizon cube into a float32 :class:`HorizonGrid`."""
    data, resolution_m, origin, tags = _read_north_up(path)
    angle_max_deg = float(tags["angle_max_deg"])
    angles = data.astype(np.float32) * np.float32(angle_max_deg / 255.0)
    return HorizonGrid(angles_deg=angles, resolution_m=resolution_m, origin=origin)


def horizon_anchor(artifact_dir: str | Path) -> Path:
    """The horizon cube every other raster's georeference is checked against.

    ``horizon.tif`` in the legacy layout, ``horizon_noveg.tif`` in the layout
    by cause, which has no full horizon (see the module docstring).
    """
    directory = Path(artifact_dir)
    full = directory / HORIZON_FILENAME
    return full if full.exists() else directory / HORIZON_NOVEG_FILENAME


def load_coverage(artifact_dir: str | Path) -> npt.NDArray[np.bool_] | None:
    """The computation-area mask, or None when the city computed its whole bbox.

    True where the build has data. Everything downstream needs this to tell an
    uncomputed pixel from a computed one, because the horizon cube cannot: it
    holds zeros for both, and zero reads as an open sky.
    """
    path = Path(artifact_dir) / COVERAGE_FILENAME
    if not path.exists():
        return None
    with rasterio.open(path) as src:
        mask: npt.NDArray[np.bool_] = src.read(1) != 0
    return mask


PACKED_MASK_STRIP_ROWS: Final = 1024
"""Rows read per strip when packing a mask: ~14 MiB of dense bytes for Barcelona."""


def read_packed_mask(src: rasterio.DatasetReader) -> npt.NDArray[np.uint8]:
    """Band 1 of ``src`` as a bit mask (nonzero = True), eight pixels per byte.

    ``np.packbits(..., axis=1)`` packs each row on its own, so the result is
    ``rows x ceil(cols / 8)`` and a row never shares a byte with the next one.
    Inside a byte the first pixel is the most significant bit; the padding of
    the last byte of a row is zeros, out of reach of any valid column. Read by
    strips so the dense band never exists whole.
    """
    rows, cols = int(src.height), int(src.width)
    packed = np.empty((rows, (cols + 7) // 8), dtype=np.uint8)
    for top in range(0, rows, PACKED_MASK_STRIP_ROWS):
        height = min(PACKED_MASK_STRIP_ROWS, rows - top)
        strip = src.read(1, window=Window(0, top, cols, height))
        packed[top : top + height] = np.packbits(strip != 0, axis=1)
    return packed


def packed_mask_at(packed: npt.NDArray[np.uint8], row: int, col: int) -> bool:
    """Whether pixel (row, col) is set in a mask packed by :func:`read_packed_mask`.

    Column ``col`` lives in byte ``col >> 3`` (col // 8) of its row, at bit
    ``7 - (col & 7)`` counting from the least significant: packbits puts the
    first pixel of each byte in the most significant bit.
    """
    return bool((int(packed[row, col >> 3]) >> (7 - (col & 7))) & 1)


def load_scene(artifact_dir: str | Path) -> ShadeScene:
    """Everything the engine needs to answer queries about one city version.

    The canopy mask is its own artifact (``canopy.tif``): vegetation pixels
    tall enough to stand under, per the pipeline's height threshold and
    speckle sieve (params recorded as COG tags; see shade_pipeline.canopy).

    Either layout (see the module docstring). In the legacy one,
    ``horizon_noveg.tif`` is optional: artifacts built before it existed load
    fine and simply never report :attr:`ShadeType.BOTH`. In the layout by
    cause the scene's ``horizon`` *is* the vegetation-free grid, the same
    object as ``horizon_noveg``.
    """
    directory = Path(artifact_dir)
    metadata = load_metadata(directory)
    anchor = horizon_anchor(directory)
    horizon = load_horizon(anchor)
    georef = (horizon.resolution_m, horizon.origin)

    landcover = _read_single_band(directory / LANDCOVER_FILENAME, georef).astype(np.uint8)
    dsm = _read_single_band(directory / DSM_FILENAME, georef).astype(np.float64)
    dtm = _read_single_band(directory / DTM_FILENAME, georef).astype(np.float64)
    sector_classes, _, _, _ = _read_north_up(directory / BLOCKER_CLASS_FILENAME, georef)
    canopy: npt.NDArray[np.bool_] = _read_single_band(_canopy_path(directory), georef) != 0
    horizon_noveg = None
    noveg_path = directory / HORIZON_NOVEG_FILENAME
    if anchor == noveg_path:
        horizon_noveg = horizon
    elif noveg_path.exists():
        horizon_noveg = load_horizon(noveg_path)
        if (horizon_noveg.resolution_m, horizon_noveg.origin) != georef:
            raise ValueError(
                f"{noveg_path}: georeference does not match {anchor.name}; mixed artifact versions?"
            )
    by_habit: dict[str, HorizonGrid | None] = {}
    for key, name in (
        ("evergreen", HORIZON_EVERGREEN_FILENAME),
        ("deciduous", HORIZON_DECIDUOUS_FILENAME),
    ):
        path = directory / name
        by_habit[key] = load_horizon(path) if path.exists() else None
        grid = by_habit[key]
        if grid is not None and (grid.resolution_m, grid.origin) != georef:
            raise ValueError(
                f"{path}: georeference does not match {anchor.name}; mixed artifact versions?"
            )
    habit_path = directory / LEAF_HABIT_FILENAME
    leaf_habit = (
        _read_single_band(habit_path, georef).astype(np.uint8) if habit_path.exists() else None
    )
    return ShadeScene(
        horizon=horizon,
        landcover=landcover,
        canopy=canopy,
        dsm=dsm,
        dtm=dtm,
        sector_classes=sector_classes.astype(np.uint8),
        horizon_noveg=horizon_noveg,
        observer_height_m=metadata.horizon.observer_height_m,
        horizon_evergreen=by_habit["evergreen"],
        horizon_deciduous=by_habit["deciduous"],
        leaf_habit=leaf_habit,
    )


class SceneReader:
    """Windowed, cached access to one city's artifacts for point queries.

    :func:`load_scene` reads whole rasters -- right for tests, wrong for an
    API process holding a city (gigabytes decompressed). A COG can serve any
    window by reading only the internal 512-px tiles it touches, but a cold
    one-pixel read still decompresses a full tile per touched band (64 for
    the horizon cube), so caching *pixels* would pay that cost on nearly
    every query. The reader instead caches aligned ``block_size`` square
    blocks, each stored as a ready-to-query block-local :class:`ShadeScene`
    (dequantized horizon + sector classes + canopy; no dsm/dtm, so
    classification takes the one-lookup sector-class path). A warm query is
    a dict lookup, and a whole day's timeline (~288 queries at one point)
    hits a single block.

    The default block of 64 divides the 512-px internal COG tile, so an
    aligned block never straddles two tiles. Memory stays bounded by the
    LRU. The cubes stay as their uint8 quanta and are dequantized one profile
    at a time (``HorizonGrid.scale``): with the three horizons of the layout
    by cause a block is 3 x 64 sectors x 64 x 64 bytes plus classes, habit
    and canopy, ~1.1 MiB, ~68 MiB per city at the default ``max_blocks=64``.
    In float32 the same block would be ~3.3 MiB, against a container limit of
    1 GB.

    :meth:`scene_for` returns the *pixel center* to query alongside the
    scene. The engine re-derives (row, col) from coordinates against the
    block-local origin, and near a block edge that float arithmetic can
    round differently than the global grid's -- a query at the exact
    boundary could index one pixel off, outside the block. Snapping to the
    center is semantically free (all spatial sampling is nearest-pixel, a
    phase-1 decision) and makes the local rowcol unambiguous.

    Reads happen under a lock: rasterio dataset handles are not safe for
    concurrent use and API endpoints run in a threadpool. A cold block costs
    one tile decompression per band group; warm blocks never touch rasterio.
    """

    def __init__(
        self, artifact_dir: str | Path, *, block_size: int = 64, max_blocks: int = 64
    ) -> None:
        directory = Path(artifact_dir)
        self.metadata = load_metadata(directory)
        anchor = horizon_anchor(directory)
        self._horizon = rasterio.open(anchor)
        self._blocker = rasterio.open(directory / BLOCKER_CLASS_FILENAME)
        self._canopy = rasterio.open(_canopy_path(directory))
        # Optional in the legacy layout so the API can be deployed either side
        # of a rebuild: without it every verdict is what it was before, minus
        # the BOTH refinement. In the layout by cause it is the anchor itself.
        noveg_path = directory / HORIZON_NOVEG_FILENAME
        self._noveg: rasterio.DatasetReader | None
        if anchor == noveg_path:
            self._noveg = self._horizon
        else:
            self._noveg = rasterio.open(noveg_path) if noveg_path.exists() else None
        # The skylines by cause of fase 14, optional for the same reason: the
        # API serves directories from either side of the rebuild.
        self._by_cause = {
            name: rasterio.open(directory / name)
            for name in (
                HORIZON_EVERGREEN_FILENAME,
                HORIZON_DECIDUOUS_FILENAME,
                LEAF_HABIT_FILENAME,
            )
            if (directory / name).exists()
        }
        georef = _georef_of(self._horizon, anchor)
        companions = [
            (self._blocker, BLOCKER_CLASS_FILENAME),
            (self._canopy, CANOPY_FILENAME),
            *((src, name) for name, src in self._by_cause.items()),
        ]
        if self._noveg is not None and self._noveg is not self._horizon:
            companions.append((self._noveg, HORIZON_NOVEG_FILENAME))
        for src, name in companions:
            if _georef_of(src, directory / name) != georef:
                raise ValueError(
                    f"{directory / name}: georeference does not match the horizon's; "
                    "mixed artifact versions?"
                )
        sectors = self.metadata.horizon.sectors
        if self._horizon.count != sectors or self._blocker.count != sectors:
            raise ValueError(f"{directory}: band counts do not match {sectors} sectors")
        cubes = [
            self._noveg,
            *(src for name, src in self._by_cause.items() if name != LEAF_HABIT_FILENAME),
        ]
        if any(cube is not None and cube.count != sectors for cube in cubes):
            raise ValueError(f"{directory}: band counts do not match {sectors} sectors")
        self._resolution_m, self._origin = georef
        self._rows = int(self._horizon.height)
        self._cols = int(self._horizon.width)
        self._angle_max_deg = float(self._horizon.tags()["angle_max_deg"])
        self._coverage = self._load_coverage(directory, georef)
        self._block_size = block_size
        self._max_blocks = max_blocks
        self._blocks: OrderedDict[tuple[int, int], ShadeScene] = OrderedDict()
        self._lock = threading.Lock()

    def _load_coverage(
        self, directory: Path, georef: tuple[float, tuple[float, float]]
    ) -> npt.NDArray[np.uint8] | None:
        """The computation-area mask, read whole and packed to one bit per pixel.

        None when the city has none: an artifact directory built before areas
        existed simply computed its whole bbox.

        Whole rather than windowed on purpose: it is consulted by
        :meth:`contains`, which runs *before* any block is loaded, and paying a
        COG read there would put a decompression on the rejection path of every
        query that lands outside the city.

        Packed (``np.packbits``, eight pixels per byte, most significant bit
        first) because every API worker holds one per city. At a byte per pixel
        Barcelona's 238 Mpx box was 227 MiB per worker, and two workers filled
        the container's 1 GiB with the other cities (fase 15). Packed it is
        ~29 MiB, and Cordoba's ~9. The file is read and packed by strips of
        rows, so loading never holds the dense array either.
        """
        path = directory / COVERAGE_FILENAME
        if not path.exists():
            return None
        with rasterio.open(path) as src:
            if _georef_of(src, path) != georef:
                raise ValueError(
                    f"{path}: georeference does not match the horizon's; mixed artifact versions?"
                )
            if (int(src.height), int(src.width)) != (self._rows, self._cols):
                raise ValueError(f"{path}: shape does not match the horizon's")
            return read_packed_mask(src)

    @property
    def cached_blocks(self) -> int:
        return len(self._blocks)

    @property
    def by_cause(self) -> bool:
        """Whether the scenes answer by cause, the same test as :func:`is_shaded`'s."""
        return self._noveg is not None and HORIZON_EVERGREEN_FILENAME in self._by_cause

    def contains(self, x: float, y: float) -> bool:
        """True when (x, y) has data: on the grid, and inside the computation area.

        Matches the floor arithmetic of :meth:`scene_for`: a point exactly on
        the max-x or min-y edge maps past the last pixel and is outside. Also
        rejects the non-finite coordinates a CRS transform yields for points
        outside its domain (every comparison with nan/inf is False).

        A city with an ``area`` has pixels inside its bbox that were never
        computed, and their horizon is all zeros -- indistinguishable from a
        rooftop with nothing around it. Answering those from the cubes would
        report confident sunshine over a hole in the data, so they are outside
        as firmly as a point in the next province.
        """
        x_min, y_max = self._origin
        if not (
            x_min <= x < x_min + self._cols * self._resolution_m
            and y_max - self._rows * self._resolution_m < y <= y_max
        ):
            return False
        if self._coverage is None:
            return True
        col = math.floor((x - x_min) / self._resolution_m)
        row = math.floor((y_max - y) / self._resolution_m)
        return packed_mask_at(self._coverage, row, col)

    def scene_for(self, x: float, y: float) -> tuple[ShadeScene, float, float]:
        """Block-local scene plus the pixel-center point to query it with.

        Raises ValueError when (x, y) falls outside the artifact grid.
        """
        col = math.floor((x - self._origin[0]) / self._resolution_m)
        row = math.floor((self._origin[1] - y) / self._resolution_m)
        if not (0 <= row < self._rows and 0 <= col < self._cols):
            raise ValueError(f"point ({x}, {y}) is outside the artifact grid")
        key = (row // self._block_size, col // self._block_size)
        with self._lock:
            scene = self._blocks.get(key)
            if scene is None:
                scene = self._load_block(*key)
                self._blocks[key] = scene
                if len(self._blocks) > self._max_blocks:
                    self._blocks.popitem(last=False)
            else:
                self._blocks.move_to_end(key)
        center_x = self._origin[0] + (col + 0.5) * self._resolution_m
        center_y = self._origin[1] - (row + 0.5) * self._resolution_m
        return scene, center_x, center_y

    def _load_block(self, block_row: int, block_col: int) -> ShadeScene:
        """Read one aligned block from the three COGs; caller holds the lock."""
        row0 = block_row * self._block_size
        col0 = block_col * self._block_size
        window = Window(
            col0,
            row0,
            min(self._block_size, self._cols - col0),
            min(self._block_size, self._rows - row0),
        )
        origin = (
            self._origin[0] + col0 * self._resolution_m,
            self._origin[1] - row0 * self._resolution_m,
        )
        scale = self._angle_max_deg / 255.0

        def grid_of(src: rasterio.DatasetReader | None) -> HorizonGrid | None:
            if src is None:
                return None
            return HorizonGrid(
                angles_deg=src.read(window=window),
                resolution_m=self._resolution_m,
                origin=origin,
                scale=scale,
            )

        grid = grid_of(self._horizon)
        assert grid is not None
        grid_noveg = grid if self._noveg is self._horizon else grid_of(self._noveg)
        habit_src = self._by_cause.get(LEAF_HABIT_FILENAME)
        sector_classes = self._blocker.read(window=window).astype(np.uint8)
        # read()[0] instead of read(1): rasterio's single-band path reshapes in
        # place, which numpy 2.5 deprecates.
        canopy: npt.NDArray[np.bool_] = self._canopy.read(window=window)[0] != 0
        return ShadeScene(
            horizon=grid,
            canopy=canopy,
            sector_classes=sector_classes,
            horizon_noveg=grid_noveg,
            observer_height_m=self.metadata.horizon.observer_height_m,
            horizon_evergreen=grid_of(self._by_cause.get(HORIZON_EVERGREEN_FILENAME)),
            horizon_deciduous=grid_of(self._by_cause.get(HORIZON_DECIDUOUS_FILENAME)),
            leaf_habit=None if habit_src is None else habit_src.read(window=window)[0],
        )

    def close(self) -> None:
        self._horizon.close()
        self._blocker.close()
        self._canopy.close()
        if self._noveg is not None and self._noveg is not self._horizon:
            self._noveg.close()
        for src in self._by_cause.values():
            src.close()

    def __enter__(self) -> SceneReader:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def _canopy_path(directory: Path) -> Path:
    """The canopy artifact, pointing at the backfill command when absent."""
    path = directory / CANOPY_FILENAME
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing; artifacts predate the canopy mask -- "
            "run `shade-engine canopy <city>` to derive it"
        )
    return path


def _read_single_band(
    path: Path, expected_georef: tuple[float, tuple[float, float]] | None = None
) -> npt.NDArray[np.generic]:
    data, _, _, _ = _read_north_up(path, expected_georef)
    if data.shape[0] != 1:
        raise ValueError(f"{path}: expected a single band, found {data.shape[0]}")
    band: npt.NDArray[np.generic] = data[0]
    return band


def _georef_of(src: rasterio.DatasetReader, path: str | Path) -> tuple[float, tuple[float, float]]:
    """(resolution_m, origin) of an open dataset, enforcing the north-up contract."""
    transform = src.transform
    if transform.b != 0.0 or transform.d != 0.0 or transform.e != -transform.a:
        raise ValueError(f"{path}: expected a north-up transform with square pixels")
    return float(transform.a), (float(transform.c), float(transform.f))


def _read_north_up(
    path: str | Path, expected_georef: tuple[float, tuple[float, float]] | None = None
) -> tuple[npt.NDArray[np.generic], float, tuple[float, float], dict[str, str]]:
    """Read a whole raster, enforcing the north-up square-pixel contract."""
    with rasterio.open(path) as src:
        resolution_m, origin = _georef_of(src, path)
        if expected_georef is not None and expected_georef != (resolution_m, origin):
            raise ValueError(
                f"{path}: georeference {(resolution_m, origin)} does not match "
                f"the horizon's {expected_georef}; mixed artifact versions?"
            )
        data: npt.NDArray[np.generic] = src.read()
        tags: dict[str, str] = src.tags()
        return data, resolution_m, origin, tags
