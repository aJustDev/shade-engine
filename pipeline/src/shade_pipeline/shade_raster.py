"""Whole-city shade state raster for one instant.

The API answers shade for one point; the visualization tiles need the same
verdict for every pixel of the city at once. This module vectorizes the
core rule (``shade = sun.elevation < horizon(sun.azimuth)``) over the full
raster instead of calling :func:`shade_core.shade.is_shaded` per pixel.

Two things make the whole-city pass cheap:

- **One sun for the whole city.** Sun azimuth/elevation vary by less than
  0.1 degrees across an 8 km bbox -- under half the horizon quantization
  step (90/255/2 = 0.176 degrees) -- so a single :class:`SunPosition`
  computed at the bbox center is exact for our purposes.
- **Two bands, not sixty-four.** The sun sits between two adjacent azimuth
  sectors; only those two horizon (and blocker-class) bands are read.
  Dequantizing the full horizon cube to float32 would cost ~14 GB at city
  scale; two uint8 bands are ~110 MB.

The blocker class alone cannot split shade into layers a viewer can toggle:
it names whichever obstacle won the argmax, so a pixel covered by a wall *and*
a crown lands in one bucket by centimetres, and hiding the trees erases shade
that the wall casts anyway. The vegetation-free horizon answers the actual
question -- would this be shade with no trees -- and splits cast shade into
"holds without trees" and "only the trees hold it". ``STATE_SHADE_BOTH`` keeps
the first group's crowns visible to consumers that care about comfort (the
route graph) without merging the two questions.

Parity with the point engine is bit-exact away from float boundaries and is
enforced by tests: the interpolation runs in float32 exactly like
``HorizonGrid.horizon_at``, the final comparison promotes to float64 (core
wraps the interpolated value in ``float()``), and the contributing-sector
tie-break compares raw uint8 bands (the dequantization scale is positive
and monotonic, so order and ties survive quantization).
"""

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import rasterio
from rasterio.windows import Window
from scipy import ndimage

from shade_core.artifacts import (
    BLOCKER_CLASS_FILENAME,
    CANOPY_FILENAME,
    COVERAGE_FILENAME,
    HORIZON_DECIDUOUS_FILENAME,
    HORIZON_EVERGREEN_FILENAME,
    HORIZON_FILENAME,
    HORIZON_NOVEG_FILENAME,
    LANDCOVER_FILENAME,
    LEAF_HABIT_FILENAME,
    horizon_anchor,
    load_coverage,
)
from shade_core.shade import NO_BLOCKER, Landcover, LeafHabit
from shade_core.solar import SunPosition
from shade_pipeline import strips

GDAL_CACHE_MB: Final = 64
"""Block cache a render worker or a graph pass is allowed, in MiB (GDAL's default is 5% of RAM).

Pinned so the phase's memory is a number instead of a fraction of whatever
machine is running -- which is what lets :mod:`shade_pipeline.budget` price a
worker at all. See :func:`block_cache_env` for how it reaches GDAL.

**Until 2026-12-12 every render ran with a 512-byte cache**, not the 512 MiB
this said: rasterio hands ``GDAL_CACHEMAX`` straight to ``GDALSetCacheMax64``,
which counts bytes, so ``Env(GDAL_CACHEMAX=512)`` meant no cache at all. The
warper re-decoded every source block for every tile it touched: one instant of
``montilla-test`` took 33.6 s, of which 22.9 s were warp reads (26 ms per
4-band z19 tile against 4.8 ms with a cache). With the cache it takes 17.3 s,
and the PMTiles come out byte for byte the same.

64 MiB because the knee is lower than that on the measured instant (8 MiB:
20.7 s, 32: 17.9, 64: 17.3, 128: 16.9, 512: 17.4) and the source stack is now
tiled (see :func:`_as_dataset`), so what a tile needs no longer grows with the
width of the city.

Lives here and not in :mod:`shade_pipeline.tiles` because the graph's
:func:`compute_state_raster` needs it too, and ``tiles`` imports this module.
"""


def block_cache_env() -> rasterio.Env:
    """The GDAL environment of a render: ``GDAL_CACHE_MB``, given to GDAL in bytes."""
    return rasterio.Env(GDAL_CACHEMAX=GDAL_CACHE_MB * 1024 * 1024)


STATE_SUN: Final = 0
STATE_SHADE_BUILDING: Final = 1
STATE_SHADE_VEGETATION: Final = 2
"""Shaded, and only the trees hold it: fell them and the sun reaches here."""
STATE_SHADE_OTHER: Final = 3
"""Shaded, but the blocker is bare ground or open sky (interpolation edge)."""
STATE_SHADE_BOTH: Final = 4
"""Shaded by a crown, and by the skyline that would remain without it.

Never reaches a tile: ``tiles.py`` folds it into ``STATE_SHADE_BUILDING`` when
writing the building set, so the PNG palette keeps its five entries.
"""
STATE_OUTSIDE: Final = 255
"""Nodata for pixels outside the city raster; only appears after warping."""


def signed_distance(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.float32]:
    """Distance inside minus distance outside, in pixels; zero on the boundary.

    A categorical mask has no continuous field to resample, so one is
    manufactured. Interpolating *this* and thresholding at zero puts the
    outline at a sub-pixel position and rounds convex corners with a radius of
    about one source pixel, instead of stepping in whole metres.

    Honest about what each layer buys. For a **crown** it is an accuracy gain:
    a crown is round, and a staircase crown is the less true of the two. For a
    **roof** it is neither better nor worse -- the 1 m staircase is not the
    real corner either, only a discretization of it -- so the choice is which
    approximation to show, and a curve at least does not claim to be a
    measurement. See ``shade-docs: learning/borde-subpixel.md``.
    """
    # One transform at a time, each demoted to float32 before the next runs:
    # scipy answers in float64, and holding two of those over a city-sized
    # raster is four times the memory of the result for no extra precision
    # (these are pixel counts, exact well past any distance we care about).
    distance: npt.NDArray[np.float32] = ndimage.distance_transform_edt(mask).astype(np.float32)
    distance -= ndimage.distance_transform_edt(~mask).astype(np.float32)
    return distance


ROOF_DISTANCE_FILENAME: Final = "roof_distance.npy"
CANOPY_DISTANCE_FILENAME: Final = "canopy_distance.npy"
CROWN_HABIT_FILENAME: Final = "crown_habit.npy"
"""The leaf habit of the nearest crown pixel, for every pixel (fase 14).

Inside a crown it is the crown's own habit; outside, the habit of the crown
the pixel is nearest to. Defined everywhere on purpose: the tiles threshold
the crown's distance *after* resampling, so a tile pixel can fall inside a
crown whose nearest source pixel is just outside it, and that pixel still has
to know which crown it belongs to. Without this a deciduous crown would keep a
thin evergreen ring in winter."""


def write_mask_distances(artifact_dir: str | Path, work_dir: str | Path) -> None:
    """Both signed distances of the city, once, as ``.npy`` files in ``work_dir``.

    Neither depends on the sun, and until S8.1 every instant recomputed both
    (and the static sets again): 5% of an instant's time but 76% of its fields
    peak on Montilla, two Euclidean transforms over the whole raster 83 times
    over. Computed here once per render, one after the other so only one
    transform's temporaries are ever alive, from exactly the masks
    :func:`read_shade_fields` builds.

    ``.npy`` rather than GeoTIFF: the round trip is exact with no GDAL in the
    way, and a strip of rows is one contiguous read (:func:`read_npy_rows`). It
    is a working file, not an artifact: the caller owns ``work_dir`` and keeps
    it out of what gets published.

    The distance is global -- a pixel's value depends on the nearest boundary
    however far it is -- so it cannot go by strips like the rest of the render
    (``shade-docs: learning/algebra-de-mapas.md``), and after S8.3 this is the
    peak of a whole render. :func:`signed_distance_by_strips` keeps it to the
    feature transform plus one strip.
    """
    directory, work = Path(artifact_dir), Path(work_dir)
    with block_cache_env(), rasterio.open(directory / LANDCOVER_FILENAME) as src:
        roof = src.read()[0] == Landcover.BUILDING
    np.save(work / ROOF_DISTANCE_FILENAME, signed_distance_by_strips(roof))
    del roof
    with block_cache_env(), rasterio.open(directory / CANOPY_FILENAME) as src:
        canopy = src.read()[0] != 0
    habit_path = directory / LEAF_HABIT_FILENAME
    if not habit_path.exists():
        np.save(work / CANOPY_DISTANCE_FILENAME, signed_distance_by_strips(canopy))
        return
    with block_cache_env(), rasterio.open(habit_path) as src:
        habit = src.read()[0]
    distance, crown_habit = signed_distance_and_nearest(canopy, habit)
    np.save(work / CANOPY_DISTANCE_FILENAME, distance)
    np.save(work / CROWN_HABIT_FILENAME, crown_habit)


def signed_distance_by_strips(
    mask: npt.NDArray[np.bool_], strip_rows: int | None = None
) -> npt.NDArray[np.float32]:
    """:func:`signed_distance`, bit for bit, at ~14 B per pixel instead of ~34.

    ``distance_transform_edt`` peaks at about 34 B per pixel: an int64 copy of
    the input, the int32 feature transform (the nearest boundary pixel of
    every pixel, two coordinates), the indices subtracted from it, and the
    float64 squares while the transform is still alive. Only the feature
    transform is global. The distance itself is local once that is known --
    ``sqrt(dr**2 + dc**2)`` from each pixel to its nearest boundary pixel --
    so it is asked for alone and the rest is done a strip of rows at a time.

    Exact, not close: it is scipy's own arithmetic in scipy's own order. The
    offsets are int32 differences, the squares of integers are exact in
    float64, the sum of two is ``dt[0] + dt[1]`` either way, and the square
    root is correctly rounded; then float32, and inside minus outside in
    float32, as :func:`signed_distance` does. A test holds the two against
    each other on non-square masks.
    """
    distance, _ = _signed_distance(mask, strip_rows, None)
    return distance


def signed_distance_and_nearest(
    mask: npt.NDArray[np.bool_],
    values: npt.NDArray[np.uint8],
    strip_rows: int | None = None,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.uint8]]:
    """:func:`signed_distance_by_strips`, plus ``values`` at the nearest pixel of the mask.

    The second feature transform -- of the outside, towards the mask -- names
    for every pixel its nearest pixel inside the mask (itself, when it is
    inside), so carrying a value along costs one gather per strip and no
    other transform. Used for the habit of the nearest crown
    (:data:`CROWN_HABIT_FILENAME`).
    """
    distance, nearest = _signed_distance(mask, strip_rows, values)
    assert nearest is not None
    return distance, nearest


def _signed_distance(
    mask: npt.NDArray[np.bool_],
    strip_rows: int | None,
    values: npt.NDArray[np.uint8] | None,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.uint8] | None]:
    rows, cols = mask.shape
    height = strip_rows or strips.strip_rows(rows, cols)
    distance = np.empty((rows, cols), dtype=np.float32)
    feature = ndimage.distance_transform_edt(mask, return_distances=False, return_indices=True)
    for start, stop in strips.strip_spans(rows, height):
        distance[start:stop] = _feature_distance_rows(feature, start, stop)
    del feature
    feature = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    nearest = None if values is None else np.empty((rows, cols), dtype=np.uint8)
    for start, stop in strips.strip_spans(rows, height):
        distance[start:stop] -= _feature_distance_rows(feature, start, stop)
        if nearest is not None and values is not None:
            nearest[start:stop] = values[feature[0, start:stop], feature[1, start:stop]]
    return distance, nearest


def _feature_distance_rows(
    feature: npt.NDArray[np.int32], start: int, stop: int
) -> npt.NDArray[np.float32]:
    """Euclidean distance to the nearest feature for rows ``start:stop``, as scipy does it."""
    row_index = np.arange(start, stop, dtype=feature.dtype)[:, np.newaxis]
    col_index = np.arange(feature.shape[2], dtype=feature.dtype)[np.newaxis, :]
    drow = (feature[0, start:stop] - row_index).astype(np.float64)
    dcol = (feature[1, start:stop] - col_index).astype(np.float64)
    np.multiply(drow, drow, drow)
    np.multiply(dcol, dcol, dcol)
    rows_distance: npt.NDArray[np.float32] = np.sqrt(drow + dcol).astype(np.float32)
    return rows_distance


def load_mask_distances(
    work_dir: str | Path,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """(roof, canopy) signed distances written by :func:`write_mask_distances`, memmapped."""
    work = Path(work_dir)
    roof: npt.NDArray[np.float32] = np.load(work / ROOF_DISTANCE_FILENAME, mmap_mode="r")
    canopy: npt.NDArray[np.float32] = np.load(work / CANOPY_DISTANCE_FILENAME, mmap_mode="r")
    return roof, canopy


@dataclass(frozen=True)
class ShadeFields:
    """One instant's ingredients at the artifacts' own resolution.

    The point of handing these out instead of a finished state raster is
    *where the threshold happens*. Comparing at 1 m and upsampling the verdict
    gives a staircase of whole metres; carrying the continuous fields to the
    tile grid and comparing there puts the boundary where it belongs, because
    the zero crossing of a bilinear field inside a cell is a curve. Same
    arithmetic, later decision.

    ``margin`` is horizon angle minus sun elevation: positive means shade. It
    is the field whose sign the whole overlay is made of.
    """

    margin: npt.NDArray[np.float32]
    margin_noveg: npt.NDArray[np.float32]
    blocker: npt.NDArray[np.uint8]
    roof_distance: npt.NDArray[np.float32]
    canopy_distance: npt.NDArray[np.float32]
    outside: npt.NDArray[np.bool_] | None


def compose_state(
    *,
    shaded: npt.NDArray[np.bool_],
    holds: npt.NDArray[np.bool_],
    blocker: npt.NDArray[np.uint8],
    under_canopy: npt.NDArray[np.bool_],
    roof: npt.NDArray[np.bool_] | None = None,
    outside: npt.NDArray[np.bool_] | None = None,
) -> npt.NDArray[np.uint8]:
    """Shade state from already-thresholded masks, at whatever resolution.

    The single place the state logic lives, so the 1 m path and the tile path
    cannot drift: :func:`compute_state_raster` calls it with the masks it
    computed at 1 m, and ``tiles.py`` calls it per 256 px window with the same
    masks thresholded on the tile grid.

    ``roof`` and ``outside`` are presentation cuts and default to absent:
    nobody stands on a roof and the overlay is street-level shade, but the
    point engine has no such notion.
    """
    state = np.zeros(shaded.shape, dtype=np.uint8)  # STATE_SUN
    state[shaded & holds & (blocker == Landcover.BUILDING)] = STATE_SHADE_BUILDING
    state[shaded & holds & (blocker == Landcover.VEGETATION)] = STATE_SHADE_BOTH
    state[shaded & holds & ((blocker == Landcover.GROUND) | (blocker == NO_BLOCKER))] = (
        STATE_SHADE_OTHER
    )
    state[shaded & ~holds] = STATE_SHADE_VEGETATION
    # Canopy override last: is_shaded checks the canopy *before* the horizon,
    # and an unconditional overwrite here yields the same result.
    state[under_canopy & ~holds] = STATE_SHADE_VEGETATION
    state[under_canopy & holds] = STATE_SHADE_BOTH
    if roof is not None:
        state[roof] = STATE_OUTSIDE
    if outside is not None:
        state[outside] = STATE_OUTSIDE
    return state


def compose_causes(
    *,
    holds: npt.NDArray[np.bool_],
    trees: npt.NDArray[np.bool_],
    blocker: npt.NDArray[np.uint8] | None = None,
    roof: npt.NDArray[np.bool_] | None = None,
    outside: npt.NDArray[np.bool_] | None = None,
) -> npt.NDArray[np.uint8]:
    """Shade state from the causes, the composition since fase 14.

    ``holds`` is "the skyline without trees blocks the sun" (buildings and
    terrain); ``trees`` is "the trees block it", already resolved for the
    date: the evergreen columns, the deciduous ones when they have leaves, and
    the crown overhead when it has them. Shaded is the union, so:

    - both -> ``STATE_SHADE_BOTH``, which now means what its name says;
    - trees alone -> ``STATE_SHADE_VEGETATION``;
    - the skyline alone -> ``STATE_SHADE_BUILDING``, or ``STATE_SHADE_OTHER``
      where the blocker of the vegetation-free skyline at its contributing
      sector is the ground (the relief) or nothing (``blocker``). The raster
      has no state of its own for the relief: core types it
      :attr:`~shade_core.shade.ShadeType.TERRAIN`, and here it stays with
      "other", which no layer paints differently.

    The codes keep their meaning for every consumer that counts them: the
    route graph still reads VEGETATION and BOTH as "a crown over or behind
    me". What changed is how much BOTH covers: before, only pixels where a
    crown won the argmax; now, any pixel both shade.
    """
    state = np.zeros(holds.shape, dtype=np.uint8)  # STATE_SUN
    skyline = holds & ~trees
    state[skyline] = STATE_SHADE_BUILDING
    if blocker is not None:
        state[skyline & ((blocker == Landcover.GROUND) | (blocker == NO_BLOCKER))] = (
            STATE_SHADE_OTHER
        )
    state[holds & trees] = STATE_SHADE_BOTH
    state[trees & ~holds] = STATE_SHADE_VEGETATION
    if roof is not None:
        state[roof] = STATE_OUTSIDE
    if outside is not None:
        state[outside] = STATE_OUTSIDE
    return state


def read_npy_rows(path: str | Path, start: int, stop: int) -> npt.NDArray[np.float32]:
    """Rows ``start:stop`` of a 2D C-order ``.npy``, read with a plain file read.

    Not ``np.load(mmap_mode="r")``: pages of a memmap stay mapped into the
    process as long as anything still views them, and a render worker's
    ``VmHWM`` -- what the budget measures -- would grow by the whole file over
    a pass of strips. A read keeps only the strip.
    """
    with open(path, "rb") as handle:
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle)
        else:
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(handle)
        if fortran or len(shape) != 2:
            raise ValueError(f"{path}: expected a 2D C-order array, got shape {shape}")
        cols = shape[1]
        count = (stop - start) * cols
        rows_read: npt.NDArray[np.float32] = np.fromfile(
            handle, dtype=dtype, count=count, offset=start * cols * dtype.itemsize
        ).reshape(stop - start, cols)
    return rows_read


def npy_shape(path: str | Path) -> tuple[int, ...]:
    """The shape of a ``.npy`` from its header, without reading the data."""
    with open(path, "rb") as handle:
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, _fortran, _dtype = np.lib.format.read_array_header_1_0(handle)
        else:
            shape, _fortran, _dtype = np.lib.format.read_array_header_2_0(handle)
    return tuple(shape)


def uncovered_rows(
    coverage: rasterio.DatasetReader | None, start: int, stop: int, cols: int
) -> npt.NDArray[np.uint8]:
    """1 where the build never computed anything, 0 elsewhere, for rows ``start:stop``.

    Every raster of a city covers the whole bbox, area or no area, so the
    layers have to hide what was never computed themselves. ``STATE_OUTSIDE``
    is already transparent in all three palettes and already means "nothing to
    say here" (it is what roofs get), so an uncovered pixel needs no new state
    and no client change: it simply never paints. All zeros when the city has
    no ``coverage.tif`` (it computed its whole bbox).
    """
    if coverage is None:
        return np.zeros((stop - start, cols), dtype=np.uint8)
    band = coverage.read([1], window=Window(0, start, cols, stop - start))[0]
    uncovered: npt.NDArray[np.uint8] = (band == 0).astype(np.uint8)
    return uncovered


class InstantSources:
    """The artifacts one instant reads, opened once and read a span of rows at a time.

    Both :func:`read_shade_fields` (the whole raster) and the strips of the
    tile render and of :func:`compute_state_raster` go through here, so the
    interpolation exists once and a strip cannot drift from the whole. Every
    operation is per pixel -- two flanking bands of a cube, compared or
    interpolated in place -- which is why a strip needs no rows from its
    neighbours (``shade-docs: learning/algebra-de-mapas.md``).
    """

    def __init__(self, artifact_dir: str | Path, sun: SunPosition) -> None:
        if not sun.is_up:
            raise ValueError(
                f"sun elevation {sun.elevation_deg:.2f} deg is below the horizon; "
                "night has no shade raster"
            )
        directory = Path(artifact_dir)
        self._stack = ExitStack()
        try:
            # Either layout (shade_core.artifacts): the full horizon in the
            # legacy one, the vegetation-free one in the layout by cause, which
            # has no full horizon and whose blocker classes are of that cube.
            anchor = horizon_anchor(directory)
            self._horizon = self._stack.enter_context(rasterio.open(anchor))
            self._full = anchor.name == HORIZON_FILENAME
            self._blocker = self._stack.enter_context(
                rasterio.open(directory / BLOCKER_CLASS_FILENAME)
            )
            noveg_path = directory / HORIZON_NOVEG_FILENAME
            self._noveg: rasterio.DatasetReader | None
            if not self._full:
                self._noveg = self._horizon
            elif noveg_path.exists():
                self._noveg = self._stack.enter_context(rasterio.open(noveg_path))
            else:
                self._noveg = None
            optional = {
                name: self._stack.enter_context(rasterio.open(directory / name))
                for name in (
                    HORIZON_EVERGREEN_FILENAME,
                    HORIZON_DECIDUOUS_FILENAME,
                    LEAF_HABIT_FILENAME,
                )
                if (directory / name).exists()
            }
            self._evergreen = optional.get(HORIZON_EVERGREEN_FILENAME)
            self._deciduous = optional.get(HORIZON_DECIDUOUS_FILENAME)
            self._habit = optional.get(LEAF_HABIT_FILENAME)
            canopy_path = directory / CANOPY_FILENAME
            if not canopy_path.exists():
                raise FileNotFoundError(
                    f"{canopy_path} missing; artifacts predate the canopy mask -- "
                    "run `shade-engine canopy <city>` to derive it"
                )
            self._canopy = self._stack.enter_context(rasterio.open(canopy_path))
            coverage_path = directory / COVERAGE_FILENAME
            self.coverage = (
                self._stack.enter_context(rasterio.open(coverage_path))
                if coverage_path.exists()
                else None
            )
        except BaseException:
            self._stack.close()
            raise
        self.rows, self.cols = self._horizon.height, self._horizon.width
        self.by_cause = self._evergreen is not None and self._noveg is not None
        """Whether these artifacts have the skylines by cause of fase 14."""
        self._elevation_deg = sun.elevation_deg
        # Same sector arithmetic as HorizonGrid.horizon_at: the sun's azimuth
        # falls between sectors `lower` and `upper` (wrapping 360 -> 0).
        sectors = self._horizon.count
        position = (sun.azimuth_deg % 360.0) / (360.0 / sectors)
        self._lower = int(position) % sectors
        self._upper = (self._lower + 1) % sectors
        self._fraction = position - int(position)
        self._scale = float(self._horizon.tags()["angle_max_deg"]) / 255.0

    def __enter__(self) -> InstantSources:
        return self

    def __exit__(self, *exc: object) -> None:
        self._stack.close()

    def _flanks(
        self, dataset: rasterio.DatasetReader, start: int, stop: int
    ) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
        # List indexes (3D result, first band taken) instead of an int index:
        # rasterio's single-band path sets the shape in place, which numpy
        # 2.5 deprecates. Same workaround as shade_core.artifacts.
        window = Window(0, start, self.cols, stop - start)
        return (
            dataset.read([self._lower + 1], window=window)[0],
            dataset.read([self._upper + 1], window=window)[0],
        )

    def _interpolate(
        self, lower_q: npt.NDArray[np.uint8], upper_q: npt.NDArray[np.uint8]
    ) -> npt.NDArray[np.float32]:
        # Dequantize and interpolate in float32, matching core's scalar path
        # (python-float scalars stay "weak" under NEP 50, so the ops run in
        # float32).
        fraction, scale = self._fraction, self._scale
        horizon: npt.NDArray[np.float32] = (1.0 - fraction) * (
            lower_q.astype(np.float32) * np.float32(scale)
        ) + fraction * (upper_q.astype(np.float32) * np.float32(scale))
        return horizon

    def fields(
        self, start: int, stop: int
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.uint8]]:
        """(margin, margin_noveg, blocker) for rows ``start:stop``; legacy layout only.

        Margin is horizon angle minus sun elevation: positive means shade. A
        directory by cause has no full horizon to take it from; its fields are
        :meth:`cause_fields`.
        """
        if not self._full:
            raise ValueError(
                "fields() needs the full horizon of the legacy layout; "
                "this directory is by cause, read cause_fields()"
            )
        elevation = np.float32(self._elevation_deg)
        lower_q, upper_q = self._flanks(self._horizon, start, stop)
        margin = (self._interpolate(lower_q, upper_q) - elevation).astype(np.float32)
        blocker_lower, blocker_upper = self._flanks(self._blocker, start, stop)
        blocker = np.where(lower_q >= upper_q, blocker_lower, blocker_upper)
        del lower_q, upper_q, blocker_lower, blocker_upper
        if self._noveg is not None:
            noveg_lower_q, noveg_upper_q = self._flanks(self._noveg, start, stop)
            margin_noveg = (self._interpolate(noveg_lower_q, noveg_upper_q) - elevation).astype(
                np.float32
            )
        else:
            # Artifacts predating ADR-017 encoded exactly this: without the
            # second cube, "would it hold with the trees felled" can only be
            # answered by the blocker class. A tiny positive margin reproduces
            # the boolean.
            holds = (margin > 0.0) & (blocker != Landcover.VEGETATION)
            margin_noveg = np.where(holds, np.float32(1.0), np.float32(-1.0)).astype(np.float32)
        return margin, margin_noveg, blocker

    def cause_fields(
        self, start: int, stop: int
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        """(margin without trees, margin of the evergreen, margin of the deciduous) for rows.

        Each skyline minus the sun's elevation, positive where it shades, for
        the tiles to resample and threshold one by one. With no deciduous cube
        the third is the margin of an open sky: minus the elevation.
        """
        assert self._noveg is not None and self._evergreen is not None
        elevation = np.float32(self._elevation_deg)

        def margin(dataset: rasterio.DatasetReader) -> npt.NDArray[np.float32]:
            lower_q, upper_q = self._flanks(dataset, start, stop)
            field: npt.NDArray[np.float32] = (
                self._interpolate(lower_q, upper_q) - elevation
            ).astype(np.float32)
            return field

        noveg, evergreen = margin(self._noveg), margin(self._evergreen)
        deciduous = (
            margin(self._deciduous)
            if self._deciduous is not None
            else np.full_like(evergreen, -elevation)
        )
        return noveg, evergreen, deciduous

    def _below(
        self, dataset: rasterio.DatasetReader, start: int, stop: int
    ) -> npt.NDArray[np.bool_]:
        """Where the sun is below this skyline, for rows ``start:stop``.

        A strong np.float64 on the left, as in :meth:`state`: core compares
        against ``float(interpolated)``.
        """
        lower_q, upper_q = self._flanks(dataset, start, stop)
        below: npt.NDArray[np.bool_] = np.float64(self._elevation_deg) < self._interpolate(
            lower_q, upper_q
        )
        return below

    def cause_states(
        self, start: int, stop: int
    ) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
        """(with leaves, without leaves) state codes for rows ``start:stop``, one read.

        Only for artifacts with skylines by cause (:attr:`by_cause`). Each
        skyline is interpolated and compared on its own, and the two leaf
        states differ only in what the deciduous trees contribute: their cast
        shade and the crown overhead. The blocker is taken at the contributing
        sector of the vegetation-free skyline, whose classes these are (the
        same lookup as core's ``_skyline_type``).
        """
        assert self._noveg is not None and self._evergreen is not None
        holds = self._below(self._noveg, start, stop)
        evergreen = self._below(self._evergreen, start, stop)
        deciduous = (
            self._below(self._deciduous, start, stop)
            if self._deciduous is not None
            else np.zeros_like(evergreen)
        )
        window = Window(0, start, self.cols, stop - start)
        canopy = self._canopy.read([1], window=window)[0] != 0
        # A crown is deciduous only if its habit says so: anything else under
        # the mask, a crown with no recorded habit included, is the declared
        # default, evergreen.
        if self._habit is not None:
            crown_deciduous = canopy & (
                self._habit.read([1], window=window)[0] == LeafHabit.DECIDUOUS
            )
        else:
            crown_deciduous = np.zeros_like(canopy)
        crown_evergreen = canopy & ~crown_deciduous
        lower_q, upper_q = self._flanks(self._noveg, start, stop)
        blocker_lower, blocker_upper = self._flanks(self._blocker, start, stop)
        blocker = np.where(lower_q >= upper_q, blocker_lower, blocker_upper)
        leafless = evergreen | crown_evergreen
        leafy = leafless | deciduous | crown_deciduous
        return (
            compose_causes(holds=holds, trees=leafy, blocker=blocker),
            compose_causes(holds=holds, trees=leafless, blocker=blocker),
        )

    def state(self, start: int, stop: int, leaves: bool = True) -> npt.NDArray[np.uint8]:
        """Shade state codes for rows ``start:stop``; see :func:`compute_state_raster`."""
        if self.by_cause:
            leafy, leafless = self.cause_states(start, stop)
            return leafy if leaves else leafless
        if not self._full:
            raise ValueError(
                "a directory with neither the full horizon nor the skylines by cause "
                "is a mixed artifact version"
            )
        lower_q, upper_q = self._flanks(self._horizon, start, stop)
        # The comparison promotes to float64 via a *strong* np.float64 scalar:
        # core compares against float(interpolated), and a weak python float
        # here would silently demote the sun's elevation to float32, flipping
        # verdicts on boundary pixels.
        shaded = np.float64(self._elevation_deg) < self._interpolate(lower_q, upper_q)
        # Contributing sector, vectorized: of the two flanking sectors, the one
        # with the higher skyline (ties go to lower, core's `>=`). Comparing the
        # raw uint8 bands is equivalent to comparing the dequantized floats.
        blocker_lower, blocker_upper = self._flanks(self._blocker, start, stop)
        blocker = np.where(lower_q >= upper_q, blocker_lower, blocker_upper)
        # Would the sun still be blocked with the trees felled? A building
        # blocker answers itself (the vegetation-free skyline reaches at least
        # its angle), so `holds` only ever differs from `shaded` on vegetation
        # blockers -- and without the cube the old artifacts' answer was "no".
        if self._noveg is not None:
            noveg_lower_q, noveg_upper_q = self._flanks(self._noveg, start, stop)
            holds = np.float64(self._elevation_deg) < self._interpolate(
                noveg_lower_q, noveg_upper_q
            )
        else:
            holds = shaded & (blocker != Landcover.VEGETATION)
        canopy = self._canopy.read([1], window=Window(0, start, self.cols, stop - start))[0]
        return compose_state(shaded=shaded, holds=holds, blocker=blocker, under_canopy=canopy != 0)


def read_shade_fields(
    artifact_dir: str | Path, sun: SunPosition, work_dir: str | Path | None = None
) -> ShadeFields:
    """Every continuous field one instant needs, at the artifacts' resolution, whole.

    Reads the same two flanking horizon bands as :func:`compute_state_raster`
    and interpolates them in azimuth identically; what it does *not* do is
    compare them against the sun. That comparison is the caller's, and doing
    it later is what buys the sub-pixel boundary.

    The tile render no longer calls this: since S8.3 it reads the same fields a
    strip at a time from :class:`InstantSources`. This is the whole-raster form
    the tests hold the strips against, and the one for one-off callers.
    ``work_dir`` holds the two signed distances already computed by
    :func:`write_mask_distances`; without it they are computed here.
    """
    directory = Path(artifact_dir)
    with InstantSources(directory, sun) as sources:
        margin, margin_noveg, blocker = sources.fields(0, sources.rows)
    if work_dir is not None:
        roof_distance, canopy_distance = load_mask_distances(work_dir)
    else:
        with rasterio.open(directory / CANOPY_FILENAME) as src:
            canopy = src.read()[0] != 0
        with rasterio.open(directory / LANDCOVER_FILENAME) as src:
            roof = src.read()[0] == Landcover.BUILDING
        roof_distance, canopy_distance = signed_distance(roof), signed_distance(canopy)
        del roof, canopy
    covered = load_coverage(directory)
    return ShadeFields(
        margin=margin,
        margin_noveg=margin_noveg,
        blocker=blocker,
        roof_distance=roof_distance,
        canopy_distance=canopy_distance,
        outside=None if covered is None else ~covered,
    )


def compute_state_raster(
    artifact_dir: str | Path,
    sun: SunPosition,
    *,
    leaves: bool = True,
    strip_rows: int | None = None,
) -> npt.NDArray[np.uint8]:
    """Shade state code per pixel of a city's artifacts under a given sun.

    Mirrors :func:`shade_core.shade.is_shaded` decision by decision: canopy
    overrides everything (a pixel under the canopy mask is shaded by
    vegetation whenever the sun is up), then the horizon comparison, then the
    blocker classification at the contributing sector, then the promotion to
    ``STATE_SHADE_BOTH`` where the vegetation-free horizon closes the sky too.
    Night has no raster: callers must not ask (raises ``ValueError``), since
    every pixel would be NIGHT.

    Artifacts without ``horizon_noveg.tif`` fall back to the pre-decomposition
    states, which is exactly what they encoded. Artifacts with the skylines by
    cause (fase 14) compose by cause instead (:func:`compose_causes`), with
    or without ``leaves`` on the deciduous trees; older ones ignore it.

    Computed a strip of rows at a time into the one array it returns (1 B per
    pixel), so the peak is the result plus one strip and not the ~26 B per
    pixel of interpolating the whole city at once (S8.3: Barcelona's graph went
    from 5.5 GiB per pass). ``strip_rows`` overrides the default height; the
    result is the same for any. Runs under :func:`block_cache_env`: the graph
    calls this 83 times in one process, and outside it GDAL caches blocks up to
    5% of the machine's RAM. Sampling the edges strip by strip, without the
    whole array, would be the next step if the graph ever needs it.
    """
    with block_cache_env(), InstantSources(artifact_dir, sun) as sources:
        height = strip_rows or strips.strip_rows(sources.rows, sources.cols)
        state = np.empty((sources.rows, sources.cols), dtype=np.uint8)
        for start, stop in strips.strip_spans(sources.rows, height):
            state[start:stop] = sources.state(start, stop, leaves)
    return state


def compute_state_rasters(
    artifact_dir: str | Path, sun: SunPosition, *, strip_rows: int | None = None
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
    """(with leaves, without leaves): both states of an instant from one read.

    What the route graph wants (it keeps both): the skylines are read and
    interpolated once and only the composition runs twice. For artifacts
    without skylines by cause the two are the same array's copy.
    """
    with block_cache_env(), InstantSources(artifact_dir, sun) as sources:
        height = strip_rows or strips.strip_rows(sources.rows, sources.cols)
        leafy = np.empty((sources.rows, sources.cols), dtype=np.uint8)
        leafless = np.empty_like(leafy)
        for start, stop in strips.strip_spans(sources.rows, height):
            if sources.by_cause:
                leafy[start:stop], leafless[start:stop] = sources.cause_states(start, stop)
            else:
                leafy[start:stop] = sources.state(start, stop)
                leafless[start:stop] = leafy[start:stop]
    return leafy, leafless
