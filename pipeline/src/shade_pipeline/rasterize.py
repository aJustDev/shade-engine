"""Rasterize LiDAR point clouds into the DSM / DTM / landcover stack.

A point cloud becomes a raster by *binning*: each point falls in exactly one
cell (floor of its offset from the grid origin) and each cell aggregates the
points it received. Per cell:

- **DSM**: highest z among *first returns* -- the surface a sun ray meets
  first (canopy tops, roofs).
- **DTM**: mean z of ground-classified points (ASPRS class 2 in PNOA; see
  :class:`LidarClasses` for other providers), whatever their return number
  (under vegetation the ground echo is usually a later return).
- **landcover**: the class of the point that set the cell's DSM, so the
  horizon sweep can report *what* blocks the sun there -- except that a
  building point within ``BUILDING_MARGIN_M`` of the cell maximum wins it
  (see the constant for why).

Cells without ground points -- building footprints, water -- are DTM holes
filled by inverse-distance interpolation from surrounding ground pixels
(rasterio's ``fillnodata``); see :func:`fill_dtm_gaps` for the holes too wide
for that, such as open sea. Cells without any first return copy the filled
DTM, and the DSM is floored at the DTM to guard against noise points below
the terrain. Noise *above* the terrain has no such floor, so noise and
overlap classes (7, 18, 12) and withheld-flagged points are dropped before
binning; see the chunk loop for the details.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final

import laspy
import numpy as np
import numpy.typing as npt
import rasterio.fill
from affine import Affine
from scipy import ndimage

from shade_core.config import Bbox
from shade_core.shade import Landcover
from shade_pipeline.grid import grid_shape, transform_from_bbox
from shade_pipeline.progress import format_duration

# ASPRS point classes as delivered by PNOA flights.
LIDAR_CLASS_GROUND = 2
LIDAR_CLASSES_VEGETATION = (3, 4, 5)
LIDAR_CLASS_BUILDING = 6
LIDAR_CLASS_LOW_NOISE = 7
LIDAR_CLASS_OVERLAP = 12
LIDAR_CLASS_HIGH_NOISE = 18
DROPPED_CLASSES = (LIDAR_CLASS_LOW_NOISE, LIDAR_CLASS_OVERLAP, LIDAR_CLASS_HIGH_NOISE)


@dataclass(frozen=True)
class LidarClasses:
    """Which point classes feed each layer, per provider.

    ASPRS fixes the low numbers, but each provider decides what it puts in
    them and adds classes of its own. ``building`` only decides the cell's
    *label* (the DSM keeps every first return, whatever its class), so moving
    a class into it re-attributes shade and never adds or removes any.
    """

    ground: tuple[int, ...]
    vegetation: tuple[int, ...]
    building: tuple[int, ...]
    dropped: tuple[int, ...]


PNOA_CLASSES: Final = LidarClasses(
    ground=(LIDAR_CLASS_GROUND,),
    vegetation=LIDAR_CLASSES_VEGETATION,
    building=(LIDAR_CLASS_BUILDING,),
    dropped=DROPPED_CLASSES,
)
"""Every city built before 2026-12, and every PNOA tile (CNIG)."""

ICGC_CLASSES: Final = LidarClasses(
    # 8 = model key points, a subset of the ground the ICGC takes out of 2
    # (7.2% of the points against 5.9% left in 2 on an Eixample sheet); 9 =
    # water, whose surface is the floor over the sea and the river mouths.
    ground=(LIDAR_CLASS_GROUND, 8, 9),
    vegetation=LIDAR_CLASSES_VEGETATION,
    # 76 = points under a building (facades), 77 = on a roof but in no other
    # class (antennas, plant rooms): both are the building, for the label.
    building=(LIDAR_CLASS_BUILDING, 76, 77),
    # 18 is "air points, > 200 m above ground" here, noise all the same.
    dropped=DROPPED_CLASSES,
)
"""LiDAR Territorial v3.1 of the ICGC (Catalonia); shade-docs: learning/icgc-lidar.md."""

CLASSES_BY_SOURCE: Final = {"pnoa": PNOA_CLASSES, "icgc": ICGC_CLASSES}

BUILDING_MARGIN_M: Final = 1.0
"""A building point this close to the cell maximum takes the cell's label.

Taking the class of the single highest point is a coin flip on roofs. Measured
over 240 x 240 m of the Cordoba historic centre (Plaza de la Corredera): of
32.607 cells above 8 m, 6.832 came out VEGETATION, and half of those held a
building point in the same cell that lost by less than 1 m (29% by less than
25 cm). That is the signature of stray class 3/4/5 returns -- antennas, aerials,
roof clutter, edge points -- beating the tile plane by centimetres, and every
one of them repaints a chunk of building shade as tree shade downstream.

Only the *label* moves: the DSM keeps the true maximum, so no shade is gained
or lost, only re-attributed. The cost of the margin is a crown that overhangs
an eave by less than a metre, which is labelled building and drops out of the
canopy mask.
"""


@dataclass(frozen=True)
class RasterStack:
    """The three per-city base rasters plus their shared georeference."""

    dsm: npt.NDArray[np.float32]
    dtm: npt.NDArray[np.float32]
    landcover: npt.NDArray[np.uint8]
    transform: Affine
    point_counts: dict[str, int]
    source_dates: dict[str, date | None]
    """``creation_date`` per file, straight from its LAS header, uninterpreted.

    Read here because this is where the headers are already open. It is what
    the file says about itself, which is **not** the flight date -- see
    :class:`shade_core.artifacts.SourceDates`.
    """


def rasterize_lidar(
    files: Sequence[Path],
    bbox: Bbox,
    resolution_m: float,
    *,
    chunk_size: int = 2_000_000,
    progress: Callable[[str], None] | None = None,
    classes: LidarClasses = PNOA_CLASSES,
    required: npt.NDArray[np.bool_] | None = None,
) -> RasterStack:
    """Bin LAZ/LAS files into DSM, DTM and landcover over ``bbox``.

    ``classes`` says which point classes are ground, vegetation, building and
    noise for the provider that delivered the files. ``required`` marks the
    cells whose DTM has to be measured, as in :func:`fill_dtm_gaps`.

    ``bbox`` is the (already padded) target extent in the same projected CRS
    the files are delivered in; points outside it are dropped. Files are read
    in chunks so arbitrarily large point clouds fit in memory. Accumulation
    uses ``np.maximum.at`` / ``np.add.at``: unbuffered (correct with repeated
    indices) and simple; switch to a lexsort + reduceat scheme only if real
    PNOA-scale runs prove too slow.
    """
    rows, cols = grid_shape(bbox, resolution_m)
    min_x, _, _, max_y = bbox
    n = rows * cols

    # float32/int32 accumulators: the padded grid reaches hundreds of millions
    # of cells at city scale (a 2x2 km bbox with a 6 km horizon buffer at 1 m
    # is 196M), and five full-size float64 arrays alone OOM an 11 GB machine.
    # float32 loses nothing real: the output COGs are float32 anyway, and its
    # resolution near 2000 m of elevation (~0.1 mm) sits three orders of
    # magnitude below LiDAR vertical accuracy (~10 cm).
    dsm_max = np.full(n, -np.inf, dtype=np.float32)
    building_max = np.full(n, -np.inf, dtype=np.float32)
    vegetation_max = np.full(n, -np.inf, dtype=np.float32)
    dtm_sum = np.zeros(n, dtype=np.float32)
    dtm_count = np.zeros(n, dtype=np.int32)
    point_counts: dict[str, int] = {}
    source_dates: dict[str, date | None] = {}

    binning_start = time.monotonic()
    for file_index, path in enumerate(files, start=1):
        if progress is not None:
            if file_index == 1:
                progress(f"binning [1/{len(files)}] {path.name}")
            else:
                average = (time.monotonic() - binning_start) / (file_index - 1)
                eta = average * (len(files) - file_index + 1)
                progress(
                    f"binning [{file_index}/{len(files)}] {path.name} "
                    f"(avg {format_duration(average)}/file, eta {format_duration(eta)})"
                )
        total = 0
        with laspy.open(path) as reader:
            # `overlap` is a LAS 1.4 (point format 6+) flag; older PNOA tiles
            # (2nd coverage ships LAS 1.2 format 3) lack the dimension and
            # encode overlap as classification 12 instead, dropped below.
            # Probe the header once per file, not per chunk.
            has_overlap = "overlap" in reader.header.point_format.dimension_names
            source_dates[path.name] = reader.header.creation_date
            for points in reader.chunk_iterator(chunk_size):
                x = np.asarray(points.x)
                y = np.asarray(points.y)
                z = np.asarray(points.z)
                classification = np.asarray(points.classification)
                first = np.asarray(points.return_number) == 1
                total += len(x)

                # Noise (7/18) and overlap (12, or its LAS 1.4 flag) never bin:
                # the DSM is a max, so one stray return 50 m above a street
                # would cast a phantom obstacle over every horizon profile
                # within max_distance. Withheld points are excluded by spec.
                # The synthetic flag stays: it marks valid points produced by
                # another technique (hydro-flattened water is class 2 +
                # synthetic; dropping it would hole the DTM across the river).
                overlap = (
                    np.asarray(points.overlap, dtype=bool)
                    if has_overlap
                    else np.zeros(len(x), dtype=bool)
                )
                keep = ~(
                    np.isin(classification, classes.dropped)
                    | np.asarray(points.withheld, dtype=bool)
                    | overlap
                )

                col = np.floor((x - min_x) / resolution_m).astype(np.int64)
                row = np.floor((max_y - y) / resolution_m).astype(np.int64)
                inside = keep & (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
                idx = (row * cols + col)[inside]
                # z drops to float32 here (chunk-sized copy); x/y stay float64
                # because cell indexing needs them (float32 at UTM easting
                # ~7e5 quantizes to 6 cm and would misplace boundary points).
                z = z[inside].astype(np.float32)
                classification = classification[inside]
                first = first[inside]

                np.maximum.at(dsm_max, idx[first], z[first])
                building = first & np.isin(classification, classes.building)
                np.maximum.at(building_max, idx[building], z[building])
                vegetation = first & np.isin(classification, classes.vegetation)
                np.maximum.at(vegetation_max, idx[vegetation], z[vegetation])
                ground = np.isin(classification, classes.ground)
                np.add.at(dtm_sum, idx[ground], z[ground])
                np.add.at(dtm_count, idx[ground], 1)
        point_counts[path.name] = total

    # where= writes the mean only on cells with ground points; the rest keep
    # the NaN they were initialized with (no compressed fancy-index temps,
    # which at this grid size would cost another couple of GB).
    dtm = np.full(n, np.nan, dtype=np.float32)
    np.divide(dtm_sum, dtm_count, out=dtm, where=dtm_count > 0)
    del dtm_sum, dtm_count
    dtm_filled = fill_dtm_gaps(
        dtm.reshape(rows, cols), resolution_m=resolution_m, required=required
    )

    # Landcover = class of the point that set the cell's DSM, with buildings
    # winning ties and anything within BUILDING_MARGIN_M of the maximum.
    # Cells with no first return at all stay GROUND.
    has_surface = np.isfinite(dsm_max)
    landcover = np.full(n, Landcover.GROUND, dtype=np.uint8)
    landcover[has_surface & (vegetation_max >= dsm_max)] = Landcover.VEGETATION
    landcover[has_surface & (building_max >= dsm_max - BUILDING_MARGIN_M)] = Landcover.BUILDING
    del building_max, vegetation_max

    dsm = dsm_max.reshape(rows, cols)
    surface = has_surface.reshape(rows, cols)
    dsm[~surface] = dtm_filled[~surface]
    dsm = np.maximum(dsm, dtm_filled)

    return RasterStack(
        dsm=dsm,
        dtm=dtm_filled,
        landcover=landcover.reshape(rows, cols),
        transform=transform_from_bbox(bbox, resolution_m),
        point_counts=point_counts,
        source_dates=source_dates,
    )


def fill_dtm_gaps(
    dtm: npt.NDArray[np.float32],
    *,
    resolution_m: float,
    max_search_distance_m: float = 200.0,
    required: npt.NDArray[np.bool_] | None = None,
) -> npt.NDArray[np.float32]:
    """Fill NaN holes by inverse-distance interpolation from valid pixels.

    Wraps ``rasterio.fill.fillnodata`` (GDALFillNodata): pixels where the mask
    is False are interpolated from surrounding valid ones, searching up to
    ``max_search_distance_m`` away. The guard is against *physical* hole
    width, so the reach is meters, not pixels: an earlier pixel-denominated
    limit made the same dataset fill at 2 m resolution and fail at 1 m.
    Holes wider than this would survive as NaN and poison every observer
    height downstream, so any remainder raises instead of shipping a broken
    DTM. 200 m covers the widest real void seen so far: the coverage wedge
    between the GAL-E 2016 and CYL-NW 2021 PNOA flight blocks, which are
    clipped to their regional border and leave a sliver with no points at
    all (labana, ~450 x 150 m).

    ``required`` narrows that guard to the cells whose terrain is measured
    and not just read: the computation area, where the observer stands on the
    DTM. A remainder outside it -- the open sea past the last LiDAR sheet of
    a coastal city, kilometres wide -- takes the value of the nearest
    measured cell instead of raising, which over the sea is the water surface
    and, as an obstacle, a flat floor. None keeps the old rule: any remainder
    raises.
    """
    valid = ~np.isnan(dtm)
    if valid.all():
        return dtm
    filled: npt.NDArray[np.float32] = rasterio.fill.fillnodata(
        dtm.copy(),
        mask=valid,
        max_search_distance=max_search_distance_m / resolution_m,
        smoothing_iterations=0,
    )
    holes = np.isnan(filled)
    if required is not None and holes.any() and not (holes & required).any():
        # Nearest measured cell, by the feature transform: int32 indices, two
        # per cell, which at city scale is the price of not inventing a level.
        nearest = ndimage.distance_transform_edt(holes, return_distances=False, return_indices=True)
        nearest_filled: npt.NDArray[np.float32] = filled[tuple(nearest)]
        return nearest_filled
    remaining = int((holes if required is None else holes & required).sum())
    if remaining:
        raise ValueError(
            f"DTM has {remaining} cells with no ground point within "
            f"{max_search_distance_m} m; widen max_search_distance_m or check the input"
        )
    return filled
