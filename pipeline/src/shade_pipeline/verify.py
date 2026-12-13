"""Artifact verification: prove the artifacts on disk are internally sound.

Born from a real failure: an 11-hour Cordoba build silently lost the tail
bands of the horizon cube somewhere in the storage path (memmapped scratch
-> temp GTiff -> COG) and shipped artifacts that loaded fine but predicted
"sun" for every western azimuth. ``write_cog`` now verifies its own writes;
this module audits *finished artifact directories* -- fresh builds and
already-deployed ones -- using a domain invariant instead of checksums:

The sweep records a blocker class whenever a sector's final horizon angle is
positive and ``NO_BLOCKER`` otherwise (see ``shade_pipeline.horizon``), so
angle and class can never disagree in a healthy pair of cubes:

- quantized angle > 0 with blocker == ``NO_BLOCKER`` is impossible, full
  stop: any occurrence is corruption.
- quantized angle == 0 with a real blocker class only happens for true
  angles inside the quantization dead band (below half a quantum,
  45/255 ~ 0.176 deg). A few pixels per band are legitimate on flat
  outskirts; a large fraction means one cube lost data (the Cordoba
  corruption scored 30-100% on the dead bands).

The remaining checks are cheap layout and range sanity (georeference against
the metadata, dtypes, DTM without NaN, DSM >= DTM, categorical values in
range). Everything streams in 512 px windows: verifying a 2.4 GB city costs
about a minute and bounded memory.

One check breaks the pattern on purpose. Every invariant above proves the
artifacts agree with *themselves*, and a LiDAR classifier that calls an awning
a tree keeps them perfectly consistent while it does it. ``tree corroboration``
holds the canopy mask against the city's published tree inventory, the only
statement in the whole build that does not come from the LiDAR.

Since fase 14 there are two layouts (``shade_core.artifacts``). In the legacy
one, beside ``horizon.tif``, the full horizon was the maximum of the
vegetation-free, evergreen and deciduous ones, **exactly**, sector by sector
(see ``shade_pipeline.horizon.SweptCubes``), and that identity is still
checked wherever all four cubes exist. The layout by cause (ADR-034) no longer
writes the full horizon, so the invariant that guarded the tree cubes goes
with it. Two things stand in for it:

- the angle/class invariant moves to the vegetation-free cube, whose classes
  ``blocker_class.tif`` now holds, so a band lost there is caught as before;
- the tree cubes have no classes to disagree with, so they get a check of
  their own: **continuity between sectors** (:data:`LOST_BAND_RATIO`). A
  skyline does not jump between two directions 5.6 deg apart, and a band
  lost in storage is a band of zeros between two that are not.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import rasterio
from rasterio.windows import Window

from shade_core.artifacts import (
    BLOCKER_CLASS_FILENAME,
    CANOPY_FILENAME,
    COVERAGE_FILENAME,
    DSM_FILENAME,
    DTM_FILENAME,
    HORIZON_DECIDUOUS_FILENAME,
    HORIZON_EVERGREEN_FILENAME,
    HORIZON_FILENAME,
    HORIZON_NOVEG_FILENAME,
    LANDCOVER_FILENAME,
    LEAF_HABIT_FILENAME,
    METADATA_FILENAME,
    TREE_INVENTORY_FILENAME,
    BuildMetadata,
    horizon_anchor,
    load_metadata,
)
from shade_core.shade import Landcover, LeafHabit
from shade_pipeline.grid import grid_shape, transform_from_bbox
from shade_pipeline.trees import ZONE_DENSE, ZONE_NEAR, ZONE_NONE, corroborated_area

WINDOW_SIZE: Final = 512
QUANTUM_TOLERANCE: Final = 1
"""Slack, in quantization steps, between the two horizon cubes.

Where no vegetation is involved both cubes describe the same skyline, but one
reaches it through ``arctan2`` per sample and the other through ``arctan`` of
an accumulated tangent (see ``shade_pipeline.horizon``). The two agree to
floating-point noise, which lands on a different quantum only if the true
angle sits exactly on a rounding boundary. One step of slack absorbs that; a
real disagreement is orders of magnitude larger.
"""
TREE_CORROBORATION_MIN: Final = 0.60
"""Least share of judgeable crown area that must reach a catalogued tree.

Measured on ``cordoba-test``, which is the historic centre and therefore the
hardest ground for this: **0.741** with the raw mask and **0.756** with the
shape filter (ADR-021). The floor sits well below both, because the number
moves for honest reasons -- a quarter full of private courtyards drags it
down, an avenue of catalogued alignments pushes it up, and another city's
inventory may be thinner than Cordoba's.

What it will not survive is a classification regression that starts painting
crowns over awnings and rooftops again, which is what it is here to catch.
See :mod:`shade_pipeline.trees`.
"""
Q0_BLOCKER_MAX_FRACTION: Final = 0.05
"""Tolerated per-band fraction of (angle == 0, blocker set) pixels.

Legitimate only inside the quantization dead band (true angle below ~0.176
deg), which flat rural sectors can populate; corruption scores far higher.
Tunable if a real city proves the default too tight.
"""

LOST_BAND_RATIO: Final = 0.10
"""A band whose mean angle is below this share of its two neighbours' is lost.

Only over neighbours that average at least :data:`LOST_BAND_FLOOR`: a cube
that is nearly empty everywhere (the deciduous trees of a city with a handful
of them) has no continuity to break, and losing one of its bands changes no
verdict worth the name. Measured on ``barcelona-test`` (fase 14, step 9): the
lowest ratio of a healthy band to its neighbours is in the milestone; a band
lost in storage scores 0.
"""
LOST_BAND_FLOOR: Final = 1.0
"""Least mean, in quantization steps, the neighbours need for the ratio to count."""

_ANGLE_CUBES: Final = (
    HORIZON_NOVEG_FILENAME,
    HORIZON_EVERGREEN_FILENAME,
    HORIZON_DECIDUOUS_FILENAME,
)
"""The angle cubes besides ``horizon.tif``, checked when present."""

ARTIFACT_FILENAMES: Final = (
    DSM_FILENAME,
    DTM_FILENAME,
    LANDCOVER_FILENAME,
    CANOPY_FILENAME,
    BLOCKER_CLASS_FILENAME,
)
"""What every directory has, in either layout."""

BY_CAUSE_REQUIRED: Final = (
    HORIZON_NOVEG_FILENAME,
    HORIZON_EVERGREEN_FILENAME,
    LEAF_HABIT_FILENAME,
)
"""What a directory without ``horizon.tif`` must have instead: the layout by cause."""


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one verification check; ``failure is None`` means pass."""

    name: str
    failure: str | None = None

    @property
    def passed(self) -> bool:
        return self.failure is None


class VerificationError(ValueError):
    """Artifact verification found failures; message lists every one."""


def _windows(rows: int, cols: int, size: int) -> list[Window]:
    return [
        Window(col0, row0, min(size, cols - col0), min(size, rows - row0))
        for row0 in range(0, rows, size)
        for col0 in range(0, cols, size)
    ]


def _check_layout(directory: Path, metadata: BuildMetadata) -> CheckResult:
    """Georeference, band count, dtype and tags of every file vs the metadata.

    Transforms compare exactly: both sides derive from the same bbox floats
    and JSON round-trips binary64 without loss, so any difference is a real
    georeference mismatch, not noise.
    """
    rows, cols = grid_shape(metadata.bbox, metadata.resolution_m)
    transform = transform_from_bbox(metadata.bbox, metadata.resolution_m)
    crs = rasterio.crs.CRS.from_string(metadata.crs)
    expected: dict[str, tuple[int, str]] = {
        DSM_FILENAME: (1, "float32"),
        DTM_FILENAME: (1, "float32"),
        LANDCOVER_FILENAME: (1, "uint8"),
        CANOPY_FILENAME: (1, "uint8"),
        BLOCKER_CLASS_FILENAME: (metadata.horizon.sectors, "uint8"),
    }
    for cube in (HORIZON_FILENAME, *_ANGLE_CUBES):
        if (directory / cube).exists():
            expected[cube] = (metadata.horizon.sectors, "uint8")
    for single in (TREE_INVENTORY_FILENAME, LEAF_HABIT_FILENAME):
        if (directory / single).exists():
            expected[single] = (1, "uint8")
    problems: list[str] = []
    for name, (bands, dtype) in expected.items():
        with rasterio.open(directory / name) as src:
            if src.shape != (rows, cols):
                problems.append(f"{name}: shape {src.shape} != {(rows, cols)}")
            if src.count != bands:
                problems.append(f"{name}: {src.count} bands != {bands}")
            if set(src.dtypes) != {dtype}:
                problems.append(f"{name}: dtype {src.dtypes[0]} != {dtype}")
            if src.transform != transform:
                problems.append(f"{name}: transform mismatch")
            if src.crs != crs:
                problems.append(f"{name}: crs {src.crs} != {crs}")
            if name in (*_ANGLE_CUBES, HORIZON_FILENAME) and "angle_max_deg" not in src.tags():
                problems.append(f"{name}: missing angle_max_deg tag")
    return CheckResult("layout", "; ".join(problems) or None)


def _check_horizon_noveg(directory: Path, metadata: BuildMetadata, window_size: int) -> CheckResult:
    """The vegetation-free cube against the full one, band by band.

    Two facts hold by construction and a storage failure breaks both:

    - Felling trees can only open the sky, never close it, so the
      vegetation-free angle never exceeds the full one.
    - Where a *building* won the sector, felling changes nothing at all: the
      winning cell keeps its height, so the two angles are the same number.

    A cube that lost bands scores massively on the first check (zeros against
    real angles pass) and on the second (zeros where a building blocks).
    """
    rows, cols = grid_shape(metadata.bbox, metadata.resolution_m)
    above = 0
    building_mismatch = 0
    with (
        rasterio.open(directory / HORIZON_FILENAME) as horizon,
        rasterio.open(directory / HORIZON_NOVEG_FILENAME) as noveg,
        rasterio.open(directory / BLOCKER_CLASS_FILENAME) as blocker,
    ):
        for window in _windows(rows, cols, window_size):
            full = horizon.read(window=window).astype(np.int16)
            free = noveg.read(window=window).astype(np.int16)
            classes = blocker.read(window=window)
            above += int((free > full + QUANTUM_TOLERANCE).sum())
            by_building = classes == Landcover.BUILDING
            building_mismatch += int(
                (by_building & (np.abs(full - free) > QUANTUM_TOLERANCE)).sum()
            )
    problems: list[str] = []
    if above:
        problems.append(f"{above} px where the vegetation-free horizon is above the full one")
    if building_mismatch:
        problems.append(
            f"{building_mismatch} px blocked by a building where the two horizons disagree"
        )
    return CheckResult("horizon-noveg invariant", "; ".join(problems) or None)


def _check_horizon_blocker(
    directory: Path, metadata: BuildMetadata, window_size: int
) -> CheckResult:
    """The angle/class invariant, accumulated per band over the whole raster.

    Against the cube the classes belong to: the full horizon in the legacy
    layout, the vegetation-free one in the layout by cause.
    """
    rows, cols = grid_shape(metadata.bbox, metadata.resolution_m)
    no_blocker = metadata.no_blocker_value
    sky_with_blocker = 0
    zero_with_blocker = np.zeros(metadata.horizon.sectors, dtype=np.int64)
    with (
        rasterio.open(horizon_anchor(directory)) as horizon,
        rasterio.open(directory / BLOCKER_CLASS_FILENAME) as blocker,
    ):
        for window in _windows(rows, cols, window_size):
            angles = horizon.read(window=window)
            classes = blocker.read(window=window)
            sky_with_blocker += int(((angles > 0) & (classes == no_blocker)).sum())
            zero_with_blocker += ((angles == 0) & (classes != no_blocker)).sum(axis=(1, 2))
    problems: list[str] = []
    if sky_with_blocker:
        problems.append(f"{sky_with_blocker} px with angle > 0 but blocker == {no_blocker}")
    # Against the pixels that were computed, not against the grid: an area
    # covering a fifth of its bbox would otherwise divide by five times the
    # population and dilute the detector to uselessness.
    computed = metadata.coverage.covered_px if metadata.coverage is not None else rows * cols
    fractions = zero_with_blocker / float(computed)
    worst = int(fractions.argmax())
    if fractions[worst] > Q0_BLOCKER_MAX_FRACTION:
        bad = int((fractions > Q0_BLOCKER_MAX_FRACTION).sum())
        problems.append(
            f"{bad} band(s) with angle == 0 but a real blocker class beyond "
            f"{Q0_BLOCKER_MAX_FRACTION:.0%} of pixels (worst: band {worst + 1}, "
            f"{fractions[worst]:.0%}) -- the horizon cube likely lost data"
        )
    return CheckResult("horizon-blocker invariant", "; ".join(problems) or None)


def _check_coverage(directory: Path, metadata: BuildMetadata, window_size: int) -> CheckResult:
    """Outside the computation area, the cubes say nothing at all.

    The one check that cannot be derived from the others: a pixel outside the
    area must be angle 0 with class ``NO_BLOCKER`` in both cubes. Any other
    value there is a leak from a masking bug, and it would be read downstream
    as a real, confident answer about a pixel the build never computed.

    Also pins the mask against the metadata's own count, which is what
    ``_check_horizon_blocker`` divides by.
    """
    rows, cols = grid_shape(metadata.bbox, metadata.resolution_m)
    no_blocker = metadata.no_blocker_value
    leaked_angle = 0
    leaked_class = 0
    covered = 0
    anchor = horizon_anchor(directory)
    extra_cubes = [
        name for name in _ANGLE_CUBES if name != anchor.name and (directory / name).exists()
    ]
    with (
        rasterio.open(directory / COVERAGE_FILENAME) as coverage,
        rasterio.open(anchor) as horizon,
        rasterio.open(directory / BLOCKER_CLASS_FILENAME) as blocker,
    ):
        if (int(coverage.height), int(coverage.width)) != (rows, cols):
            return CheckResult(
                "coverage",
                f"{COVERAGE_FILENAME} is {coverage.height}x{coverage.width}, "
                f"expected {rows}x{cols}",
            )
        others = [rasterio.open(directory / name) for name in extra_cubes]
        try:
            for window in _windows(rows, cols, window_size):
                outside = coverage.read(1, window=window) == 0
                covered += int((~outside).sum())
                if not outside.any():
                    continue
                # One count per pixel, not per cube: a leak usually shows in
                # both horizons at once and a doubled number reads as two bugs.
                leak = horizon.read(window=window)[:, outside].any(axis=0)
                for other in others:
                    leak |= other.read(window=window)[:, outside].any(axis=0)
                leaked_angle += int(leak.sum())
                leaked_class += int(
                    (blocker.read(window=window)[:, outside] != no_blocker).any(axis=0).sum()
                )
        finally:
            for other in others:
                other.close()

    problems: list[str] = []
    if covered == 0:
        problems.append(f"{COVERAGE_FILENAME} covers no pixel at all")
    if leaked_angle:
        problems.append(f"{leaked_angle} px outside the area with a horizon angle above 0")
    if leaked_class:
        problems.append(f"{leaked_class} px outside the area with a blocker class set")
    if metadata.coverage is not None and metadata.coverage.covered_px != covered:
        problems.append(
            f"metadata says {metadata.coverage.covered_px} covered px, "
            f"{COVERAGE_FILENAME} has {covered}"
        )
    return CheckResult("coverage", "; ".join(problems) or None)


def _check_horizon_by_habit(
    directory: Path, metadata: BuildMetadata, window_size: int
) -> CheckResult:
    """The habit raster, and the full horizon as the maximum of the three when it exists.

    Two facts about the habit raster hold in every directory by cause: only
    vegetation has a habit, and all of it does; and a deciduous cell inside
    the grid means the deciduous cube must exist (its absence is only
    legitimate when the sweep found no deciduous cell).

    Where ``horizon.tif`` also exists (a directory of the transition), it must
    be the maximum of the vegetation-free, evergreen and deciduous horizons
    with no slack: exact by construction (``shade_pipeline.horizon.SweptCubes``),
    so a single disagreeing cell is corruption, not noise.
    """
    rows, cols = grid_shape(metadata.bbox, metadata.resolution_m)
    has_deciduous_cube = (directory / HORIZON_DECIDUOUS_FILENAME).exists()
    has_full = (directory / HORIZON_FILENAME).exists()
    off = 0
    habit_off_vegetation = 0
    vegetation_without_habit = 0
    deciduous_cells = 0
    with (
        rasterio.open(directory / HORIZON_NOVEG_FILENAME) as noveg,
        rasterio.open(directory / HORIZON_EVERGREEN_FILENAME) as evergreen,
        rasterio.open(directory / LEAF_HABIT_FILENAME) as habit_src,
        rasterio.open(directory / LANDCOVER_FILENAME) as landcover_src,
    ):
        horizon = rasterio.open(directory / HORIZON_FILENAME) if has_full else None
        deciduous = (
            rasterio.open(directory / HORIZON_DECIDUOUS_FILENAME)
            if has_deciduous_cube and has_full
            else None
        )
        try:
            for window in _windows(rows, cols, window_size):
                if horizon is not None:
                    expected = np.maximum(noveg.read(window=window), evergreen.read(window=window))
                    if deciduous is not None:
                        np.maximum(expected, deciduous.read(window=window), out=expected)
                    off += int((horizon.read(window=window) != expected).any(axis=0).sum())
                habit = habit_src.read(1, window=window)
                vegetation = landcover_src.read(1, window=window) == Landcover.VEGETATION
                habit_off_vegetation += int(((habit != LeafHabit.NONE) & ~vegetation).sum())
                vegetation_without_habit += int(((habit == LeafHabit.NONE) & vegetation).sum())
                deciduous_cells += int((habit == LeafHabit.DECIDUOUS).sum())
        finally:
            for opened in (horizon, deciduous):
                if opened is not None:
                    opened.close()
    problems: list[str] = []
    if off:
        problems.append(
            f"{off} px where the full horizon is not the maximum of the vegetation-free, "
            "evergreen and deciduous ones -- a cube lost data"
        )
    if habit_off_vegetation:
        problems.append(f"{habit_off_vegetation} px with a leaf habit but no vegetation")
    if vegetation_without_habit:
        problems.append(f"{vegetation_without_habit} px of vegetation with no leaf habit")
    if deciduous_cells and not has_deciduous_cube:
        problems.append(f"{deciduous_cells} deciduous px but no {HORIZON_DECIDUOUS_FILENAME}")
    return CheckResult("horizon by habit", "; ".join(problems) or None)


def _check_band_continuity(
    directory: Path, metadata: BuildMetadata, window_size: int
) -> CheckResult:
    """No angle cube has a band that falls out of line with its two neighbours.

    The mean of every band over the computed pixels, then each band against
    the mean of the bands on either side (sectors wrap: the last neighbours
    the first). A storage failure that zeroes a band leaves it at 0 between
    two that are not; a healthy band never drops to a tenth of its
    neighbours, because a skyline is continuous in azimuth. See
    :data:`LOST_BAND_RATIO` and :data:`LOST_BAND_FLOOR` for the thresholds.

    Run on every angle cube present, but it only matters for the ones no
    other check reads: the tree cubes of a directory by cause.
    """
    rows, cols = grid_shape(metadata.bbox, metadata.resolution_m)
    sectors = metadata.horizon.sectors
    computed = metadata.coverage.covered_px if metadata.coverage is not None else rows * cols
    problems: list[str] = []
    for name in (HORIZON_FILENAME, *_ANGLE_CUBES):
        if not (directory / name).exists():
            continue
        sums = np.zeros(sectors, dtype=np.float64)
        with rasterio.open(directory / name) as cube:
            for window in _windows(rows, cols, window_size):
                sums += cube.read(window=window).sum(axis=(1, 2), dtype=np.float64)
        means = sums / float(computed)
        neighbours = (np.roll(means, 1) + np.roll(means, -1)) / 2.0
        lost = (neighbours >= LOST_BAND_FLOOR) & (means < LOST_BAND_RATIO * neighbours)
        if lost.any():
            bands = ", ".join(str(int(band) + 1) for band in np.flatnonzero(lost))
            problems.append(
                f"{name}: band(s) {bands} far below their neighbours -- the cube likely lost data"
            )
    return CheckResult("band continuity", "; ".join(problems) or None)


def _check_tree_corroboration(directory: Path, metadata: BuildMetadata) -> CheckResult:
    """The canopy mask against the city's own tree inventory.

    The only check in this module that consults something outside the build:
    every other one proves the artifacts agree with themselves, and a
    classifier that calls an awning a tree keeps them perfectly consistent
    while it does so. It is also the only one that reads whole rasters rather
    than 512 px windows, because connected components have no windowed form --
    see :func:`shade_pipeline.trees.corroborated_area` for what that buys and
    what it costs.
    """
    rows, cols = grid_shape(metadata.bbox, metadata.resolution_m)
    with (
        rasterio.open(directory / CANOPY_FILENAME) as canopy_src,
        rasterio.open(directory / TREE_INVENTORY_FILENAME) as zones_src,
    ):
        if (int(zones_src.height), int(zones_src.width)) != (rows, cols):
            return CheckResult(
                "tree corroboration",
                f"{TREE_INVENTORY_FILENAME} is {zones_src.height}x{zones_src.width}, "
                f"expected {rows}x{cols}",
            )
        corroborated, judged = corroborated_area(canopy_src.read(1) != 0, zones_src.read(1))

    problems: list[str] = []
    if judged == 0:
        problems.append("no crown falls on surveyed ground; is the inventory bbox right?")
    else:
        fraction = corroborated / judged
        if fraction < TREE_CORROBORATION_MIN:
            problems.append(
                f"only {fraction:.0%} of the {judged:,} px of crown on surveyed ground "
                f"reaches a catalogued tree, below {TREE_CORROBORATION_MIN:.0%} -- "
                "the canopy mask is painting something that is not vegetation"
            )
    recorded = metadata.tree_inventory
    if recorded is not None and (recorded.corroborated_px, recorded.judged_px) != (
        corroborated,
        judged,
    ):
        problems.append(
            f"metadata says {recorded.corroborated_px}/{recorded.judged_px} corroborated, "
            f"the rasters say {corroborated}/{judged}"
        )
    return CheckResult("tree corroboration", "; ".join(problems) or None)


def _check_elevation(directory: Path, metadata: BuildMetadata, window_size: int) -> CheckResult:
    """DTM has no NaN and DSM never dips below it (both hold by construction)."""
    rows, cols = grid_shape(metadata.bbox, metadata.resolution_m)
    nan_dsm = 0
    nan_dtm = 0
    below = 0
    with (
        rasterio.open(directory / DSM_FILENAME) as dsm_src,
        rasterio.open(directory / DTM_FILENAME) as dtm_src,
    ):
        for window in _windows(rows, cols, window_size):
            dsm = dsm_src.read([1], window=window)[0]
            dtm = dtm_src.read([1], window=window)[0]
            nan_dsm += int(np.isnan(dsm).sum())
            nan_dtm += int(np.isnan(dtm).sum())
            below += int((dsm < dtm).sum())
    problems: list[str] = []
    if nan_dsm:
        problems.append(f"{DSM_FILENAME}: {nan_dsm} NaN px")
    if nan_dtm:
        problems.append(f"{DTM_FILENAME}: {nan_dtm} NaN px")
    if below:
        problems.append(f"{below} px with dsm < dtm")
    return CheckResult("elevation sanity", "; ".join(problems) or None)


def _check_classes(directory: Path, metadata: BuildMetadata, window_size: int) -> CheckResult:
    """Categorical rasters only hold their declared values."""
    rows, cols = grid_shape(metadata.bbox, metadata.resolution_m)
    landcover_values = [int(member) for member in Landcover]
    categorical = [(CANOPY_FILENAME, [0, 1]), (LANDCOVER_FILENAME, landcover_values)]
    if (directory / TREE_INVENTORY_FILENAME).exists():
        categorical.append((TREE_INVENTORY_FILENAME, [ZONE_NONE, ZONE_DENSE, ZONE_NEAR]))
    if (directory / LEAF_HABIT_FILENAME).exists():
        categorical.append((LEAF_HABIT_FILENAME, [int(member) for member in LeafHabit]))
    problems: list[str] = []
    for name, allowed in categorical:
        bad = 0
        with rasterio.open(directory / name) as src:
            for window in _windows(rows, cols, window_size):
                data = src.read([1], window=window)[0]
                bad += int((~np.isin(data, allowed)).sum())
        if bad:
            problems.append(f"{name}: {bad} px outside {allowed}")
    return CheckResult("class values", "; ".join(problems) or None)


def verify_artifacts(
    artifact_dir: str | Path,
    *,
    window_size: int = WINDOW_SIZE,
    progress: Callable[[str], None] | None = None,
) -> list[CheckResult]:
    """Run every check against an artifact directory; never raises on findings.

    Returns one :class:`CheckResult` per check. Metadata or missing-file
    failures end the run early: the remaining checks derive their
    expectations (shape, band count, no-blocker value) from the metadata.
    """
    echo = progress if progress is not None else lambda _message: None
    directory = Path(artifact_dir)
    try:
        metadata = load_metadata(directory)
    except (OSError, ValueError) as exc:
        return [CheckResult("metadata", f"{METADATA_FILENAME}: {exc}")]
    results = [CheckResult("metadata")]

    required = (
        ARTIFACT_FILENAMES
        if (directory / HORIZON_FILENAME).exists()
        else (*ARTIFACT_FILENAMES, *BY_CAUSE_REQUIRED)
    )
    missing = [name for name in required if not (directory / name).exists()]
    if missing:
        results.append(CheckResult("files", f"missing: {', '.join(missing)}"))
        return results
    results.append(CheckResult("files"))

    echo("verifying layout")
    layout = _check_layout(directory, metadata)
    results.append(layout)
    if not layout.passed:
        # Windowed checks assume the metadata grid; do not read a raster
        # whose shape already disagrees with it.
        return results

    echo("verifying horizon-blocker invariant")
    results.append(_check_horizon_blocker(directory, metadata, window_size))
    if all((directory / name).exists() for name in (HORIZON_FILENAME, HORIZON_NOVEG_FILENAME)):
        echo("verifying horizon-noveg invariant")
        results.append(_check_horizon_noveg(directory, metadata, window_size))
    if all(
        (directory / name).exists()
        for name in (HORIZON_NOVEG_FILENAME, HORIZON_EVERGREEN_FILENAME, LEAF_HABIT_FILENAME)
    ):
        echo("verifying horizons by habit")
        results.append(_check_horizon_by_habit(directory, metadata, window_size))
    echo("verifying band continuity")
    results.append(_check_band_continuity(directory, metadata, window_size))
    if (directory / COVERAGE_FILENAME).exists():
        echo("verifying computation area")
        results.append(_check_coverage(directory, metadata, window_size))
    if (directory / TREE_INVENTORY_FILENAME).exists():
        echo("verifying canopy against the tree inventory")
        results.append(_check_tree_corroboration(directory, metadata))
    echo("verifying elevation rasters")
    results.append(_check_elevation(directory, metadata, window_size))
    echo("verifying class rasters")
    results.append(_check_classes(directory, metadata, window_size))
    return results


def format_report(results: list[CheckResult]) -> str:
    lines = [
        f"{'ok  ' if result.passed else 'FAIL'} {result.name}"
        + (f": {result.failure}" if result.failure else "")
        for result in results
    ]
    passed = sum(1 for result in results if result.passed)
    lines.append(f"{passed}/{len(results)} checks passed")
    return "\n".join(lines)


def ensure_verified(
    artifact_dir: str | Path,
    *,
    window_size: int = WINDOW_SIZE,
    progress: Callable[[str], None] | None = None,
) -> None:
    """Raise :class:`VerificationError` unless every check passes."""
    results = verify_artifacts(artifact_dir, window_size=window_size, progress=progress)
    failures = [result for result in results if not result.passed]
    if failures:
        raise VerificationError(
            "artifact verification failed: "
            + "; ".join(f"[{result.name}] {result.failure}" for result in failures)
        )
