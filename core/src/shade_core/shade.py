"""Shade engine: combine sun position and horizon into a verdict.

The core rule is one comparison -- a point is shaded when the sun sits below
that pixel's horizon toward the sun's azimuth::

    shade = sun.elevation < horizon(sun.azimuth)

Two refinements around it:

- **Day/night vs sun/shade**: elevation <= 0 means the sun is below the
  *astronomical* horizon (night) -- a different question from "is it below
  this pixel's *local* skyline" (shade).
- **Under a canopy the horizon lies**: the horizon is computed from street
  level, but a pixel whose landcover says "vegetation overhead" is shaded by
  that very canopy whenever the sun is up (opaque-canopy MVP assumption; what
  it costs is measured and worded in :data:`OPAQUE_CANOPY_CAVEAT`).

Shade *type* asks which obstacle blocks the sun. The reference answer
ray-marches from the observer toward the sun's azimuth until the first pixel
whose top edge reaches above the sun's elevation, then reads its landcover
class. Whether production uses this ray-march over COG windows or a
precomputed per-sector class raster is an open phase-2 decision.

Naming the winner is not the same as asking *what would still be shade
without it*: a wall and a crown often cover the same pixel and the argmax
picks one by centimetres. So a scene can carry a second horizon built over a
vegetation-free surface, and a pixel whose blocker is a crown but whose sky is
closed by a building anyway comes back as :attr:`ShadeType.BOTH`.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, tzinfo
from enum import IntEnum, StrEnum
from typing import Final

import numpy as np
import numpy.typing as npt

from shade_core.horizon import HorizonGrid
from shade_core.raycast import ray_cells
from shade_core.solar import SunPosition, sun_positions_for_day


class Landcover(IntEnum):
    """Raster classes derived from LiDAR point classification (stored uint8)."""

    GROUND = 0
    VEGETATION = 1
    BUILDING = 2


class LeafHabit(IntEnum):
    """Whether a vegetation cell keeps its leaves all year (``leaf_habit.tif``, uint8).

    ``NONE`` is every cell that is not vegetation. See
    ``shade_pipeline.leafhabit`` for where the habit comes from and
    ``shade-docs: learning/habito-foliar-y-fenologia.md`` for what it means.
    """

    NONE = 0
    EVERGREEN = 1
    DECIDUOUS = 2


NO_BLOCKER: Final = 255
"""Sector-class value meaning open sky: nothing raises this sector's horizon."""

OPAQUE_CANOPY_CAVEAT: Final = (
    "Crowns are modelled as opaque all year round: under a deciduous tree in "
    "winter this point is likely in the sun, not in the shade."
)
"""What the opaque-canopy assumption costs, in words, for callers to pass on.

The assumption belongs to the model and not to any city, so it lives here next
to the rule that produces it -- :func:`is_shaded` returns SHADE under ``canopy``
without consulting the horizon at all.

Measured on montilla-test (shade-docs: learning/la-copa-entra-dos-veces.md): on
the winter solstice, under a crown, the engine promises shade for all 9.5 hours
of daylight where the vegetation-free skyline would give 2.7. How much of that
is wrong depends on the deciduous fraction of the city's canopy, which the
engine does not know -- hence a caveat and not a correction.

It applies exactly where the vegetation is the only thing holding the shade,
i.e. :attr:`ShadeType.VEGETATION`. Under :attr:`ShadeType.BOTH` the skyline
shades the point anyway and saying this would be noise.

Since fase 14 it is the caveat of the artifacts built *before* the skylines by
cause, which still serve until every city is rebuilt; a scene by cause carries
:data:`LEAF_HABIT_CAVEAT` instead.
"""

LEAF_HABIT_CAVEAT: Final = (
    "Crowns are modelled as opaque while in leaf. Deciduous trees drop their "
    "leaves on the city's leaf calendar, but only where its tree inventory "
    "names them: any other crown is taken as evergreen, and may be bare in "
    "winter."
)
"""What is left of the opaque-canopy assumption once the leaves follow the date.

A scene by cause (fase 14, ADR-034) lets the sun through a deciduous crown
outside the leaf calendar, so the winter error :data:`OPAQUE_CANOPY_CAVEAT`
warned about is gone where the inventory reaches. Three things remain, and the
caveat names them because none of them shows on the map:

- a crown in leaf is opaque, where a real one lets some light through;
- the calendar is binary and the same for every species of the city;
- a crown with no inventoried tree within reach of it, and every crown of a
  city without an inventory, is evergreen by declared default: there, a plane
  tree in January still shades.

Same rule as the other caveat: only under :attr:`ShadeType.VEGETATION`.
"""

CANOPY_TRANSMITTANCE: Final = 0.2
"""Share of the direct sun a crown in leaf lets through, for walked distances.

**What it is.** The transmittance of a canopy, tau, is the fraction of the
direct beam that reaches the ground under it: light that slips through the
gaps between leaves and branches, the dappled light of a tree-lined street.
Its complement, 1 - tau, is the share a crown actually blocks. Field values
for the direct beam run from about 0.1-0.2 under a dense crown (a plane tree
in summer) to 0.3 and more under a sparse one (fase 13 audit; see
``shade-docs: learning/transmitancia-de-copa.md``).

**Why the engine needs it.** The skylines are built from the 1 m surface
model, where any cell with a canopy return is a solid block: the crown is
opaque, and the mask fills its small holes on top. A point verdict can live
with that -- "in the shade of a tree" is a category, and the caveat says
so. A walk cannot: a route that runs 5.5 km under crowns at noon came out at
86% shade (fase 15, Vela -> Francesc Layret, 14 July 14:00), and the
shade-seeking router chases exactly those metres. So the routes count a
metre in tree shade as tau of a metre in the sun, in their cost and in the
"effective sun" they report::

    effective_sun = sun + tau * tree_shade

Building and terrain shade stay at zero: a wall lets nothing through.

**Why one global number.** The fractions per edge do not say which species
cast them, and a per-city value in the YAML would mark every artifact stale,
because the chain fingerprints the YAML bytes. 0.2 is the dense end of the
range, which is the crown that matters on a street. A porosity per cell from
the LiDAR (the share of pulses that reach the ground under the crown) is the
real fix, and it is in the backlog.
"""


class ShadeState(StrEnum):
    SUN = "sun"
    SHADE = "shade"
    NIGHT = "night"


class ShadeType(StrEnum):
    BUILDING = "building"
    VEGETATION = "vegetation"
    BOTH = "both"
    """Vegetation blocks the sun here, and so would the skyline without it."""
    TERRAIN = "terrain"
    """The relief holds it: a hillside, with no building or tree in the way.

    Only scenes by cause tell it apart (fase 14): their blocker classes are
    taken on the vegetation-free surface, where the ground that raises a
    sector is the terrain itself. Before them the same shade came back
    untyped, because "ground" won the argmax of the full skyline either as a
    slope or as nothing at all.
    """


_SHADE_TYPE_BY_LANDCOVER = {
    Landcover.BUILDING: ShadeType.BUILDING,
    Landcover.VEGETATION: ShadeType.VEGETATION,
}


@dataclass(frozen=True)
class ShadeScene:
    """A place the engine can answer questions about.

    All optional arrays share the horizon grid's georeference: ``landcover``
    holds :class:`Landcover` codes, ``canopy`` marks pixels lying *under*
    vegetation, ``sector_classes`` is the pipeline's per-sector blocker
    class cube (same shape as the horizon, ``NO_BLOCKER`` = open sky), and
    ``dsm``/``dtm`` feed the reference ray-march. Shade classification uses
    ``sector_classes`` when present, else the ray-march; with neither,
    queries still work but shade comes back untyped.

    ``horizon_noveg`` is the same skyline over a surface with vegetation
    lowered to the terrain. Without it nothing breaks and nothing is ever
    typed :attr:`ShadeType.BOTH`, which is what artifacts built before the
    second cube existed get.

    ``horizon_evergreen`` and ``horizon_deciduous`` are the skylines of the
    tree columns of each leaf habit alone, and ``leaf_habit`` the
    :class:`LeafHabit` of every cell (fase 14). With the evergreen one the
    scene answers by cause (see :func:`is_shaded`); without it, the way it
    always did. A missing deciduous skyline means there is no deciduous tree
    in reach.
    """

    horizon: HorizonGrid
    landcover: npt.NDArray[np.uint8] | None = None
    canopy: npt.NDArray[np.bool_] | None = None
    dsm: npt.NDArray[np.float64] | None = None
    dtm: npt.NDArray[np.float64] | None = None
    sector_classes: npt.NDArray[np.uint8] | None = None
    horizon_noveg: HorizonGrid | None = None
    observer_height_m: float = 1.6
    horizon_evergreen: HorizonGrid | None = None
    horizon_deciduous: HorizonGrid | None = None
    leaf_habit: npt.NDArray[np.uint8] | None = None


@dataclass(frozen=True)
class ShadeResult:
    state: ShadeState
    shade_type: ShadeType | None = None


@dataclass(frozen=True)
class ShadeInterval:
    """Half-open [start, end) stretch of constant state during daylight."""

    start: datetime
    end: datetime
    state: ShadeState  # SUN or SHADE, never NIGHT
    shade_type: ShadeType | None


def is_shaded(
    scene: ShadeScene, x: float, y: float, sun: SunPosition, leaves: bool = True
) -> ShadeResult:
    """Shade verdict for a point (projected CRS meters) under a given sun.

    ``leaves`` says whether the deciduous trees have them; the caller takes it
    from the city's leaf calendar and the *date* asked about. It only matters
    for scenes with skylines by cause (:func:`_shaded_by_cause`).
    """
    if not sun.is_up:
        return ShadeResult(ShadeState.NIGHT)
    # By cause only with both skylines, as the raster path decides it
    # (``InstantSources.by_cause``): either alone is a mixed directory.
    if scene.horizon_evergreen is not None and scene.horizon_noveg is not None:
        return _shaded_by_cause(scene, x, y, sun, leaves)
    row, col = scene.horizon.rowcol(x, y)
    if scene.canopy is not None and bool(scene.canopy[row, col]):
        # Under a crown, but the wall across the street may be closing the sky
        # regardless: that is BOTH, not VEGETATION.
        under_canopy = (
            ShadeType.BOTH if holds_without_trees(scene, x, y, sun) else ShadeType.VEGETATION
        )
        return ShadeResult(ShadeState.SHADE, under_canopy)
    if sun.elevation_deg < scene.horizon.horizon_at(x, y, sun.azimuth_deg):
        return ShadeResult(ShadeState.SHADE, classify_shade(scene, x, y, sun))
    return ShadeResult(ShadeState.SUN)


def _shaded_by_cause(
    scene: ShadeScene, x: float, y: float, sun: SunPosition, leaves: bool
) -> ShadeResult:
    """The verdict from the skylines by cause: buildings and terrain, then trees.

    Three questions, each against its own skyline, interpolated in azimuth on
    its own:

    - **does the skyline without trees hold it** (``horizon_noveg``)? That is
      buildings and terrain;
    - **do the trees** -- the evergreen columns, and the deciduous ones when
      they have leaves?
    - **is the point under a crown that has leaves**? A bare deciduous crown
      lets the sun through.

    Shaded is the union. Trees and skyline together is :attr:`ShadeType.BOTH`,
    trees alone :attr:`ShadeType.VEGETATION`, and the skyline alone is typed by
    :func:`_skyline_type`: a building, the terrain, or untyped. The union of
    the separately interpolated skylines can sit a hair below the interpolated
    full one, so a few boundary pixels the full cube would call shade are sun
    here; that is the decided semantics (fase 14), the same in the raster and
    the tiles.
    """
    assert scene.horizon_evergreen is not None
    elevation, azimuth = sun.elevation_deg, sun.azimuth_deg
    row, col = scene.horizon.rowcol(x, y)
    holds = scene.horizon_noveg is not None and elevation < scene.horizon_noveg.horizon_at(
        x, y, azimuth
    )
    trees = elevation < scene.horizon_evergreen.horizon_at(x, y, azimuth) or (
        leaves
        and scene.horizon_deciduous is not None
        and elevation < scene.horizon_deciduous.horizon_at(x, y, azimuth)
    )
    if not trees and scene.canopy is not None and bool(scene.canopy[row, col]):
        # Deciduous only if the habit says so; a crown with no recorded habit
        # is the declared default, evergreen.
        deciduous = scene.leaf_habit is not None and (
            int(scene.leaf_habit[row, col]) == LeafHabit.DECIDUOUS
        )
        trees = leaves or not deciduous
    if trees:
        return ShadeResult(ShadeState.SHADE, ShadeType.BOTH if holds else ShadeType.VEGETATION)
    if holds:
        return ShadeResult(ShadeState.SHADE, _skyline_type(scene, x, y, sun))
    return ShadeResult(ShadeState.SUN)


_SKYLINE_TYPE_BY_LANDCOVER = {
    Landcover.BUILDING: ShadeType.BUILDING,
    Landcover.GROUND: ShadeType.TERRAIN,
}


def _skyline_type(scene: ShadeScene, x: float, y: float, sun: SunPosition) -> ShadeType | None:
    """What raises the vegetation-free skyline at the sun's azimuth.

    A scene by cause carries the blocker classes of the vegetation-free
    horizon (``blocker_class.tif`` since ADR-034), so the answer is one lookup
    at the contributing sector *of that horizon*: a building, the ground --
    which on a surface with every crown felled is the relief -- or nothing.
    "Nothing" is a skyline at 0 deg in that sector, which with the sun up only
    happens on the interpolation's edge; it stays untyped, as does a scene
    with no classes at all.
    """
    if scene.sector_classes is None or scene.horizon_noveg is None:
        return None
    grid = scene.horizon_noveg
    row, col = grid.rowcol(x, y)
    sector = _contributing_sector(grid, x, y, sun.azimuth_deg)
    value = int(scene.sector_classes[sector, row, col])
    if value == NO_BLOCKER:
        return None
    return _SKYLINE_TYPE_BY_LANDCOVER.get(Landcover(value))


def holds_without_trees(scene: ShadeScene, x: float, y: float, sun: SunPosition) -> bool:
    """Would the sun still be blocked here with every crown felled?

    False whenever the scene has no vegetation-free horizon: never claim a
    counterfactual the artifacts cannot support.
    """
    if scene.horizon_noveg is None:
        return False
    return sun.elevation_deg < scene.horizon_noveg.horizon_at(x, y, sun.azimuth_deg)


def caveats_for(shade_types: Iterable[ShadeType | None], *, by_cause: bool = False) -> list[str]:
    """Model caveats that bear on these verdicts, ready to hand to a caller.

    One caveat about the crowns, and only when the vegetation is the whole
    reason for the shade. Under :attr:`ShadeType.BOTH` the skyline closes the
    sky anyway, so the caveat cannot change the verdict and saying it would
    train readers to skip the field. Which one depends on the scene:
    :data:`LEAF_HABIT_CAVEAT` when it answers by cause (``by_cause``), the old
    :data:`OPAQUE_CANOPY_CAVEAT` for the artifacts built before.

    Takes an iterable so a whole day's intervals ask the same question a single
    instant does.
    """
    if any(shade_type is ShadeType.VEGETATION for shade_type in shade_types):
        return [LEAF_HABIT_CAVEAT if by_cause else OPAQUE_CANOPY_CAVEAT]
    return []


def classify_shade(scene: ShadeScene, x: float, y: float, sun: SunPosition) -> ShadeType | None:
    """What casts the shade here, and would it hold without the trees?

    Names the blocker (below), then promotes ``VEGETATION`` to
    :attr:`ShadeType.BOTH` when the vegetation-free horizon closes the sky at
    this azimuth too. ``BUILDING`` needs no such check: if a building won the
    argmax, the vegetation-free skyline reaches at least that angle by
    construction.
    """
    shade_type = _blocker_type(scene, x, y, sun)
    if shade_type is ShadeType.VEGETATION and holds_without_trees(scene, x, y, sun):
        return ShadeType.BOTH
    return shade_type


def _blocker_type(scene: ShadeScene, x: float, y: float, sun: SunPosition) -> ShadeType | None:
    """Which obstacle wins the sun's azimuth? Two strategies, picked by the scene.

    **Per-sector blocker classes** (the production artifact): the pipeline's
    horizon sweep already recorded which landcover class produced each
    sector's max angle, so the answer is one lookup at the *contributing
    sector* -- of the two sectors flanking the sun's azimuth, the one whose
    skyline drove the interpolated shade verdict.

    **Reference ray-march** (needs dsm + dtm + landcover): walk from the
    observer's eye (DTM + observer height) toward the sun's azimuth; the
    first pixel whose surface top subtends an angle >= the sun's elevation
    is the blocker. Near shade boundaries the exact ray can find nothing
    even though the interpolated horizon says shade (azimuth interpolation
    smears obstacle edges by up to half a sector, ~2.8 degrees at 64), so it
    falls back to re-marching along the contributing sector's azimuth.

    Returns None when the scene lacks the needed arrays, or when the blocker
    is bare ground / open sky / beyond the grid.
    """
    grid = scene.horizon
    if scene.sector_classes is not None:
        row, col = grid.rowcol(x, y)
        sector = _contributing_sector(grid, x, y, sun.azimuth_deg)
        value = int(scene.sector_classes[sector, row, col])
        if value == NO_BLOCKER:
            return None
        return _SHADE_TYPE_BY_LANDCOVER.get(Landcover(value))
    if scene.dsm is None or scene.dtm is None or scene.landcover is None:
        return None
    row, col = grid.rowcol(x, y)
    observer_z = float(scene.dtm[row, col]) + scene.observer_height_m

    blocker = _ray_march_blocker(scene, x, y, sun.azimuth_deg, sun.elevation_deg, observer_z)
    if blocker is not None:
        return blocker
    sector_width = 360.0 / grid.sectors
    contributing = _contributing_sector(grid, x, y, sun.azimuth_deg)
    return _ray_march_blocker(
        scene, x, y, contributing * sector_width, sun.elevation_deg, observer_z
    )


def _contributing_sector(grid: HorizonGrid, x: float, y: float, azimuth_deg: float) -> int:
    """Of the two sectors flanking ``azimuth_deg``, the one with the higher skyline."""
    profile = grid.profile_at(x, y)
    sector_width = 360.0 / grid.sectors
    lower = int((azimuth_deg % 360.0) / sector_width) % grid.sectors
    upper = (lower + 1) % grid.sectors
    return lower if profile[lower] >= profile[upper] else upper


def _ray_march_blocker(
    scene: ShadeScene,
    x: float,
    y: float,
    azimuth_deg: float,
    elevation_deg: float,
    observer_z: float,
) -> ShadeType | None:
    assert scene.dsm is not None and scene.landcover is not None
    grid = scene.horizon
    rows, cols = scene.dsm.shape
    row, col = grid.rowcol(x, y)
    # The cells the ray really crosses, each at the distance it is entered --
    # the same convention as the sweep and the oracle (ADR-027). Marching a
    # fixed step instead would both skip cells the ray goes through and put
    # them at the wrong distance. The radius is the grid's diagonal, so the
    # walk ends by leaving the block, exactly as the old loop did.
    reach = math.hypot(rows, cols) * grid.resolution_m
    for d_row, d_col, distance, _exit in ray_cells(azimuth_deg, reach, grid.resolution_m):
        r, c = row + d_row, col + d_col
        if not (0 <= r < rows and 0 <= c < cols):
            return None
        angle = math.degrees(math.atan2(float(scene.dsm[r, c]) - observer_z, distance))
        if angle >= elevation_deg:
            return _SHADE_TYPE_BY_LANDCOVER.get(Landcover(int(scene.landcover[r, c])))
    return None


def shade_timeline(
    scene: ShadeScene,
    x: float,
    y: float,
    lat: float,
    lon: float,
    day: date,
    tz: tzinfo | str,
    step_minutes: int = 5,
    leaves: bool = True,
) -> list[ShadeInterval]:
    """Sun/shade intervals across one local calendar day, daylight only.

    Sweeps the day's sun positions every ``step_minutes`` and merges
    consecutive samples with the same (state, shade_type) into intervals.
    Consecutive intervals share their boundary exactly; boundary times are
    accurate to one step (bisection refinement is a future improvement if
    field validation asks for it). Night is not part of the result: the
    first interval starts at the first sample with the sun up.
    """
    samples = sun_positions_for_day(lat, lon, day, tz, step_minutes)
    intervals: list[ShadeInterval] = []
    current: tuple[datetime, ShadeState, ShadeType | None] | None = None

    def close(end: datetime) -> None:
        nonlocal current
        if current is not None:
            start, state, shade_type = current
            intervals.append(ShadeInterval(start, end, state, shade_type))
            current = None

    for when, sun in samples:
        result = is_shaded(scene, x, y, sun, leaves)
        if result.state is ShadeState.NIGHT:
            close(when)
            continue
        if current is not None and (current[1], current[2]) == (result.state, result.shade_type):
            continue
        close(when)
        current = (when, result.state, result.shade_type)
    close(samples[-1][0] + timedelta(minutes=step_minutes))
    return intervals
