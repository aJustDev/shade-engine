"""The sector-class strategy must agree with the reference ray-march.

Both scenes share the *same* (quantized, dequantized) horizon grid so every
shade verdict is identical by construction; what is under test is that the
blocker-class artifact attributes each shaded sample to the same shade type
the ray-march derives from the elevation models.
"""

from datetime import date

import numpy as np
import pytest

import synthetic
from shade_core.horizon import HorizonGrid
from shade_core.shade import (
    LEAF_HABIT_CAVEAT,
    NO_BLOCKER,
    OPAQUE_CANOPY_CAVEAT,
    Landcover,
    LeafHabit,
    ShadeScene,
    ShadeState,
    ShadeType,
    caveats_for,
    is_shaded,
)
from shade_core.solar import SunPosition, sun_positions_for_day
from shade_pipeline.horizon import HorizonParams, compute_horizon_tiled

CORDOBA_LAT, CORDOBA_LON = 37.88, -4.78
NEAR = (synthetic.QUERY_X, synthetic.CUBE_NORTH_WALL_Y + 10.0)
WEST = (40.5, 40.5)  # west of the cube: shaded in the morning instead of noon

MIDDAY = SunPosition(azimuth_deg=180.0, elevation_deg=30.0)
POINT = (1.5, 1.5)


def _flat_grid(angle_deg: float) -> HorizonGrid:
    """A 3x3 scene whose skyline is the same angle in every sector.

    Uniform on purpose: with no variation between sectors the azimuth
    interpolation is a no-op, so each test states exactly one thing.
    """
    return HorizonGrid(
        angles_deg=np.full((64, 3, 3), angle_deg, dtype=np.float32),
        resolution_m=1.0,
        origin=(0.0, 3.0),
    )


def _crown_scene(
    horizon_deg: float, noveg_deg: float | None, *, canopy: bool = False
) -> ShadeScene:
    """A pixel whose blocker is a crown, over a skyline of the caller's choosing."""
    return ShadeScene(
        horizon=_flat_grid(horizon_deg),
        sector_classes=np.full((64, 3, 3), Landcover.VEGETATION, dtype=np.uint8),
        canopy=np.full((3, 3), canopy, dtype=np.bool_),
        horizon_noveg=None if noveg_deg is None else _flat_grid(noveg_deg),
    )


def test_crown_over_a_closed_sky_is_both() -> None:
    """The wall behind the tree would shade this pixel anyway."""
    result = is_shaded(_crown_scene(60.0, 40.0), *POINT, MIDDAY)
    assert result.state is ShadeState.SHADE
    assert result.shade_type is ShadeType.BOTH


def test_crown_over_an_open_sky_is_vegetation() -> None:
    """Fell this one and the sun reaches the ground."""
    result = is_shaded(_crown_scene(60.0, 20.0), *POINT, MIDDAY)
    assert result.shade_type is ShadeType.VEGETATION


def test_without_the_second_horizon_nothing_is_both() -> None:
    """Artifacts predating the cube keep answering exactly what they used to."""
    result = is_shaded(_crown_scene(60.0, None), *POINT, MIDDAY)
    assert result.shade_type is ShadeType.VEGETATION


def test_under_canopy_inside_a_shadow_is_both() -> None:
    """Canopy short-circuits the horizon, but not the counterfactual."""
    result = is_shaded(_crown_scene(0.0, 40.0, canopy=True), *POINT, MIDDAY)
    assert result.state is ShadeState.SHADE
    assert result.shade_type is ShadeType.BOTH


def test_under_canopy_in_the_open_is_vegetation() -> None:
    result = is_shaded(_crown_scene(0.0, 0.0, canopy=True), *POINT, MIDDAY)
    assert result.shade_type is ShadeType.VEGETATION


def _cause_scene(
    *,
    noveg: float,
    evergreen: float,
    deciduous: float | None = None,
    crown: int | None = None,
    blocker: int = Landcover.BUILDING,
) -> ShadeScene:
    """A pixel answered by cause (fase 14): one flat skyline per obstacle class.

    ``crown`` puts the pixel under a crown of that :class:`LeafHabit`.
    """
    return ShadeScene(
        horizon=_flat_grid(max(noveg, evergreen, deciduous or 0.0)),
        sector_classes=np.full((64, 3, 3), blocker, dtype=np.uint8),
        canopy=np.full((3, 3), crown is not None, dtype=np.bool_),
        horizon_noveg=_flat_grid(noveg),
        horizon_evergreen=_flat_grid(evergreen),
        horizon_deciduous=None if deciduous is None else _flat_grid(deciduous),
        leaf_habit=np.full((3, 3), crown or LeafHabit.NONE, dtype=np.uint8),
    )


def test_by_cause_trees_and_skyline_together_are_both() -> None:
    result = is_shaded(_cause_scene(noveg=40.0, evergreen=35.0), *POINT, MIDDAY)
    assert (result.state, result.shade_type) == (ShadeState.SHADE, ShadeType.BOTH)


def test_by_cause_a_tree_lower_than_the_wall_still_counts() -> None:
    """What the trees layer lost until fase 14: the argmax would name the wall."""
    scene = _cause_scene(noveg=60.0, evergreen=31.0)
    assert is_shaded(scene, *POINT, MIDDAY).shade_type is ShadeType.BOTH


def test_by_cause_trees_alone_are_vegetation_and_a_skyline_alone_is_its_blocker() -> None:
    trees = is_shaded(_cause_scene(noveg=10.0, evergreen=35.0), *POINT, MIDDAY)
    assert trees.shade_type is ShadeType.VEGETATION
    wall = is_shaded(_cause_scene(noveg=40.0, evergreen=10.0), *POINT, MIDDAY)
    assert wall.shade_type is ShadeType.BUILDING
    hill = is_shaded(
        _cause_scene(noveg=40.0, evergreen=10.0, blocker=Landcover.GROUND), *POINT, MIDDAY
    )
    assert (hill.state, hill.shade_type) == (ShadeState.SHADE, ShadeType.TERRAIN)
    edge = is_shaded(_cause_scene(noveg=40.0, evergreen=10.0, blocker=NO_BLOCKER), *POINT, MIDDAY)
    assert (edge.state, edge.shade_type) == (ShadeState.SHADE, None), "nothing named, untyped"


def test_by_cause_the_relief_is_typed_by_the_vegetation_free_skyline() -> None:
    """The contributing sector is that of the vegetation-free skyline, whose classes these are.

    A hillside to the south and a building to the north: with the sun due
    south only the hillside can be holding it, whatever the trees do.
    """
    angles = np.zeros((64, 3, 3), dtype=np.float32)
    angles[24:41] = 40.0  # the southern half of the sky closed by the relief
    classes = np.full((64, 3, 3), NO_BLOCKER, dtype=np.uint8)
    classes[24:41] = Landcover.GROUND
    classes[56:] = Landcover.BUILDING
    noveg = HorizonGrid(angles_deg=angles, resolution_m=1.0, origin=(0.0, 3.0))
    scene = ShadeScene(
        horizon=noveg,
        sector_classes=classes,
        horizon_noveg=noveg,
        horizon_evergreen=_flat_grid(0.0),
    )
    assert is_shaded(scene, *POINT, MIDDAY).shade_type is ShadeType.TERRAIN


def test_by_cause_a_deciduous_skyline_needs_leaves() -> None:
    scene = _cause_scene(noveg=10.0, evergreen=10.0, deciduous=35.0)
    assert is_shaded(scene, *POINT, MIDDAY, leaves=True).shade_type is ShadeType.VEGETATION
    assert is_shaded(scene, *POINT, MIDDAY, leaves=False).state is ShadeState.SUN


def test_by_cause_a_bare_deciduous_crown_lets_the_sun_through() -> None:
    deciduous = _cause_scene(noveg=10.0, evergreen=10.0, crown=LeafHabit.DECIDUOUS)
    assert is_shaded(deciduous, *POINT, MIDDAY, leaves=True).shade_type is ShadeType.VEGETATION
    assert is_shaded(deciduous, *POINT, MIDDAY, leaves=False).state is ShadeState.SUN
    evergreen = _cause_scene(noveg=10.0, evergreen=10.0, crown=LeafHabit.EVERGREEN)
    assert is_shaded(evergreen, *POINT, MIDDAY, leaves=False).shade_type is ShadeType.VEGETATION


def test_by_cause_a_crown_with_no_recorded_habit_is_evergreen() -> None:
    scene = _cause_scene(noveg=10.0, evergreen=10.0, crown=LeafHabit.NONE)
    scene = ShadeScene(**{**scene.__dict__, "canopy": np.ones((3, 3), dtype=np.bool_)})
    assert is_shaded(scene, *POINT, MIDDAY, leaves=False).shade_type is ShadeType.VEGETATION


def test_the_opaque_canopy_caveat_rides_on_vegetation_shade() -> None:
    """Where the crowns are the whole reason, the caller hears about winter."""
    assert caveats_for([ShadeType.VEGETATION]) == [OPAQUE_CANOPY_CAVEAT]


def test_a_scene_by_cause_carries_the_caveat_of_the_leaf_calendar() -> None:
    """By cause the winter error is gone where the inventory reaches; the rest is said."""
    assert caveats_for([ShadeType.VEGETATION], by_cause=True) == [LEAF_HABIT_CAVEAT]
    assert caveats_for([ShadeType.TERRAIN, ShadeType.BOTH], by_cause=True) == []
    assert "evergreen" in LEAF_HABIT_CAVEAT and "calendar" in LEAF_HABIT_CAVEAT


def test_a_shade_the_skyline_would_hold_carries_no_caveat() -> None:
    """BOTH means a wall closes the sky anyway, so bare branches change nothing.

    This is the case that decides whether the field is worth reading: a caveat
    attached to verdicts it cannot alter is a caveat nobody reads.
    """
    assert caveats_for([ShadeType.BOTH]) == []
    assert caveats_for([ShadeType.BUILDING]) == []
    assert caveats_for([None]) == []


def test_one_vegetal_interval_is_enough_for_a_whole_day() -> None:
    """A day is caveated if any of its hours is, which is what a timeline asks."""
    day = [ShadeType.BUILDING, None, ShadeType.VEGETATION, ShadeType.BOTH]
    assert caveats_for(day) == [OPAQUE_CANOPY_CAVEAT]
    assert caveats_for([]) == []


@pytest.fixture(scope="module")
def paired_scenes() -> tuple[ShadeScene, ShadeScene]:
    dsm, dtm = synthetic.cube_scene()
    landcover = synthetic.cube_landcover()
    result = compute_horizon_tiled(dsm, dtm, landcover, 1.0, HorizonParams(max_distance_m=30.0))
    assert result.angles_q is not None
    grid = HorizonGrid(
        angles_deg=result.angles_q.astype(np.float32) * np.float32(90.0 / 255.0),
        resolution_m=1.0,
        origin=(0.0, 120.0),
    )
    by_classes = ShadeScene(horizon=grid, sector_classes=result.blocker_class)
    by_march = ShadeScene(horizon=grid, landcover=landcover, dsm=dsm, dtm=dtm)
    return by_classes, by_march


@pytest.mark.parametrize("day", [date(2026, 12, 21), date(2026, 6, 21)])
@pytest.mark.parametrize("point", [NEAR, WEST])
def test_classification_parity(
    paired_scenes: tuple[ShadeScene, ShadeScene],
    day: date,
    point: tuple[float, float],
) -> None:
    by_classes, by_march = paired_scenes
    x, y = point
    for _, sun in sun_positions_for_day(CORDOBA_LAT, CORDOBA_LON, day, "Europe/Madrid", 15):
        if not sun.is_up:
            continue
        assert is_shaded(by_classes, x, y, sun) == is_shaded(by_march, x, y, sun)
