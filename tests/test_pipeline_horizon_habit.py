"""The horizons by leaf habit (fase 14): tree columns alone, evergreen and deciduous."""

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from numpy.testing import assert_array_equal

import synthetic
from shade_core.shade import NO_BLOCKER, Landcover, LeafHabit
from shade_pipeline.budget import estimate_sweep_worker_bytes
from shade_pipeline.horizon import (
    HorizonParams,
    compute_horizon_tiled,
    quantized_horizon_block,
    quantized_horizon_cubes,
)

PARAMS = HorizonParams(max_distance_m=20.0, sectors=16)


def _mixed_city(
    seed: int, shape: tuple[int, int] = (70, 90)
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.uint8],
    npt.NDArray[np.uint8],
]:
    """(dsm, dtm, landcover, habit): a sloping city of blocks, trees of both habits and ground.

    The DSM never goes below the DTM, which is what the build guarantees.
    """
    rng = np.random.default_rng(seed)
    rows, cols = shape
    yy, xx = np.mgrid[0:rows, 0:cols]
    dtm = (100.0 + 0.15 * xx + 0.05 * yy + rng.uniform(0, 0.3, shape)).astype(np.float32)
    landcover = rng.choice(
        np.array([Landcover.GROUND, Landcover.VEGETATION, Landcover.BUILDING], dtype=np.uint8),
        size=shape,
        p=[0.6, 0.25, 0.15],
    )
    height = np.where(
        landcover == Landcover.BUILDING,
        rng.uniform(3, 25, shape),
        np.where(landcover == Landcover.VEGETATION, rng.uniform(0.2, 14, shape), 0.0),
    )
    dsm = (dtm + height).astype(np.float32)
    habit = np.where(
        landcover == Landcover.VEGETATION,
        rng.choice(np.array([LeafHabit.EVERGREEN, LeafHabit.DECIDUOUS], dtype=np.uint8), shape),
        LeafHabit.NONE,
    ).astype(np.uint8)
    return dsm, dtm, landcover, habit


def _full_window(dsm: np.ndarray) -> tuple[int, int, int, int]:
    rows, cols = dsm.shape
    return (0, rows, 0, cols)


def test_without_a_habit_the_three_cubes_are_those_of_before() -> None:
    dsm, dtm, landcover, _ = _mixed_city(1)
    window = _full_window(dsm)
    before = quantized_horizon_block(dsm, dtm, landcover, 1.0, PARAMS, window, 100.0)
    cubes = quantized_horizon_cubes(dsm, dtm, landcover, None, 1.0, PARAMS, window, 100.0)
    assert_array_equal(cubes.angles_q, before[0])
    assert_array_equal(cubes.blocker, before[1])
    assert_array_equal(cubes.angles_noveg_q, before[2])
    assert cubes.angles_evergreen_q is None
    assert cubes.angles_deciduous_q is None


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_full_horizon_is_the_maximum_of_the_three_bit_for_bit(seed: int) -> None:
    """The identity fase 14 rests on: no cube is lost by splitting the obstacles.

    Against the sweep without a habit, which is the only one that still
    computes the full horizon: the layout by cause no longer does (ADR-034),
    and this identity is why it need not.
    """
    dsm, dtm, landcover, habit = _mixed_city(seed)
    window = _full_window(dsm)
    full, _, noveg = quantized_horizon_block(dsm, dtm, landcover, 1.0, PARAMS, window, 100.0)
    cubes = quantized_horizon_cubes(dsm, dtm, landcover, habit, 1.0, PARAMS, window, 100.0)
    assert cubes.angles_q is None, "the layout by cause sweeps no full horizon"
    assert cubes.angles_evergreen_q is not None
    assert cubes.angles_deciduous_q is not None
    assert_array_equal(cubes.angles_noveg_q, noveg)
    assert_array_equal(
        full,
        np.maximum(
            cubes.angles_noveg_q, np.maximum(cubes.angles_evergreen_q, cubes.angles_deciduous_q)
        ),
    )
    # The habits keep what they own: having the deciduous cube changes nothing
    # in the rest.
    evergreen_only = np.where(habit == LeafHabit.DECIDUOUS, LeafHabit.EVERGREEN, habit)
    merged = quantized_horizon_cubes(
        dsm, dtm, landcover, evergreen_only.astype(np.uint8), 1.0, PARAMS, window, 100.0
    )
    assert merged.angles_deciduous_q is None, "no deciduous cell, no deciduous cube"
    assert merged.angles_evergreen_q is not None
    assert_array_equal(
        merged.angles_evergreen_q,
        np.maximum(cubes.angles_evergreen_q, cubes.angles_deciduous_q),
    )


def test_the_identity_holds_on_the_tree_scene() -> None:
    dsm, dtm, landcover, _ = synthetic.tree_scene()
    habit = np.where(landcover == Landcover.VEGETATION, LeafHabit.DECIDUOUS, LeafHabit.NONE)
    window = _full_window(dsm)
    full, _, _ = quantized_horizon_block(dsm, dtm, landcover, 1.0, PARAMS, window)
    cubes = quantized_horizon_cubes(
        dsm, dtm, landcover, habit.astype(np.uint8), 1.0, PARAMS, window
    )
    assert cubes.angles_evergreen_q is not None and cubes.angles_deciduous_q is not None
    assert not cubes.angles_evergreen_q.any(), "no evergreen tree: an open evergreen sky"
    assert_array_equal(full, np.maximum(cubes.angles_noveg_q, cubes.angles_deciduous_q))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_classes_by_cause_are_those_of_the_vegetation_free_horizon(seed: int) -> None:
    """A building, the ground or nothing: a felled crown never raises a sector.

    And they pair with the vegetation-free angle exactly as the old classes
    paired with the full one, which is the invariant ``verify`` holds them to.
    """
    dsm, dtm, landcover, habit = _mixed_city(seed)
    cubes = quantized_horizon_cubes(
        dsm, dtm, landcover, habit, 1.0, PARAMS, _full_window(dsm), 100.0
    )
    assert set(np.unique(cubes.blocker)) <= {Landcover.GROUND, Landcover.BUILDING, NO_BLOCKER}
    assert not ((cubes.angles_noveg_q > 0) & (cubes.blocker == NO_BLOCKER)).any()
    assert (cubes.blocker == Landcover.BUILDING).any() and (cubes.blocker == Landcover.GROUND).any()


def test_the_tree_in_front_of_a_wall_leaves_the_wall_as_the_blocker() -> None:
    """The full sweep names the crown; the vegetation-free one, the wall behind it."""
    rows, cols = 30, 30
    dtm = np.full((rows, cols), 100.0, dtype=np.float32)
    dsm = dtm.copy()
    landcover = np.full((rows, cols), Landcover.GROUND, dtype=np.uint8)
    dsm[:, 18] += 12.0  # a row of 12 m crowns 3 m east of the observer column
    landcover[:, 18] = Landcover.VEGETATION
    dsm[:, 25] += 8.0  # an 8 m wall 10 m east, lower in angle than the crowns
    landcover[:, 25] = Landcover.BUILDING
    habit = np.where(landcover == Landcover.VEGETATION, LeafHabit.DECIDUOUS, 0).astype(np.uint8)
    params = HorizonParams(max_distance_m=20.0, sectors=4)
    window = (14, 15, 15, 16)
    east = 1
    _, legacy, _ = quantized_horizon_block(dsm, dtm, landcover, 1.0, params, window)
    cubes = quantized_horizon_cubes(dsm, dtm, landcover, habit, 1.0, params, window)
    assert legacy[east, 0, 0] == Landcover.VEGETATION
    assert cubes.blocker[east, 0, 0] == Landcover.BUILDING


def test_the_relief_is_the_ground_class() -> None:
    """A cliff raises the vegetation-free horizon, and its class says ground: terrain."""
    rows, cols = 40, 40
    dtm = np.full((rows, cols), 100.0, dtype=np.float32)
    dtm[:, 25:] = 130.0
    dsm = dtm.copy()
    landcover = np.full((rows, cols), Landcover.GROUND, dtype=np.uint8)
    habit = np.zeros((rows, cols), dtype=np.uint8)
    cubes = quantized_horizon_cubes(dsm, dtm, landcover, habit, 1.0, PARAMS, (0, rows, 0, 20))
    raised = cubes.angles_noveg_q > 0
    assert raised.any()
    assert (cubes.blocker[raised] == Landcover.GROUND).all()


def test_a_hillside_is_never_tree_shade() -> None:
    """Tree columns alone: the terrain casts nothing in the cubes by habit."""
    rows, cols = 40, 40
    dtm = np.full((rows, cols), 100.0, dtype=np.float32)
    dtm[:, 25:] = 130.0  # a cliff to the east
    dsm = dtm.copy()
    landcover = np.full((rows, cols), Landcover.GROUND, dtype=np.uint8)
    habit = np.zeros((rows, cols), dtype=np.uint8)
    cubes = quantized_horizon_cubes(dsm, dtm, landcover, habit, 1.0, PARAMS, (0, rows, 0, 20))
    assert cubes.angles_noveg_q.any(), "the cliff raises the vegetation-free horizon"
    assert cubes.angles_evergreen_q is not None
    assert not cubes.angles_evergreen_q.any()


def test_a_tree_lower_than_the_wall_behind_it_still_has_its_horizon() -> None:
    """What the trees layer lost until fase 14: the tree hidden inside a building's shadow."""
    rows, cols = 30, 30
    dtm = np.full((rows, cols), 100.0, dtype=np.float32)
    dsm = dtm.copy()
    landcover = np.full((rows, cols), Landcover.GROUND, dtype=np.uint8)
    dsm[14:16, 18] += 6.0  # a 6 m tree 3 m east of the observer column
    landcover[14:16, 18] = Landcover.VEGETATION
    dsm[:, 22:24] += 20.0  # a 20 m wall behind it
    landcover[:, 22:24] = Landcover.BUILDING
    habit = np.where(landcover == Landcover.VEGETATION, LeafHabit.EVERGREEN, 0).astype(np.uint8)
    params = HorizonParams(max_distance_m=20.0, sectors=4)
    cubes = quantized_horizon_cubes(dsm, dtm, landcover, habit, 1.0, params, (14, 15, 15, 16))
    east = 1  # sector 1 of 4 is azimuth 90, east
    assert cubes.angles_evergreen_q is not None
    assert cubes.angles_evergreen_q[east, 0, 0] > 0
    assert cubes.angles_noveg_q[east, 0, 0] > cubes.angles_evergreen_q[east, 0, 0]


@pytest.mark.parametrize(("tile_size", "workers"), [(24, 1), (37, 1), (24, 2)])
def test_the_cubes_by_habit_do_not_depend_on_tiles_or_workers(
    tile_size: int, workers: int, tmp_path: Path
) -> None:
    """Deciduous cells only in one corner: far tiles skip that accumulator and file zeros."""
    dsm, dtm, landcover, habit = _mixed_city(5, shape=(80, 100))
    habit = np.where(habit == LeafHabit.DECIDUOUS, LeafHabit.EVERGREEN, habit).astype(np.uint8)
    corner = (slice(0, 15), slice(0, 15))
    habit[corner] = np.where(landcover[corner] == Landcover.VEGETATION, LeafHabit.DECIDUOUS, 0)
    reference = quantized_horizon_cubes(
        dsm, dtm, landcover, habit, 1.0, PARAMS, _full_window(dsm), 100.0
    )
    tiled = compute_horizon_tiled(
        dsm,
        dtm,
        landcover,
        1.0,
        HorizonParams(max_distance_m=20.0, sectors=16, tile_size=tile_size, workers=workers),
        scratch_dir=tmp_path if workers > 1 else None,
        height_datum_m=100.0,
        habit=habit,
    )
    assert tiled.angles_evergreen_q is not None and tiled.angles_deciduous_q is not None
    assert reference.angles_evergreen_q is not None and reference.angles_deciduous_q is not None
    assert tiled.angles_q is None and reference.angles_q is None
    assert_array_equal(np.asarray(tiled.blocker_class), reference.blocker)
    assert_array_equal(np.asarray(tiled.angles_noveg_q), reference.angles_noveg_q)
    assert_array_equal(np.asarray(tiled.angles_evergreen_q), reference.angles_evergreen_q)
    assert_array_equal(np.asarray(tiled.angles_deciduous_q), reference.angles_deciduous_q)


def test_uncovered_pixels_have_open_sky_in_the_cubes_by_habit() -> None:
    dsm, dtm, landcover, habit = _mixed_city(6, shape=(60, 60))
    coverage = np.zeros(dsm.shape, dtype=bool)
    coverage[:, :30] = True
    result = compute_horizon_tiled(
        dsm,
        dtm,
        landcover,
        1.0,
        HorizonParams(max_distance_m=20.0, sectors=16, tile_size=20),
        coverage=coverage,
        habit=habit,
    )
    for cube in (result.angles_evergreen_q, result.angles_deciduous_q):
        assert cube is not None
        assert not np.asarray(cube)[:, ~coverage].any()


def test_each_cube_by_habit_is_budgeted() -> None:
    plain = estimate_sweep_worker_bytes(64, 512, 500)
    one = estimate_sweep_worker_bytes(64, 512, 500, habit_cubes=1)
    two = estimate_sweep_worker_bytes(64, 512, 500, habit_cubes=2)
    assert plain < one < two
    assert two - one == one - plain


def test_the_sweep_by_cause_costs_less_than_the_transition() -> None:
    """Without the full horizon a worker drops a cube and an accumulator."""
    transition = estimate_sweep_worker_bytes(64, 512, 500, habit_cubes=2)
    by_cause = estimate_sweep_worker_bytes(64, 512, 500, habit_cubes=2, full=False)
    assert by_cause < transition
