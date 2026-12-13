"""Leaf habit: catalogue prose, the species table, the inventory and the cell rules."""

from pathlib import Path

import numpy as np
import pytest
from affine import Affine
from numpy.testing import assert_array_equal

from shade_core.shade import Landcover
from shade_pipeline.leafhabit import (
    HABIT_DECIDUOUS,
    HABIT_EVERGREEN,
    HABIT_NONE,
    CatalogueRow,
    HabitRow,
    InventoryPoints,
    assign_habit,
    habit_from_description,
    load_habit_table,
    read_inventory,
    resolve_catalogue,
    species_key,
    write_habit_table,
)

# North-up, 1 m pixels, origin at (0, 100): row r covers y in (100-r-1, 100-r].
TRANSFORM = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 100.0)
VEG, GROUND, ROOF = Landcover.VEGETATION, Landcover.GROUND, Landcover.BUILDING


def _points(*trees: tuple[float, float, int]) -> InventoryPoints:
    return InventoryPoints(
        xy=np.array([[x, y] for x, y, _ in trees], dtype=np.float64).reshape(-1, 2),
        habit=np.array([h for _, _, h in trees], dtype=np.uint8),
        unresolved=0,
    )


def _centre(row: int, col: int) -> tuple[float, float]:
    return col + 0.5, 100 - row - 0.5


@pytest.mark.parametrize(
    ("text", "habit"),
    [
        ("Arbre caducifoli, de cap\xe7ada ovoidal.", "deciduous"),
        ("Con\xedfera perennif\xf2lia, de cap\xe7ada densa.", "evergreen"),
        ("Arbre sempervirent, de cap\xe7ada columnar.", "evergreen"),
        ("Arbre perenne, originari d'Austr\xe0lia.", "evergreen"),
        ("Les fulles s\xf3n perennes, amb espines a la part basal.", "evergreen"),
        ("\xc9s una con\xedfera de fulla persistent.", "evergreen"),
        ("\xc9s una palmera d'est\xedpit simple.", "evergreen"),
        # Semi-deciduous counts as deciduous (decided 2026-12-13), and its
        # word contains the evergreen one.
        ("\xc9s un arbre semiperennifoli, encara que es comporta com a caducifoli.", "deciduous"),
        ("Arbre semiperenne, de cap\xe7ada arrodonida.", "deciduous"),
        # Both words: the first one is what the sentence is about.
        ("Arbre perennifoli, tot i que a vegades perd la fulla.", "evergreen"),
        ("Arbre caducifoli tardanament i per un temps curt.", "deciduous"),
        ("Con\xedfera de cap\xe7ada c\xf2nica, origin\xe0ria d'Arizona.", None),
        ("", None),
    ],
)
def test_the_habit_is_read_from_the_catalogue_prose(text: str, habit: str | None) -> None:
    assert habit_from_description(text) == habit


def test_a_cultivar_keys_to_its_species() -> None:
    assert species_key("Ginkgo biloba 'Tremonia'") == "Ginkgo biloba"
    assert species_key("Platanus \xd7 acerifolia") == "Platanus x acerifolia"
    assert species_key("Gleditsia triacanthos f. inermis") == "Gleditsia triacanthos"
    assert species_key("Magnolia 'Heaven Scent'") == "Magnolia"
    assert species_key("Washingtonia sp") == "Washingtonia"


def test_the_catalogue_rules_apply_in_order() -> None:
    rows = [
        CatalogueRow("1", "Ginkgo biloba", "Arbre caducifoli."),
        CatalogueRow("2", "Ginkgo biloba 'Tremonia'", ""),  # species
        CatalogueRow("3", "Pyrus calleryana", "Arbre caducifoli."),
        CatalogueRow("4", "Pyrus communis", "Arbre caducifoli."),
        CatalogueRow("5", "Pyrus nivalis 'Chanticleer'", ""),  # genus, unanimous
        CatalogueRow("6", "Quercus ilex", "Arbre perennifoli."),
        CatalogueRow("7", "Quercus robur", "Arbre caducifoli."),
        CatalogueRow("8", "Quercus petraea", ""),  # genus mixed: unresolved
        CatalogueRow("9", "Hesperocyparis glabra", "Con\xedfera de cap\xe7ada c\xf2nica."),
        CatalogueRow("10", "Taxodium distichum", "Con\xedfera de cap\xe7ada c\xf2nica."),
        CatalogueRow("11", "Magnolia kobus", "Arbre perennifoli."),  # overridden
    ]
    resolved = {
        row.especie_id: (row.habit, row.reason)
        for row in resolve_catalogue(rows, {"Magnolia kobus": ("deciduous", "deciduous magnolia")})
    }
    assert resolved["1"] == ("deciduous", "description")
    assert resolved["2"] == ("deciduous", "species")
    assert resolved["5"] == ("deciduous", "genus")
    assert resolved["8"] == (None, "unresolved")
    assert resolved["9"] == ("evergreen", "conifer")
    assert resolved["10"] == (None, "unresolved"), "a bald cypress sheds its needles"
    assert resolved["11"] == ("deciduous", "manual: deciduous magnolia")


def test_the_table_round_trips_and_leaves_the_unresolved_out(tmp_path: Path) -> None:
    path = tmp_path / "leaf-habit.csv"
    write_habit_table(
        path,
        [
            HabitRow("126", "Platanus x acerifolia", "deciduous", "description"),
            HabitRow("108", "Pinus pinea", "evergreen", "description"),
            HabitRow("2832", "Indeterminat Arbre", None, "unresolved"),
        ],
    )
    assert path.read_text(encoding="utf-8").splitlines()[1].startswith("108,"), "sorted by id"
    assert load_habit_table(path) == {"126": HABIT_DECIDUOUS, "108": HABIT_EVERGREEN}


def test_a_table_with_an_unknown_habit_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "leaf-habit.csv"
    path.write_text("especie_id,nom_cientific,habit,reason\n1,X y,marcescent,x\n")
    with pytest.raises(ValueError, match="unknown habit"):
        load_habit_table(path)


def test_the_inventory_keeps_what_falls_inside_and_counts_what_it_cannot_resolve(
    tmp_path: Path,
) -> None:
    path = tmp_path / "trees.csv"
    path.write_text(
        "x,y,especie\n"
        "10.0,10.0,126\n"  # inside, deciduous
        "20.0,20.0,108\n"  # inside, evergreen
        "30.0,30.0,999\n"  # inside, species not in the table
        "500.0,10.0,126\n"  # outside
        ",,126\n",  # no coordinates
        encoding="utf-8",
    )
    points = read_inventory(
        [path],
        x_column="x",
        y_column="y",
        species_column="especie",
        table={"126": HABIT_DECIDUOUS, "108": HABIT_EVERGREEN},
        bounds=(0.0, 0.0, 100.0, 100.0),
    )
    assert_array_equal(points.xy, [[10.0, 10.0], [20.0, 20.0]])
    assert_array_equal(points.habit, [HABIT_DECIDUOUS, HABIT_EVERGREEN])
    assert points.unresolved == 1
    assert points.total == 3


def test_a_cell_takes_the_habit_of_the_nearest_tree_within_the_radius() -> None:
    landcover = np.full((100, 100), GROUND, dtype=np.uint8)
    landcover[50, 40:61] = VEG  # one row of crown, 21 m long
    landcover[10, 10] = VEG  # a lone bush, far from everything
    points = _points((*_centre(50, 40), HABIT_DECIDUOUS), (*_centre(50, 60), HABIT_EVERGREEN))

    habit, counts = assign_habit(landcover, TRANSFORM, points, radius_m=8.0)

    assert habit[50, 41] == HABIT_DECIDUOUS
    assert habit[50, 59] == HABIT_EVERGREEN
    # 10 m from both trees: beyond the radius, so the patch decides. It holds
    # 9 cells of each by the first rule... plus the tie at the middle.
    assert habit[50, 50] in (HABIT_DECIDUOUS, HABIT_EVERGREEN)
    assert habit[10, 10] == HABIT_EVERGREEN, "no tree, no patch: the default"
    assert counts.by_default == 1
    assert counts.by_nearest_tree + counts.by_patch + counts.by_default == 22


def test_the_patch_majority_labels_a_crown_beyond_the_radius() -> None:
    landcover = np.full((100, 100), GROUND, dtype=np.uint8)
    landcover[30:60, 30:60] = VEG  # one big park crown, 30 x 30 m
    points = _points(
        (*_centre(32, 32), HABIT_DECIDUOUS),
        (*_centre(32, 40), HABIT_DECIDUOUS),
        (*_centre(32, 50), HABIT_EVERGREEN),
    )
    habit, counts = assign_habit(landcover, TRANSFORM, points, radius_m=4.0)

    assert habit[58, 58] == HABIT_DECIDUOUS, "far corner: the patch is mostly deciduous"
    assert counts.by_patch > 0
    assert counts.by_default == 0


def test_a_wood_the_inventory_barely_touches_keeps_the_default() -> None:
    """Collserola in miniature: a few park trees at the edge do not speak for the wood.

    One patch of 100 x 100 m, two deciduous trees in a corner that label well
    under 10% of it: the rest is the declared default, not their majority.
    """
    landcover = np.full((100, 100), VEG, dtype=np.uint8)
    points = _points((*_centre(2, 2), HABIT_DECIDUOUS), (*_centre(2, 8), HABIT_DECIDUOUS))
    habit, counts = assign_habit(landcover, TRANSFORM, points, radius_m=4.0)

    assert habit[2, 2] == HABIT_DECIDUOUS, "near its tree, a cell is that tree's"
    assert habit[90, 90] == HABIT_EVERGREEN, "the wood keeps the default"
    assert counts.by_patch == 0
    assert counts.by_nearest_tree + counts.by_default == 100 * 100


def test_a_tie_goes_to_evergreen() -> None:
    landcover = np.full((20, 20), GROUND, dtype=np.uint8)
    landcover[10, 10] = VEG
    x, y = _centre(10, 10)
    points = _points((x - 2, y, HABIT_DECIDUOUS), (x + 2, y, HABIT_EVERGREEN))
    habit, _ = assign_habit(landcover, TRANSFORM, points, radius_m=8.0)
    assert habit[10, 10] == HABIT_EVERGREEN


def test_only_vegetation_gets_a_habit_and_all_of_it_does() -> None:
    rng = np.random.default_rng(14)
    landcover = rng.choice(np.array([GROUND, VEG, ROOF], dtype=np.uint8), size=(120, 90))
    points = _points(
        *[
            (float(x), float(y), int(h))
            for x, y, h in zip(
                rng.uniform(0, 90, 40),
                rng.uniform(-20, 100, 40),
                rng.choice([HABIT_EVERGREEN, HABIT_DECIDUOUS], 40),
                strict=True,
            )
        ]
    )
    habit, counts = assign_habit(landcover, TRANSFORM, points, radius_m=8.0)

    assert_array_equal(habit != HABIT_NONE, landcover == VEG)
    assert counts.evergreen + counts.deciduous == int((landcover == VEG).sum())


def test_the_band_height_never_changes_the_answer() -> None:
    rng = np.random.default_rng(7)
    landcover = rng.choice(np.array([GROUND, VEG], dtype=np.uint8), size=(97, 61), p=[0.4, 0.6])
    points = _points(
        *[
            (float(x), float(y), int(h))
            for x, y, h in zip(
                rng.uniform(0, 61, 30),
                rng.uniform(0, 100, 30),
                rng.choice([HABIT_EVERGREEN, HABIT_DECIDUOUS], 30),
                strict=True,
            )
        ]
    )
    reference, counts = assign_habit(landcover, TRANSFORM, points, radius_m=6.0)
    for band_rows in (1, 7, 64):
        habit, other = assign_habit(landcover, TRANSFORM, points, radius_m=6.0, band_rows=band_rows)
        assert_array_equal(habit, reference)
        assert other == counts


def test_no_inventory_means_everything_takes_the_default() -> None:
    landcover = np.full((10, 10), VEG, dtype=np.uint8)
    habit, counts = assign_habit(
        landcover, TRANSFORM, _points(), radius_m=8.0, default=HABIT_DECIDUOUS
    )
    assert (habit == HABIT_DECIDUOUS).all()
    assert counts.by_default == 100
    with pytest.raises(ValueError, match="default habit"):
        assign_habit(landcover, TRANSFORM, _points(), radius_m=8.0, default=HABIT_NONE)
