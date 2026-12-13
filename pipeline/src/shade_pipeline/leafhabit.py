"""Evergreen or deciduous: the leaf habit of every vegetation cell, from a tree inventory.

**Leaf habit** is whether a tree keeps its leaves all year:

- **evergreen**: it renews its leaves a few at a time and is never bare (pines,
  holm oaks, orange trees, palms);
- **deciduous**: it sheds them all in autumn and grows them again in spring
  (plane tree, hackberry, melia);
- **semi-deciduous**: it sheds them late and briefly. Tipuana and jacaranda in
  Barcelona are bare for about a month at the end of winter. They count as
  deciduous here, because that is what the city's own catalogue calls them
  (decided 2026-12-13).

**Why the engine needs it.** A bare crown lets the winter sun through, and the
horizon cube cannot learn that from a flag: the leaf-off horizon is a different
sweep, over a different set of obstacles (``shade-docs:
learning/la-copa-entra-dos-veces.md``). So the build has to know **before** the
sweep which vegetation cells are which, and that is what this module answers.

It takes two steps:

1. **Species -> habit**, from a table per city. The table is generated once by
   ``scripts/leaf_habit_table.py`` from a botanical catalogue (for Barcelona,
   the Atles de la Biodiversitat) and versioned beside the city's yaml. It
   lives in a file and not in the build because a person has to read it: every
   row says why it got its habit.
2. **Tree -> cell**: every LiDAR cell labelled vegetation takes, in order:

   1. the habit of the nearest inventoried tree within ``radius_m``;
   2. failing that, the majority habit of the cells of its patch (8-connected)
      that rule 1 already labelled, **if those cover at least**
      :data:`MIN_PATCH_COVERAGE` **of the patch**. A plane tree's crown can
      reach further than the radius from its trunk, and a continuous row of
      crowns is one patch; but a wood that touches a park is one patch too,
      and a handful of park trees does not speak for it. In Barcelona,
      Collserola is a single 50 Mpx patch with 0.7% of it near an inventoried
      tree, and without the floor it came out 100% deciduous;
   3. failing that, the declared default. The default is evergreen, which is
      how the whole engine behaved before it knew about leaves, and the right
      guess for the wild woods that no inventory covers (Collserola is pines
      and holm oaks).

**The inventory labels and never paints**, as in [[ADR-021]]: only cells the
LiDAR already calls vegetation get a habit, and none is added or removed.

shade-docs: learning/habito-foliar-y-fenologia.md
"""

import csv
import glob
import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
from affine import Affine
from scipy import ndimage
from scipy.spatial import cKDTree

from shade_core.shade import Landcover, LeafHabit

HABIT_NONE: Final = int(LeafHabit.NONE)
"""Not vegetation: the cell is ground or a roof."""

HABIT_EVERGREEN: Final = int(LeafHabit.EVERGREEN)
HABIT_DECIDUOUS: Final = int(LeafHabit.DECIDUOUS)

HABIT_CODES: Final[Mapping[str, int]] = {
    "evergreen": HABIT_EVERGREEN,
    "deciduous": HABIT_DECIDUOUS,
}

TABLE_COLUMNS: Final = ("especie_id", "nom_cientific", "habit", "reason")
"""The species -> habit table, one row per catalogue species."""

DECIDUOUS_CONIFERS: Final = frozenset({"Taxodium", "Metasequoia", "Larix", "Glyptostrobus"})
"""Conifers that do shed their needles, the exception to "a conifer is evergreen"."""

MIN_PATCH_COVERAGE: Final = 0.10
"""Least share of a patch rule 1 must have labelled for its majority to spread.

Measured on Barcelona (2026-12-14): the cells the patch rule would decide split
into 50.4 Mpx in patches under 5% covered (Collserola and its spurs, 496
patches) and 3.9 Mpx in patches covered 10-100% (parks and street rows). The
floor sits in the empty gap between the two.
"""
CELL_BAND_ROWS: Final = 2048
"""Rows of cells queried at once. It bounds memory; the answer does not depend on it."""

# Catalan prose, as the Atles writes it. Semi first: "semicaducifoli" contains
# "caducifoli", and "semiperennifoli" contains "perennifoli".
_SEMI = re.compile(r"semi ?caduc|semi ?perenn")
_DECIDUOUS = re.compile(r"caducif|fulles? caduc|fullatge caduc")
_EVERGREEN = re.compile(
    r"perennif|sempervirent|\bperennes?\b|fulla persistent|fullatge persistent|palmera"
)
_CONIFER = re.compile("con(?:i|\u00ed)fera")  # "conifera", with or without the accent


def habit_from_description(text: str) -> str | None:
    """The habit a catalogue description states, or None if it does not say.

    The words come from the Atles de la Biodiversitat de Barcelona, in Catalan:
    "caducifoli" (deciduous), "perennifoli", "sempervirent" or a plain
    "perenne" (evergreen), "semiperennifoli" (semi-deciduous, counted as
    deciduous). Palms say "palmera" and are evergreen.

    When a description names both habits, the first one wins. It is the one
    the sentence is about: "Arbre perennifoli, tot i que a vegades perd la
    fulla" is an evergreen that sometimes drops its leaves.
    """
    lowered = text.lower()
    if _SEMI.search(lowered):
        return "deciduous"
    deciduous = _DECIDUOUS.search(lowered)
    evergreen = _EVERGREEN.search(lowered)
    if deciduous and evergreen:
        return "deciduous" if deciduous.start() < evergreen.start() else "evergreen"
    if deciduous:
        return "deciduous"
    if evergreen:
        return "evergreen"
    return None


def species_key(name: str) -> str:
    """Genus and species of a scientific name, without cultivar or variety.

    ``Ginkgo biloba 'Tremonia'`` -> ``Ginkgo biloba``; a hybrid written with
    the multiplication sign (U+00D7) keys with a plain ``x``. A cultivar
    shares the habit of its species, so a catalogue row with no description
    can inherit it.
    """
    tokens = name.replace("\u00d7", "x").split()
    if not tokens:
        return ""
    key = [tokens[0]]
    rest = tokens[1:]
    if rest and rest[0] == "x":
        key.append("x")
        rest = rest[1:]
    if rest and rest[0][:1].islower() and rest[0] not in ("var.", "f.", "subsp.", "sp", "sp."):
        key.append(rest[0])
    return " ".join(key)


@dataclass(frozen=True)
class CatalogueRow:
    especie_id: str
    name: str
    description: str


@dataclass(frozen=True)
class HabitRow:
    especie_id: str
    name: str
    habit: str | None
    reason: str


def resolve_catalogue(
    rows: Sequence[CatalogueRow], overrides: Mapping[str, tuple[str, str]]
) -> list[HabitRow]:
    """A habit for every catalogue species, each with the rule that gave it.

    In order, the first that answers:

    1. ``overrides``, by scientific name: (habit, why), written by a person;
    2. the description itself (:func:`habit_from_description`);
    3. the same species without its cultivar, if that row has a description;
    4. the genus, when every described species of it agrees;
    5. a conifer is evergreen, except :data:`DECIDUOUS_CONIFERS`.

    What is left has ``habit`` None and is reported, never guessed.
    """
    described = {row.especie_id: habit_from_description(row.description) for row in rows}
    by_species: dict[str, set[str]] = {}
    by_genus: dict[str, set[str]] = {}
    for row in rows:
        habit = described[row.especie_id]
        if habit is None:
            continue
        by_species.setdefault(species_key(row.name), set()).add(habit)
        by_genus.setdefault(row.name.split()[0] if row.name else "", set()).add(habit)

    resolved: list[HabitRow] = []
    for row in rows:
        genus = row.name.split()[0] if row.name else ""
        species = by_species.get(species_key(row.name), set())
        genus_habits = by_genus.get(genus, set())
        if row.name in overrides:
            habit, why = overrides[row.name]
            resolved.append(HabitRow(row.especie_id, row.name, habit, f"manual: {why}"))
        elif described[row.especie_id] is not None:
            habit = described[row.especie_id]
            resolved.append(HabitRow(row.especie_id, row.name, habit, "description"))
        elif len(species) == 1:
            resolved.append(HabitRow(row.especie_id, row.name, next(iter(species)), "species"))
        elif len(genus_habits) == 1:
            resolved.append(HabitRow(row.especie_id, row.name, next(iter(genus_habits)), "genus"))
        elif _CONIFER.search(row.description.lower()) and genus not in DECIDUOUS_CONIFERS:
            resolved.append(HabitRow(row.especie_id, row.name, "evergreen", "conifer"))
        else:
            resolved.append(HabitRow(row.especie_id, row.name, None, "unresolved"))
    return resolved


def write_habit_table(path: Path, rows: Iterable[HabitRow]) -> None:
    """The table as CSV, sorted by species id so a regeneration diffs cleanly."""
    ordered = sorted(rows, key=lambda row: (len(row.especie_id), row.especie_id))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(TABLE_COLUMNS)
        for row in ordered:
            writer.writerow([row.especie_id, row.name, row.habit or "", row.reason])


def load_habit_table(path: Path) -> dict[str, int]:
    """species id -> habit code. Rows with no habit are left out: unresolved."""
    table: dict[str, int] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(TABLE_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for row in reader:
            habit = row["habit"].strip()
            if not habit:
                continue
            if habit not in HABIT_CODES:
                raise ValueError(f"{path}: species {row['especie_id']}: unknown habit {habit!r}")
            table[row["especie_id"].strip()] = HABIT_CODES[habit]
    return table


def inventory_files(patterns: Sequence[str]) -> list[Path]:
    """The inventory CSVs a city's globs name, sorted; refuses a glob that matches nothing.

    A missing inventory is not a city without one: the build would quietly
    make every crown evergreen, and that is a claim, not a fallback.
    """
    files: list[Path] = []
    for pattern in patterns:
        matched = sorted(Path(path) for path in glob.glob(pattern))
        if not matched:
            raise FileNotFoundError(f"leaf habit inventory: nothing matches {pattern!r}")
        files.extend(matched)
    return files


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def all_evergreen(landcover: npt.NDArray[np.uint8]) -> tuple[npt.NDArray[np.uint8], HabitCounts]:
    """The habit of a city with no inventory: every vegetation cell evergreen, declared.

    That is how the engine behaved before it knew about leaves, so a city that
    declares nothing keeps its winter shade exactly as it was, and gains the
    exact tree shade of fase 14 all the same.
    """
    vegetation = landcover == Landcover.VEGETATION
    cells = int(np.count_nonzero(vegetation))
    habit = np.where(vegetation, HABIT_EVERGREEN, HABIT_NONE).astype(np.uint8)
    return habit, HabitCounts(
        by_nearest_tree=0, by_patch=0, by_default=cells, evergreen=cells, deciduous=0
    )


@dataclass(frozen=True)
class InventoryPoints:
    """The inventoried trees inside the window, with the habit of each."""

    xy: npt.NDArray[np.float64]
    """(n, 2), in the city's projected CRS."""
    habit: npt.NDArray[np.uint8]
    """(n,): :data:`HABIT_EVERGREEN` or :data:`HABIT_DECIDUOUS`."""
    unresolved: int
    """Trees inside the window whose species the table does not resolve; left out."""

    @property
    def total(self) -> int:
        return len(self.habit) + self.unresolved


def read_inventory(
    paths: Sequence[Path],
    *,
    x_column: str,
    y_column: str,
    species_column: str,
    table: Mapping[str, int],
    bounds: tuple[float, float, float, float],
) -> InventoryPoints:
    """The trees of some CSV files that fall inside ``bounds``, with their habit.

    A tree whose species the table does not resolve is counted and left out,
    so its crown falls to the patch rule or to the default: a guess per tree
    would hide how much is being guessed. A row without usable coordinates is
    skipped; it is not a tree anywhere.
    """
    min_x, min_y, max_x, max_y = bounds
    xs: list[float] = []
    ys: list[float] = []
    habits: list[int] = []
    unresolved = 0
    for path in paths:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            missing = {x_column, y_column, species_column} - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{path}: missing columns {sorted(missing)}")
            for row in reader:
                try:
                    x, y = float(row[x_column]), float(row[y_column])
                except ValueError:
                    continue
                if not (min_x <= x <= max_x and min_y <= y <= max_y):
                    continue
                habit = table.get(row[species_column].strip())
                if habit is None:
                    unresolved += 1
                    continue
                xs.append(x)
                ys.append(y)
                habits.append(habit)
    return InventoryPoints(
        xy=np.column_stack([np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)])
        if xs
        else np.zeros((0, 2), dtype=np.float64),
        habit=np.asarray(habits, dtype=np.uint8),
        unresolved=unresolved,
    )


@dataclass(frozen=True)
class HabitCounts:
    """How many vegetation cells each rule labelled, and with what."""

    by_nearest_tree: int
    by_patch: int
    by_default: int
    evergreen: int
    deciduous: int


def assign_habit(
    landcover: npt.NDArray[np.uint8],
    transform: Affine,
    points: InventoryPoints,
    *,
    radius_m: float,
    default: int = HABIT_EVERGREEN,
    band_rows: int = CELL_BAND_ROWS,
    min_patch_coverage: float = MIN_PATCH_COVERAGE,
) -> tuple[npt.NDArray[np.uint8], HabitCounts]:
    """The habit of every vegetation cell; :data:`HABIT_NONE` everywhere else.

    The three rules of the module docstring. The nearest tree is measured from
    the cell's centre, in metres, with a k-d tree over the points rather than
    a distance transform over the grid: every cell asks its own question, so
    the answer cannot depend on how the grid is cut into bands, and
    ``band_rows`` only bounds memory.

    **Ties go to evergreen.** When two trees of different habit are exactly as
    far from a cell, the cell is evergreen, the declared default: a tie is the
    data not knowing, and the default is what the engine says when it does not
    know.
    """
    if default not in (HABIT_EVERGREEN, HABIT_DECIDUOUS):
        raise ValueError(f"default habit must be evergreen or deciduous, got {default}")
    rows = landcover.shape[0]
    vegetation = landcover == Landcover.VEGETATION
    habit = np.zeros(landcover.shape, dtype=np.uint8)

    by_nearest = 0
    if len(points.habit) and vegetation.any():
        tree = cKDTree(points.xy)
        resolution = float(transform.a)
        for start in range(0, rows, band_rows):
            stop = min(start + band_rows, rows)
            band_rows_idx, band_cols = np.nonzero(vegetation[start:stop])
            if not len(band_rows_idx):
                continue
            row_idx = band_rows_idx + start
            x = transform.c + (band_cols + 0.5) * resolution
            y = transform.f - (row_idx + 0.5) * resolution
            k = min(2, len(points.habit))
            raw_distance, raw_index = tree.query(
                np.column_stack([x, y]), k=k, distance_upper_bound=radius_m
            )
            distance = np.asarray(raw_distance, dtype=np.float64).reshape(len(row_idx), k)
            index = np.asarray(raw_index, dtype=np.int64).reshape(len(row_idx), k)
            found = np.isfinite(distance[:, 0])
            nearest = np.full(len(row_idx), HABIT_NONE, dtype=np.uint8)
            nearest[found] = points.habit[index[found, 0]]
            if k == 2:
                tie = found & (distance[:, 1] == distance[:, 0])
                tie[tie] &= points.habit[index[tie, 1]] != nearest[tie]
                nearest[tie] = HABIT_EVERGREEN
            habit[row_idx, band_cols] = nearest
            by_nearest += int(found.sum())

    labels, count = ndimage.label(vegetation, structure=np.ones((3, 3), dtype=bool))
    assert isinstance(labels, np.ndarray)
    evergreen_cells = np.bincount(labels[habit == HABIT_EVERGREEN], minlength=count + 1)
    deciduous_cells = np.bincount(labels[habit == HABIT_DECIDUOUS], minlength=count + 1)
    patch_cells = np.bincount(labels.ravel(), minlength=count + 1)
    majority = np.where(
        deciduous_cells > evergreen_cells,
        HABIT_DECIDUOUS,
        np.where(evergreen_cells > 0, HABIT_EVERGREEN, HABIT_NONE),
    ).astype(np.uint8)
    # A patch the inventory barely touches keeps its say for the default.
    covered = evergreen_cells + deciduous_cells
    majority[covered < min_patch_coverage * patch_cells] = HABIT_NONE
    majority[0] = HABIT_NONE  # label 0 is everything that is not vegetation
    pending = vegetation & (habit == HABIT_NONE)
    from_patch = majority[labels] * pending
    by_patch = int(np.count_nonzero(from_patch))
    habit += from_patch.astype(np.uint8)
    del labels, from_patch

    left = vegetation & (habit == HABIT_NONE)
    by_default = int(np.count_nonzero(left))
    habit[left] = default
    return habit, HabitCounts(
        by_nearest_tree=by_nearest,
        by_patch=by_patch,
        by_default=by_default,
        evergreen=int(np.count_nonzero(habit == HABIT_EVERGREEN)),
        deciduous=int(np.count_nonzero(habit == HABIT_DECIDUOUS)),
    )
