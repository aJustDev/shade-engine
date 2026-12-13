"""Barcelona's species -> leaf habit table, from the Atles de la Biodiversitat.

The city publishes its tree inventory with a species id per tree
(``cat_especie_id``) but no habit. The Atles de la Biodiversitat (Open Data
BCN, CC BY 4.0) has one row per species with the same id and a description
that says it in words: "Arbre caducifoli", "Conifera perennifolia", "Palmera".
This reads those words (:func:`shade_pipeline.leafhabit.resolve_catalogue`),
applies the few overrides below, and writes ``cities/barcelona/leaf-habit.csv``,
where every row says which rule gave its habit.

The inventory (``--inventory``) is read too: its species that the Atles does
not list join the table with no description, so they can only inherit from
their species or their genus. Then it says how many trees end up without a
habit; the build leaves those out and lets their crowns fall to the patch rule
or the default.

    uv run python scripts/leaf_habit_table.py

shade-docs: milestones/fase-14-sombra-de-arbol-y-hoja-caduca.md
"""

import argparse
import csv
import glob
import io
import urllib.request
from collections import Counter
from pathlib import Path

from shade_pipeline.leafhabit import CatalogueRow, resolve_catalogue, write_habit_table

ATLES_URL = (
    "https://opendata-ajuntament.barcelona.cat/data/dataset/"
    "ecc4466b-6bfc-443d-b223-375ff426067b/resource/"
    "c654c488-2822-4e51-ad9b-f443989a4b41/download"
)
"""``ab_vw_arbrat_especies.csv``: the Atles' tree species, CC BY 4.0."""

OVERRIDES: dict[str, tuple[str, str]] = {
    # Catalogue rows with no description, or one that does not say.
    "Averrhoa carambola": ("evergreen", "tropical evergreen tree"),
    "Bismarckia nobilis": ("evergreen", "palm"),
    "Copernicia alba": ("evergreen", "palm"),
    "Delonix regia": ("deciduous", "drops its leaves in the dry or cool season"),
    "Magnolia 'Heaven Scent'": ("deciduous", "cultivar of the deciduous Magnolia liliiflora"),
    "Magnolia kobus": ("deciduous", "deciduous magnolia"),
    "Magnolia stellata": ("deciduous", "deciduous magnolia; its text says the leaves fall"),
    "Magnolia x soulangeana": ("deciduous", "deciduous magnolia"),
    "Mangifera indica": ("evergreen", "tropical evergreen tree"),
    "Metrosideros excelsa": ("evergreen", "evergreen, like the rest of the Myrtaceae here"),
    "Moringa oleifera": ("deciduous", "semi-deciduous, counted as deciduous"),
    "Myoporum tenuifolium": ("evergreen", "evergreen shrub, like Myoporum laetum"),
    "Nolina beldingii": ("evergreen", "rosette tree, like Yucca"),
    "Parajubaea torallyi": ("evergreen", "palm"),
    "Parrotia persica 'Vanessa'": ("deciduous", "deciduous, known for its autumn colour"),
    "Parthenium tomentosum var. stramonium": ("evergreen", "evergreen shrub"),
    "Pistacia chinensis": ("deciduous", "deciduous, unlike Pistacia lentiscus"),
    "Rosa 'Jacarque'": ("deciduous", "garden rose"),
    "Sapindus mukorossi": ("deciduous", "deciduous soapnut tree"),
    "Schotia afra": ("deciduous", "semi-deciduous, counted as deciduous"),
    "Schotia brachypetala": ("deciduous", "semi-deciduous, counted as deciduous"),
    "Tabebuia rosea": ("deciduous", "bare before it flowers, like Handroanthus"),
    "Tabebuia roseoalba": ("deciduous", "bare before it flowers, like Handroanthus"),
    "Toona sinensis": ("deciduous", "deciduous, close to Melia and Cedrela"),
    "Xanthostemon chrysanthus": ("evergreen", "evergreen, like the rest of the Myrtaceae here"),
    # Inventory species the catalogue does not list, and nothing to inherit from.
    "Adansonia grandidieri": ("deciduous", "baobab, bare in the dry season"),
    "Banksia integrifolia": ("evergreen", "evergreen, like the rest of the Proteaceae here"),
    "Caryota urens": ("evergreen", "palm"),
    "Celtica gigantea": ("evergreen", "giant feather grass"),
    "Cotoneaster lacteus": ("evergreen", "evergreen cotoneaster"),
    "Phyllanthus emblica": ("deciduous", "deciduous tree"),
    "Pieris japonica": ("evergreen", "evergreen shrub"),
    "Quercus petraea": ("deciduous", "sessile oak; the genus is mixed"),
    "Ravenea rivularis": ("evergreen", "palm"),
    "Roystonea regia": ("evergreen", "palm"),
}
"""Scientific name -> (habit, why), for what the catalogue does not settle."""


def read_catalogue(source: str) -> list[CatalogueRow]:
    if source.startswith("http"):
        with urllib.request.urlopen(source, timeout=60) as response:
            text = response.read().decode("utf-8")
    else:
        text = Path(source).read_text(encoding="utf-8")
    return [
        CatalogueRow(row["especie_id"].strip(), row["nom_ctf"].strip(), row["desc_cat"] or "")
        for row in csv.DictReader(io.StringIO(text))
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--catalogue", default=ATLES_URL, help="Atles CSV, URL or local path")
    parser.add_argument("--out", type=Path, default=Path("cities/barcelona/leaf-habit.csv"))
    parser.add_argument(
        "--inventory",
        default="data/trees/barcelona/*/*.csv",
        help="glob of inventory CSVs: their species join the table, and what is left is reported",
    )
    args = parser.parse_args()

    catalogue = read_catalogue(args.catalogue)
    # Inventory species the catalogue does not list join with no description,
    # so they can only inherit, from their species or their genus.
    listed = {row.especie_id for row in catalogue}
    extra: dict[str, str] = {}
    for path in sorted(glob.glob(args.inventory)):
        with open(path, encoding="utf-8", newline="") as handle:
            for tree in csv.DictReader(handle):
                especie_id = tree["cat_especie_id"].strip()
                if especie_id and especie_id not in listed:
                    extra.setdefault(especie_id, tree["cat_nom_cientific"].strip())
    print(f"{len(catalogue)} catalogue species, {len(extra)} more only in the inventory")
    rows = resolve_catalogue(
        catalogue + [CatalogueRow(key, name, "") for key, name in extra.items()], OVERRIDES
    )
    by_rule = Counter(row.reason.split(":")[0] for row in rows)
    print(f"{len(rows)} species: " + ", ".join(f"{k} {v}" for k, v in sorted(by_rule.items())))
    for row in rows:
        if row.habit is None:
            print(f"  unresolved: {row.especie_id} {row.name}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_habit_table(args.out, rows)
    print(f"written {args.out}")

    habit_of = {row.especie_id: row.habit for row in rows}
    trees: Counter[str] = Counter()
    left: Counter[str] = Counter()
    for path in sorted(glob.glob(args.inventory)):
        with open(path, encoding="utf-8", newline="") as handle:
            for tree in csv.DictReader(handle):
                habit = habit_of.get(tree["cat_especie_id"].strip())
                trees[habit or "unresolved"] += 1
                if habit is None:
                    left[tree["cat_nom_cientific"]] += 1
    total = sum(trees.values())
    print(
        f"inventory: {total} trees; "
        + ", ".join(f"{k} {v} ({100 * v / total:.2f}%)" for k, v in trees.most_common())
    )
    for name, count in left.most_common(15):
        print(f"  without habit: {count} {name}")


if __name__ == "__main__":
    main()
