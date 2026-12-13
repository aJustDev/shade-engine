"""The tiles by causes as the viewer will paint them, before the viewer can.

Reads one instant's cast set and the canopy set of a fase 14 tile tree, stitches
the tiles of one zoom over the city bbox, decodes the palette *indices* and
applies the viewer's rule (``tiles.cast_class_is_painted``) for a few toggle
and leaf combinations. One panel each, in the dark theme's colours:

1. buildings and trees, with leaves;
2. trees only, with leaves: the exact tree shade the old layer cut short;
3. trees only, without leaves: the bare deciduous crowns let the sun through;
4. buildings only (and terrain).

Under the canopy layer, crowns with leaves are green; without leaves the
deciduous ones disappear.

    uv run python bench/tree_shade_causes_preview.py [tiles_dir instant zoom out_png]

shade-docs: milestones/fase-14-sombra-de-arbol-y-hoja-caduca.md
"""

import io
import json
import sys
from pathlib import Path

import mercantile
import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw, ImageFont
from pmtiles.reader import MmapSource, Reader

from shade_pipeline.tiles import (
    CANOPY_CLASS_DECIDUOUS,
    CANOPY_CLASS_EVERGREEN,
    CANOPY_TILES_FILENAME,
    MANIFEST_FILENAME,
    TILE_SIZE,
    cast_class_is_painted,
)

TILES = Path(sys.argv[1] if len(sys.argv) > 1 else "data/cities/barcelona-test/v1/tiles")
INSTANT = sys.argv[2] if len(sys.argv) > 2 else "20261221T1300"
ZOOM = int(sys.argv[3]) if len(sys.argv) > 3 else 17
OUT = Path(
    sys.argv[4] if len(sys.argv) > 4 else f"data/bench/tree-shade-noubarris/causas-{INSTANT}.png"
)

GROUND = np.array([40, 42, 48], dtype=np.float32)
SHADE = np.array([36, 48, 94], dtype=np.float32)
CROWN = np.array([31, 90, 74], dtype=np.float32)
ALPHA = 200 / 255


def mosaic(path: Path, bounds: list[float]) -> npt.NDArray[np.uint8]:
    """Palette indices of every tile of ZOOM over the bounds, as one array."""
    west, south, east, north = bounds
    tiles = list(mercantile.tiles(west, south, east, north, [ZOOM]))
    x0, y0 = min(t.x for t in tiles), min(t.y for t in tiles)
    width = (max(t.x for t in tiles) - x0 + 1) * TILE_SIZE
    height = (max(t.y for t in tiles) - y0 + 1) * TILE_SIZE
    out = np.zeros((height, width), dtype=np.uint8)
    with open(path, "rb") as handle:
        reader = Reader(MmapSource(handle))
        for tile in tiles:
            data = reader.get(ZOOM, tile.x, tile.y)
            if data is None:
                continue  # a blank tile: nothing but index 0 or outside
            image = Image.open(io.BytesIO(data))
            assert image.mode == "P", path
            top, left = (tile.y - y0) * TILE_SIZE, (tile.x - x0) * TILE_SIZE
            out[top : top + TILE_SIZE, left : left + TILE_SIZE] = np.array(image)
    return out


def paint(
    cast: npt.NDArray[np.uint8],
    canopy: npt.NDArray[np.uint8],
    *,
    skyline: bool,
    trees: bool,
    leaves: bool,
) -> Image.Image:
    lut = np.array(
        [
            cast_class_is_painted(index, skyline=skyline, trees=trees, leaves=leaves)
            for index in range(256)
        ]
    )
    image = np.broadcast_to(GROUND, (*cast.shape, 3)).copy()
    shade = lut[cast]
    image[shade] = image[shade] * (1 - ALPHA) + SHADE * ALPHA
    crowns = canopy == CANOPY_CLASS_EVERGREEN
    if leaves:
        crowns |= canopy == CANOPY_CLASS_DECIDUOUS
    image[crowns] = image[crowns] * (1 - ALPHA) + CROWN * ALPHA
    return Image.fromarray(image.astype(np.uint8))


manifest = json.loads((TILES / MANIFEST_FILENAME).read_text(encoding="utf-8"))
assert manifest["schema_version"] == 3, "not a tile tree by causes"
(entry,) = [item for item in manifest["instants"] if item["id"] == INSTANT]
bounds = manifest["bounds_wgs84"]
cast = mosaic(TILES / str(entry["urls"]["cast"]).split("?")[0], bounds)
canopy = mosaic(TILES / CANOPY_TILES_FILENAME, bounds)
panels = [
    ("Edificios y arboles, con hoja", True, True, True),
    ("Solo arboles, con hoja", False, True, True),
    ("Solo arboles, sin hoja", False, True, False),
    ("Solo edificios y relieve", True, False, True),
]
scale = 1
height, width = cast.shape
font = ImageFont.load_default(size=22)
canvas = Image.new("RGB", (2 * width + 30, 2 * height + 90), (15, 16, 20))
draw = ImageDraw.Draw(canvas)
for i, (title, skyline, trees, leaves) in enumerate(panels):
    x = 10 + (i % 2) * (width + 10)
    y = 40 + (i // 2) * (height + 45)
    canvas.paste(paint(cast, canopy, skyline=skyline, trees=trees, leaves=leaves), (x, y))
    draw.text(
        (x, y - 30), f"{title} - {entry['date']} {entry['time']}", fill=(230, 230, 230), font=font
    )
OUT.parent.mkdir(parents=True, exist_ok=True)
canvas.save(OUT)
print(f"saved {OUT} ({width}x{height} px per panel at z{ZOOM})")
