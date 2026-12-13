"""What the tree cast-shade layer shows with the buildings off: today, option 2, exact.

2026-12-13, on 600 x 600 m of Barcelona's Eixample dreta. The viewer's "Sombra
que anaden los arboles" set holds only the shade nothing but the trees would
cast; where a building would also shade, the pixel goes to the building set
(``STATE_SHADE_BOTH``), so with the buildings off the trees' shadow looks thin.
This compares, outside the crowns and off the roofs:

- today: ``STATE_SHADE_VEGETATION``;
- option 2: that plus ``STATE_SHADE_BOTH`` (a third set lit by either toggle);
- exact: a vegetation-only horizon over the patch, computed here (buildings
  felled to the DTM, 14 s for the patch), against the sun.

Measured on the default patch:

    21 dic 13:00  hoy 10.6%  opcion 2 39.8%  exacta 69.8%
    21 jun 13:00  hoy 16.7%  opcion 2 19.9%  exacta 26.9%

Writes the three panels per date, and a zoom, as PNG with the tiles' colours.

    uv run python bench/tree_shade_exact_probe.py [artifact_dir x0 y0 out_dir]

shade-docs: ROADMAP.md
"""

import os
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.windows import Window

from shade_core.shade import Landcover
from shade_core.solar import sun_position
from shade_pipeline.horizon import ANGLE_MAX_DEG, HorizonParams, quantized_horizon_block
from shade_pipeline.shade_raster import compute_state_raster

ART = sys.argv[1] if len(sys.argv) > 1 else "data/cities/barcelona/v1"
X0, Y0 = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (430450, 4582350)
OUT = sys.argv[4] if len(sys.argv) > 4 else "data/bench/tree-shade"
SIZE, PAD = 600, 500  # the patch, and the sweep radius around it
os.makedirs(OUT, exist_ok=True)
params = HorizonParams()
t0 = time.monotonic()
with rasterio.open(f"{ART}/dsm.tif") as s:
    T = s.transform
    col = int(X0 - PAD - T.c)
    row = int(T.f - (Y0 + SIZE + PAD))
    big = Window(col, row, SIZE + 2 * PAD, SIZE + 2 * PAD)
    dsm = s.read(1, window=big)
with rasterio.open(f"{ART}/dtm.tif") as s:
    dtm = s.read(1, window=big)
with rasterio.open(f"{ART}/landcover.tif") as s:
    lc = s.read(1, window=big)
inner = (PAD, PAD + SIZE, PAD, PAD + SIZE)
# Vegetation-only world: buildings felled to the ground they stand on.
dsm_veg = np.where(lc == Landcover.BUILDING, dtm, dsm)
lc_veg = np.where(lc == Landcover.BUILDING, Landcover.GROUND, lc).astype(np.uint8)
veg_q, _, terrain_q = quantized_horizon_block(
    dsm_veg, dtm, lc_veg, 1.0, params, inner, float(np.nanmin(dtm))
)
print(f"vegetation-only cube for {SIZE}x{SIZE} in {time.monotonic() - t0:.0f}s")

r0, r1 = int(T.f - (Y0 + SIZE)), int(T.f - Y0)
c0, c1 = int(X0 - T.c), int(X0 + SIZE - T.c)
lc_in = lc[PAD : PAD + SIZE, PAD : PAD + SIZE]
with rasterio.open(f"{ART}/canopy.tif") as s:
    canopy = s.read(1, window=Window(c0, r0, SIZE, SIZE)) != 0
roof = lc_in == Landcover.BUILDING
zone = ZoneInfo("Europe/Madrid")
scale = ANGLE_MAX_DEG / 255.0


def interp(cube, sun):
    pos = (sun.azimuth_deg % 360.0) / (360.0 / params.sectors)
    lo = int(pos) % params.sectors
    hi = (lo + 1) % params.sectors
    f = pos - int(pos)
    return (1 - f) * cube[lo].astype(np.float32) * np.float32(scale) + f * cube[hi].astype(
        np.float32
    ) * np.float32(scale)


SHADE = np.array([36, 48, 94])
CANOPY = np.array([31, 90, 74])
A = 200 / 255
GROUND = np.array([40, 42, 48])
ROOF = np.array([22, 23, 27])


def paint(mask):
    img = np.where(roof[..., None], ROOF, GROUND).astype(np.float32)
    c = canopy & ~roof
    img[c] = img[c] * (1 - A) + CANOPY * A
    m = mask & ~roof & ~canopy
    img[m] = img[m] * (1 - A) + SHADE * A
    return img.astype(np.uint8)


rows = []
for day in ("2026-12-21", "2026-06-21"):
    sun = sun_position(41.39, 2.17, datetime.fromisoformat(f"{day}T13:00").replace(tzinfo=zone))
    st = compute_state_raster(ART, sun)[r0:r1, c0:c1]
    today = st == 2
    option2 = (st == 2) | (st == 4)
    exact = np.float64(sun.elevation_deg) < interp(veg_q, sun)
    street = ~roof & ~canopy

    def pct(mask, street=street):
        return 100 * (mask & street).sum() / street.sum()

    print(
        f"{day} 13:00 elev {sun.elevation_deg:.1f}: street outside crowns in tree shade:"
        f" today {pct(today):.1f}%, option 2 {pct(option2):.1f}%, exact {pct(exact):.1f}%;"
        f" exact missed by option 2 {pct(exact & ~option2):.1f}%,"
        f" option 2 not in exact {pct(option2 & ~exact):.1f}%"
    )
    rows.append((day, [paint(today), paint(option2), paint(exact)]))

font = ImageFont.load_default(size=20)
W = SIZE * 3 + 40
H = (SIZE + 40) * 2 + 10
canvas = Image.new("RGB", (W, H), (15, 16, 20))
draw = ImageDraw.Draw(canvas)
titles = ["Hoy", "Opcion 2 (solo arbol + los dos)", "Exacta (horizonte solo vegetacion)"]
for i, (day, panels) in enumerate(rows):
    y = i * (SIZE + 40) + 30
    for j, p in enumerate(panels):
        x = 10 + j * (SIZE + 10)
        canvas.paste(Image.fromarray(p), (x, y))
        draw.text(
            (x, y - 26),
            f"{titles[j]} - {'21 dic' if day.endswith('12-21') else '21 jun'} 13:00",
            fill=(230, 230, 230),
            font=font,
        )
canvas.save(f"{OUT}/sombra-arbol-prueba.png")
print("saved")

# Zoomed view: 220 x 220 m in the middle, x3, December only, plus the street shares.
z0, z1 = 190, 410
dec = rows[0][1]
Z = 3
S = (z1 - z0) * Z
canvas = Image.new("RGB", (S * 3 + 40, S + 50), (15, 16, 20))
draw = ImageDraw.Draw(canvas)
for j, p in enumerate(dec):
    crop = Image.fromarray(p[z0:z1, z0:z1]).resize((S, S), Image.NEAREST)
    x = 10 + j * (S + 10)
    canvas.paste(crop, (x, 40))
    draw.text((x, 10), titles[j] + " - 21 dic 13:00", fill=(230, 230, 230), font=font)
canvas.save(f"{OUT}/sombra-arbol-prueba-zoom.png")
print("zoom saved")
