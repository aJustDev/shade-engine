"""How much shade the union of the skylines by cause loses against the full one.

Fase 14 decides shade as "the skyline without trees holds it, or the trees do",
each skyline interpolated in azimuth on its own. The full cube is the maximum
of the three sector by sector, but interpolating a maximum gives a little more
than the maximum of the interpolations, so a pixel between two sectors can be
shade by the full cube and sun by the union. This counts those pixels, with
leaves, over the ladder instants of an artifact directory.

Since step 9 the build writes no ``horizon.tif``; the full horizon is taken
here as what it is by construction, the maximum of the three cubes sector by
sector (the 0.115% of the milestone was measured against the swept one, and
the two are bit-identical).

    uv run python bench/f14_union_gap.py [artifact_dir]

shade-docs: milestones/fase-14-sombra-de-arbol-y-hoja-caduca.md
"""

import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import rasterio

from shade_core.artifacts import load_metadata
from shade_core.solar import sun_position
from shade_pipeline.shade_raster import STATE_SUN, InstantSources
from shade_pipeline.tiles import bounds_wgs84

ART = sys.argv[1] if len(sys.argv) > 1 else "data/cities/barcelona-test/v1"
DAYS = ("2026-12-21", "2026-03-21", "2026-06-21")
HOURS = (9, 11, 13, 15, 17)

metadata = load_metadata(ART)
west, south, east, north = bounds_wgs84(metadata.crs, metadata.bbox)
lat, lon = (south + north) / 2, (west + east) / 2
zone = ZoneInfo("Europe/Madrid")
total_lost = total_gained = total_shade = 0
for day in DAYS:
    for hour in HOURS:
        sun = sun_position(
            lat, lon, datetime.fromisoformat(f"{day}T{hour:02d}:00").replace(tzinfo=zone)
        )
        if not sun.is_up:
            continue
        with InstantSources(ART, sun) as sources:
            union = sources.cause_states(0, sources.rows)[0] != STATE_SUN
            cubes = [sources._noveg, sources._evergreen, sources._deciduous]
            flanks = [sources._flanks(cube, 0, sources.rows) for cube in cubes if cube is not None]
            lower = np.maximum.reduce([low for low, _ in flanks])
            upper = np.maximum.reduce([up for _, up in flanks])
            full = np.float64(sun.elevation_deg) < sources._interpolate(lower, upper)
            with rasterio.open(f"{ART}/canopy.tif") as src:
                full |= src.read(1) != 0
        lost = int((full & ~union).sum())
        gained = int((union & ~full).sum())
        total_lost += lost
        total_gained += gained
        total_shade += int(full.sum())
        print(
            f"{day} {hour:02d}:00 elev {sun.elevation_deg:5.1f}: full shade {full.mean():6.2%}, "
            f"lost by the union {lost:6d} px ({lost / max(1, full.sum()):.3%} of the shade), "
            f"gained {gained} px"
        )
print(
    f"all instants: lost {total_lost} px, {total_lost / total_shade:.3%} of the shade; "
    f"gained {total_gained} px"
)
print(f"(of the maximum of the three cubes and the union, over {ART})")
