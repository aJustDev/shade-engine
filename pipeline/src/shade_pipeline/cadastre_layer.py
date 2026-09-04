"""The ``cadastre`` step: fetch the registered footprints and put them beside ours.

Its own step of the chain, between ``graph`` and ``tiles``, for the reason
``graph`` sits where it sits: a network fetch that takes minutes should run
before a render that takes an hour, and fail -- if it fails -- where failing
costs nothing. It used to be the tail of the tile render, and on 2026-09-04 a
connection losing half its packets kept ``tiles`` "running" for twenty silent
minutes and dropped five windows inside the computation area without a line
in any log. Optional in the chain (:data:`shade_pipeline.runner.OPTIONAL`),
noted by ``publish`` when missing or incomplete, and re-runnable on its own:
``shade-engine run <city> --only cadastre``.

What it writes lives under ``tiles/`` next to the LiDAR outlines it is a
second opinion to (``shade-docs: decisions/ADR-030-dos-fuentes-de-edificio.md``):
the layer, a summary of how it was fetched, and -- when the manifest already
exists -- the keys the viewer reads. The render rewrites ``index.json`` whole
and copies the summary back in, so the two orders (cadastre first, or tiles
first) end in the same manifest.
"""

import json
import time
from collections.abc import Callable
from pathlib import Path

from shade_core.config import CityConfig
from shade_pipeline.cadastre import (
    CADASTRE_FILENAME,
    CADASTRE_SUMMARY_FILENAME,
    CATASTRO_ATTRIBUTION,
    CadastreError,
    CadastreResult,
    CadastreSource,
    manifest_entries,
)
from shade_pipeline.events import EventSink
from shade_pipeline.outlines import outlines_geojson
from shade_pipeline.tiles import MANIFEST_FILENAME, TILES_DIRNAME


def write_cadastre_layer(
    config: CityConfig,
    artifact_dir: Path,
    source: CadastreSource,
    *,
    progress: Callable[[str], None],
    events: EventSink | None = None,
) -> CadastreResult:
    """Fetch the city's registered footprints and write the layer and its summary.

    A layer that is not written has its files **removed**, because the manifest
    advertises the key by asking the directory what is on disk; a stale
    ``cadastre.geojson`` left behind would be served as this run's answer.

    Raises :class:`CadastreError` when the service answered **no** window at
    all: that is an outage, and an outage recorded as "the cadastre had
    nothing here" would never be retried. A partial answer is written, counted
    and reported -- half a city drawn beats none -- and the count is what
    ``publish`` reads to say so.
    """
    tiles_dir = artifact_dir / TILES_DIRNAME
    tiles_dir.mkdir(parents=True, exist_ok=True)
    result = source.fetch_report(config.bbox, config.crs, progress=progress, events=events)
    for line in result.failures:
        progress(f"cadastre window lost: {line}")

    if result.windows and result.answered == 0:
        _remove(tiles_dir)
        declare_in_manifest(tiles_dir)
        first = result.failures[0] if result.failures else "no reason recorded"
        raise CadastreError(
            f"the cadastre answered none of {result.windows} windows ({first}); "
            f"nothing written, re-run when the service is reachable"
        )

    if result.polygons:
        (tiles_dir / CADASTRE_FILENAME).write_text(
            outlines_geojson(result.polygons, config.crs) + "\n", encoding="utf-8"
        )
        (tiles_dir / CADASTRE_SUMMARY_FILENAME).write_text(
            json.dumps(result.summary(), indent=2) + "\n", encoding="utf-8"
        )
        progress(
            f"{CADASTRE_FILENAME}: {len(result.polygons)} registered footprints from "
            f"{result.answered} of {result.windows} windows"
            + (f", {result.failed} lost" if result.failed else "")
        )
    else:
        _remove(tiles_dir)
        progress(f"{CADASTRE_FILENAME}: the cadastre had nothing here; layer not written")
    declare_in_manifest(tiles_dir)
    return result


def _remove(tiles_dir: Path) -> None:
    (tiles_dir / CADASTRE_FILENAME).unlink(missing_ok=True)
    (tiles_dir / CADASTRE_SUMMARY_FILENAME).unlink(missing_ok=True)


def declare_in_manifest(tiles_dir: Path) -> bool:
    """Make ``index.json`` agree with what is on disk; returns whether it changed.

    The sibling of :func:`shade_pipeline.basemap.declare_in_manifest`, for the
    same reason: the real order is not always the chain's. A city whose pyramid
    was rendered while the cadastre was unreachable gets the layer later, and
    re-rendering an hour of tiles to write two keys would be absurd.
    """
    manifest_path = tiles_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest_entries(tiles_dir, int(time.time()))
    attribution = [item for item in manifest.get("attribution", []) if item != CATASTRO_ATTRIBUTION]
    if entries:
        attribution.append(CATASTRO_ATTRIBUTION)
    updated = {
        key: value for key, value in manifest.items() if key not in ("cadastre_url", "cadastre")
    }
    updated.update(entries)
    updated["attribution"] = attribution
    # A layer on disk always gets a fresh ``?v=`` stamp: the file may have just
    # been rewritten, and the stamp is what makes a browser fetch it again.
    # With no layer the manifest changes only if it still claimed one.
    if not entries and updated == manifest:
        return False
    manifest_path.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
    return True
