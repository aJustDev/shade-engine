"""Download the PNOA sheets listed in data/lidar/pendientes-cnig.txt.

``shade-engine build`` downloads every tile its padded bbox needs and then
selects the covering files; this script downloads exactly the sheets the
pendientes file lists, into the cache directory each city block names
(``# cordoba -> data/lidar/cordoba/``), through the same CNIG driver: one
browser-signed reCAPTCHA token per tile, the gated download endpoints, the
1 s courtesy throttle and the LAZ magic validation. Only the download half
of ``CnigSource.files_covering`` runs: the full method would also demand
the whole bbox grid (more sheets than the list) and re-check that the cache
covers the padded bbox, which a sheet list has no reason to satisfy.

Sheets already cached as valid LAZ are skipped, so the script is rerunnable.
The anonymous session limit (~20 downloads per session) ends a city's attempt
with a loud message; the city is then retried under a new session -- new
client, new browser -- up to four times, resuming from what is on disk, which
is how lucena's 42 sheets get down in one command. A city that exhausts its
attempts, or a sheet the catalog does not list at all, stops the run: exit
status 1, and the next invocation resumes from the cache.

    uv run python scripts/download_pendientes.py
"""

import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from shade_core.config import load_city
from shade_pipeline.cnig import (
    CnigError,
    CnigSource,
    _is_valid_laz,
    new_client,
    parse_tile_name,
)
from shade_pipeline.grid import buffer_pixels
from shade_pipeline.sources import CoverageError

_STARTED = time.monotonic()

# A city gets this many sessions before the run gives up on it: the limit is
# ~20 downloads per anonymous session, so lucena's 42 sheets need three.
_MAX_ATTEMPTS = 4
# Pause between sessions of the same city, out of courtesy and to let a
# flapping network settle.
_SESSION_PAUSE_S = 5.0

_CITY_LINE = re.compile(r"^#\s+(\S+)\s+->\s+(\S+)\s*$")


@dataclass
class Block:
    """One city block of the pendientes file: city id, cache dir and sheet keys."""

    city: str
    dest: Path
    keys: set[tuple[int, int]]


def say(message: str) -> None:
    print(f"[{time.monotonic() - _STARTED:6.1f}s] {message}", flush=True)


def parse_blocks(path: Path) -> list[Block]:
    """Read the pendientes file into one Block per ``# city -> dest/`` header.

    Every following ``label: token token ...`` line contributes its tokens;
    each token is a tile-name glob (``PNOA-*-339-4194-*.laz``) whose
    ``(easting_km, northing_km)`` key :func:`~shade_pipeline.cnig.parse_tile_name`
    extracts. Both sections count -- imprescindibles and margen alike: the
    file lists what the cities still need, and the download order is the
    driver's (sorted keys), not the file's.
    """
    blocks: list[Block] = []
    current: Block | None = None
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        header = _CITY_LINE.match(line)
        if header is not None:
            if current is not None:
                blocks.append(current)
            current = Block(header.group(1), Path(header.group(2)), set())
            continue
        if current is None:
            raise SystemExit(f"{path}:{lineno}: sheet line before any '# city -> dest' header")
        parts = line.split(":", 1)
        if len(parts) != 2:
            raise SystemExit(f"{path}:{lineno}: expected 'label: PNOA-*... ' but got {line!r}")
        for token in parts[1].split():
            key = parse_tile_name(token)
            if key is None:
                raise SystemExit(f"{path}:{lineno}: no tile key in {token!r}")
            current.keys.add(key)
    if current is not None:
        blocks.append(current)
    if not blocks:
        raise SystemExit(f"{path}: no '# city -> dest' header found")
    return blocks


def missing_sheets(cache_dir: Path, keys: set[tuple[int, int]]) -> set[tuple[int, int]]:
    """The listed keys that are not cached as valid LAZ yet.

    The rule :meth:`CnigSource._missing_tiles` applies to its bbox grid, with
    the pendientes list in its place: a cached file whose key is listed and
    whose bytes start with the LAZ magic counts as downloaded; a listed key
    whose file is empty or is not LAZ is deleted here, so this run downloads
    it again.
    """
    cached: set[tuple[int, int]] = set()
    tiles = [
        *cache_dir.glob("*.laz", case_sensitive=False),
        *cache_dir.glob("*.las", case_sensitive=False),
    ]
    for path in tiles:
        key = parse_tile_name(path.name)
        if key is None or key not in keys:
            continue
        if path.stat().st_size > 0 and _is_valid_laz(path):
            cached.add(key)
        else:
            path.unlink()
    return keys - cached


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    blocks = parse_blocks(root / "data" / "lidar" / "pendientes-cnig.txt")
    stopped = False
    for block in blocks:
        config = load_city(root / "cities" / f"{block.city}.yaml")
        pad = buffer_pixels(config.horizon_max_distance_m, config.resolution_m)
        buffer_m = pad * config.resolution_m
        cache_dir = root / block.dest
        cache_dir.mkdir(parents=True, exist_ok=True)
        missing: set[tuple[int, int]] = missing_sheets(cache_dir, block.keys)
        say(f"== {block.city}: {len(missing)} of {len(block.keys)} listed sheets to download")
        if not missing:
            say(f"== {block.city}: all listed sheets already cached under {cache_dir}")
            continue
        attempt = 0
        while missing and attempt < _MAX_ATTEMPTS:
            attempt += 1
            if attempt > 1:
                say(
                    f"== {block.city}: {len(missing)} sheets left, "
                    f"attempt {attempt} of {_MAX_ATTEMPTS}"
                )
            source = CnigSource(
                cache_dir,
                config.crs,
                cod_serie=config.sources.get("pnoa_series", "LIDA3"),
                progress=say,
            )
            # The download half of files_covering, called directly: the method
            # would recompute the missing set from the bbox grid instead of the
            # list, and finish with a coverage selection this job does not need.
            try:
                with source._tokens() as token, new_client() as client:
                    source._download(client, token, config.bbox, buffer_m, missing)
                missing = set()
            except CoverageError as exc:
                # The catalog does not list the sheet at all; a new session
                # would ask the same question and hear the same answer.
                stopped = True
                say(f"== {block.city}: stopped: {exc}")
                break
            except CnigError as exc:
                # The session limit or a transient failure ended this attempt.
                # The tiles that landed are cached, so the next one -- new
                # client, new browser, new session -- resumes from them.
                say(f"== {block.city}: attempt {attempt} stopped: {exc}")
                if attempt == _MAX_ATTEMPTS:
                    stopped = True
                    say(f"== rerun to resume {block.city} from what is on disk")
                else:
                    missing = missing_sheets(cache_dir, block.keys)
                    time.sleep(_SESSION_PAUSE_S)
    if stopped:
        sys.exit(1)


if __name__ == "__main__":
    main()
