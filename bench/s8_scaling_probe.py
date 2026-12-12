"""S8.4: how many render workers Barcelona can use before the disk says no.

Three batches of the real render (`shade-engine tiles barcelona --resume`),
each with W workers on W different instants of the declination ladder -- 8,
16 and 31 workers by default, so the batches add up to 55 of the 83 instants
and the final render resumes over them instead of throwing the machine time
away. The first batch also renders the three static sets.

Every batch is watched from outside by ``s8_watch_rss.py`` (the pool's
anonymous memory, by PSS) and ``s8_watch_system.py`` (I/O pressure, disk
throughput, page cache, scratch on disk and on /tmp). ``summary`` reads the
logs and the CSVs back: wall time, per-unit time against one worker alone
(13.3 min for a Barcelona instant, measured in S8.3), instants per hour, and
whether the pool waited on the disk.

    uv run python bench/s8_scaling_probe.py run 8 16 31    # detached, hours
    uv run python bench/s8_scaling_probe.py summary 8 16 31
"""

import csv
import re
import statistics
import subprocess
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

from shade_pipeline.tiles import season_preset_instants

OUT = Path("data/bench/s8")
CITY = "barcelona"
DEVICE = "sdd"
SINGLE_WORKER_S = 797.3  # one Barcelona instant, one worker, S8.3
_DONE = re.compile(r"\] (\S+) done in (?:(\d+)h )?(?:(\d+)m )?(?:(\d+)s)?")


def instants() -> list[str]:
    return [f"{when:%Y-%m-%dT%H:%M}" for when in season_preset_instants(ZoneInfo("Europe/Madrid"))]


def run(widths: list[int]) -> None:
    ladder = instants()
    offset = 0
    for width in widths:
        batch = ladder[offset : offset + width]
        offset += width
        log = OUT / f"probe-w{width}.log"
        command = [".venv/bin/shade-engine", "tiles", CITY, "--workers", str(width), "--resume"]
        for when in batch:
            command += ["--at", when]
        with log.open("w") as sink:
            render = subprocess.Popen(command, stdout=sink, stderr=subprocess.STDOUT)
            watchers = [
                subprocess.Popen(
                    [
                        sys.executable,
                        "bench/s8_watch_rss.py",
                        "--pid",
                        str(render.pid),
                        "--out",
                        str(OUT / f"probe-w{width}-rss.csv"),
                        "--interval",
                        "2",
                    ]
                ),
                subprocess.Popen(
                    [
                        sys.executable,
                        "bench/s8_watch_system.py",
                        "--pid",
                        str(render.pid),
                        "--device",
                        DEVICE,
                        "--work",
                        f"data/cities/{CITY}",
                        "--out",
                        str(OUT / f"probe-w{width}-system.csv"),
                    ]
                ),
            ]
            code = render.wait()
            for watcher in watchers:
                watcher.wait()
        if code != 0:
            raise SystemExit(f"batch of {width} workers failed with {code}; see {log}")


def _seconds(match: re.Match[str]) -> int:
    hours, minutes, seconds = (int(group or 0) for group in match.groups()[1:])
    return hours * 3600 + minutes * 60 + seconds


def summary(widths: list[int]) -> None:
    mib = 1024 * 1024
    for width in widths:
        log = (OUT / f"probe-w{width}.log").read_text()
        units = {m.group(1): _seconds(m) for m in _DONE.finditer(log)}
        instant_times = [s for label, s in units.items() if not label.endswith(".pmtiles")]
        with (OUT / f"probe-w{width}-system.csv").open() as handle:
            system = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(handle)]
        with (OUT / f"probe-w{width}-rss.csv").open() as handle:
            rss = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(handle)]
        wall = system[-1]["t"] - system[0]["t"] if system else 0.0
        median = statistics.median(instant_times) if instant_times else 0.0
        tree = max((r["parent_anon"] + r["children_anon"]) / mib for r in rss)
        print(
            f"W={width:2}: {len(instant_times)} instants in {wall / 60:.1f} min wall"
            f" ({3600 * len(instant_times) / wall:.1f}/h);"
            f" per instant median {median / 60:.1f} min"
            f" ({median / SINGLE_WORKER_S:.2f}x one worker alone)"
        )
        print(
            f"      io some/full avg {statistics.mean(r['io_some'] for r in system):.1f}/"
            f"{statistics.mean(r['io_full'] for r in system):.1f}%,"
            f" read {statistics.mean(r['read_mb_s'] for r in system):.0f} MB/s"
            f" (max {max(r['read_mb_s'] for r in system):.0f}),"
            f" write {statistics.mean(r['write_mb_s'] for r in system):.0f} MB/s;"
            f" cache {min(r['cached_mib'] for r in system) / 1024:.1f}-"
            f"{max(r['cached_mib'] for r in system) / 1024:.1f} GiB,"
            f" dirty max {max(r['dirty_mib'] for r in system):.0f} MiB;"
            f" scratch max {max(r['work_mib'] for r in system) / 1024:.1f} GiB,"
            f" /tmp max {max(r['tmp_used_mib'] for r in system) / 1024:.1f} GiB;"
            f" pool anon {tree / 1024:.1f} GiB,"
            f" available min {min(r['available_mib'] for r in system) / 1024:.1f} GiB"
        )


if __name__ == "__main__":
    widths = [int(value) for value in sys.argv[2:]] or [8, 16, 31]
    {"run": run, "summary": summary}[sys.argv[1]](widths)
