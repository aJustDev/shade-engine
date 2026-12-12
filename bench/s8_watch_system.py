"""S8.4: what a wide render pool does to the machine, sampled while it runs.

Since S8.3 a render worker needs ~1 GiB, so on Barcelona the pool is no longer
bound by RAM; what can bind it is the disk. Every worker writes its unit's
stack (18 B per city pixel, ~4.3 GB) and the warper rereads it once per zoom;
with tens of workers the stacks no longer fit in the page cache and the
rereads go cold. This samples, every ``--interval`` seconds until ``--pid``
exits, the numbers that tell RAM-bound, CPU-bound and I/O-bound apart:

- ``/proc/pressure/io``: share of time some / all tasks waited on I/O (avg10);
- ``/proc/diskstats`` for ``--device``: read and write MB/s since the last row;
- ``/proc/meminfo``: page cache, dirty and writeback pages, shmem (tmpfs),
  and what is still available;
- the bytes under ``--work`` (the render's ``.tiles-work-*`` directories) and
  the space used on ``/tmp``.

    uv run python bench/s8_watch_system.py --pid PID --device sdd \\
        --work data/cities/barcelona --out data/bench/s8/probe-w16-system.csv
"""

import argparse
import os
import time
from pathlib import Path

SECTOR = 512


def pressure() -> tuple[float, float]:
    some = full = 0.0
    for line in Path("/proc/pressure/io").read_text().splitlines():
        kind, _, rest = line.partition(" ")
        avg10 = float(rest.split()[0].split("=")[1])
        if kind == "some":
            some = avg10
        elif kind == "full":
            full = avg10
    return some, full


def sectors(device: str) -> tuple[int, int]:
    for line in Path("/proc/diskstats").read_text().splitlines():
        fields = line.split()
        if fields[2] == device:
            return int(fields[5]), int(fields[9])
    raise SystemExit(f"no device {device} in /proc/diskstats")


def meminfo() -> dict[str, int]:
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, rest = line.partition(":")
        info[key] = int(rest.split()[0]) * 1024
    return info


def work_bytes(root: Path) -> int:
    total = 0
    for work in root.glob(".tiles-work-*"):
        for directory, _dirs, files in os.walk(work):
            for name in files:
                try:
                    total += (Path(directory) / name).stat().st_size
                except OSError:
                    pass  # a unit finished and took its stack with it
    return total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=5.0)
    args = parser.parse_args()
    mib = 1024 * 1024
    last_read, last_write = sectors(args.device)
    last_t = time.time()
    with args.out.open("w") as sink:
        sink.write(
            "t,io_some,io_full,read_mb_s,write_mb_s,cached_mib,dirty_mib,writeback_mib,"
            "shmem_mib,available_mib,work_mib,tmp_used_mib\n"
        )
        while Path(f"/proc/{args.pid}").exists():
            time.sleep(args.interval)
            now = time.time()
            read, write = sectors(args.device)
            elapsed = max(now - last_t, 1e-6)
            read_rate = (read - last_read) * SECTOR / mib / elapsed
            write_rate = (write - last_write) * SECTOR / mib / elapsed
            last_read, last_write, last_t = read, write, now
            some, full = pressure()
            info = meminfo()
            tmp = os.statvfs("/tmp")
            tmp_used = (tmp.f_blocks - tmp.f_bfree) * tmp.f_frsize
            sink.write(
                f"{now:.1f},{some},{full},{read_rate:.1f},{write_rate:.1f},"
                f"{info['Cached'] // mib},{info['Dirty'] // mib},{info['Writeback'] // mib},"
                f"{info['Shmem'] // mib},{info['MemAvailable'] // mib},"
                f"{work_bytes(args.work) // mib},{tmp_used // mib}\n"
            )
            sink.flush()


if __name__ == "__main__":
    main()
