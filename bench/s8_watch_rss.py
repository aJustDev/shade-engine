"""S8.0: resident memory of a running build, sampled from outside, by process.

The build already closes every phase with its own memory (`build.phase`, the
``rss_*`` fields of each ``phase`` event), but that is the parent's ``VmHWM``:
a high-water mark that never comes down, that mixes anonymous memory with the
memmapped cubes the kernel can drop, and that cannot see the sweep workers at
all. Whether Barcelona fits is a question about the anonymous memory of the
whole tree at its worst moment, so this samples exactly that.

Every ``--interval`` seconds it walks ``/proc/<pid>/task/*/children``
recursively (no psutil in the workspace) and writes one CSV row: wall time,
the parent's anonymous and file-backed PSS, the sum over its descendants,
and the memory the whole machine has in use.
It exits when the pid does.

Launch the build without the ``uv run`` wrapper, so the pid is the build::

    .venv/bin/shade-engine run montilla --only build ... & \\
      uv run python bench/s8_watch_rss.py --pid $! --out data/bench/s8/build-montilla.csv

With ``run --detach``, the pid it prints is the build.
"""

import argparse
import time
from pathlib import Path


def memory(pid: int) -> tuple[int, int] | None:
    """(Pss_Anon, Pss_File) in bytes, or None if the process is gone.

    PSS and not RSS: the sweep workers are forked and keep the parent's city
    rasters as shared copy-on-write pages, which every child's ``RssAnon``
    counts in full. Summing sixteen of those counted the same DSM sixteen
    times (16 GiB "anonymous" on Montilla, the first try). PSS divides each
    shared page among the processes sharing it, so the sum over the tree is
    the physical memory the tree really holds.
    """
    try:
        text = Path(f"/proc/{pid}/smaps_rollup").read_text()
    except OSError:
        return None
    found = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if key in ("Pss_Anon", "Pss_File"):
            found[key] = int(rest.split()[0]) * 1024
    if len(found) < 2:
        return None  # a zombie has no mappings
    return found["Pss_Anon"], found["Pss_File"]


def system_used() -> int:
    """MemTotal - MemAvailable: the whole machine, as the OOM killer sees it."""
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, rest = line.partition(":")
        info[key] = int(rest.split()[0]) * 1024
    return info["MemTotal"] - info["MemAvailable"]


def descendants(pid: int) -> list[int]:
    found: list[int] = []
    stack = [pid]
    while stack:
        current = stack.pop()
        try:
            tasks = list(Path(f"/proc/{current}/task").iterdir())
        except OSError:
            continue
        for task in tasks:
            try:
                children = (task / "children").read_text().split()
            except OSError:
                continue
            for child in map(int, children):
                found.append(child)
                stack.append(child)
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=0.5)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as sink:
        sink.write("t,parent_anon,parent_file,children_anon,children_file,children,system_used\n")
        while True:
            parent = memory(args.pid)
            if parent is None:
                break
            anon = file = count = 0
            for child in descendants(args.pid):
                child_memory = memory(child)
                if child_memory is None:
                    continue
                anon += child_memory[0]
                file += child_memory[1]
                count += 1
            sink.write(f"{time.time():.2f},{parent[0]},{parent[1]},{anon},{file},{count},{system_used()}\n")
            sink.flush()
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
