"""What the machine can actually give the build, and what a sweep worker costs.

Parallel sweeps fail in one spectacular way: the OOM killer takes a worker at
hour 9 of 12 and the build dies with nothing to show. So the check happens
*before* the pool is created, never during, and it asks the right authority.

That authority is the cgroup, not the host. ``compose.yml`` runs the pipeline
service under ``mem_limit: 6g`` and ``cpus: 3``, and inside that container
``/proc/meminfo`` still reports the host's RAM while ``os.cpu_count()`` still
reports the host's cores -- a CPU quota is not an affinity mask. Reading the
cgroup v2 files is the only way to see the real budget; everything degrades to
the host view when they are absent (a laptop, a plain systemd scope).
"""

import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Final

from shade_pipeline import strips

CGROUP_ROOT: Final = Path("/sys/fs/cgroup")
HEADROOM: Final = 0.8
"""Fraction of the available memory a sweep may plan to occupy.

The estimate below models the arrays the code allocates; it cannot model the
allocator's retention, the interpreter's own pages or whatever else shares the
box. One fifth in reserve is what turns a model into a guardrail.
"""


class MemoryBudgetError(ValueError):
    """The requested workers do not fit in the memory this machine can give."""


def _cgroup_dir() -> Path | None:
    """This process's cgroup v2 directory, or None outside cgroup v2.

    In a container ``/sys/fs/cgroup`` is already the namespaced root and the
    path is ``/``; on a normal host it is the long systemd slice path.
    """
    try:
        for line in Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines():
            hierarchy, _, rest = line.partition(":")
            if hierarchy == "0":  # v2 unified hierarchy: 0::<path>
                return CGROUP_ROOT / rest.partition(":")[2].lstrip("/")
    except OSError:
        return None
    return None


def _read_cgroup(name: str) -> str | None:
    """First readable ``name`` walking up from this cgroup towards the root.

    Controller files only exist where the parent enabled the controller, so a
    leaf frequently lacks ``memory.max`` while an ancestor holds the limit that
    actually applies.
    """
    directory = _cgroup_dir()
    while directory is not None:
        try:
            return (directory / name).read_text(encoding="utf-8").strip()
        except OSError:
            pass
        if directory == CGROUP_ROOT or CGROUP_ROOT not in directory.parents:
            return None
        directory = directory.parent
    return None


def _meminfo_available() -> int | None:
    """MemAvailable from /proc/meminfo, in bytes (the host's view)."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError, ValueError, IndexError:
        return None
    return None


def _cgroup_available() -> int | None:
    """Room left in this cgroup's memory limit, in bytes; None if unlimited.

    ``memory.current`` counts the page cache, and this runs right after binning
    has streamed gigabytes of LAZ through it. That cache is reclaimable, so
    subtracting ``memory.stat``'s ``file`` is what keeps the check from
    refusing perfectly sound runs.
    """
    limit = _read_cgroup("memory.max")
    if limit is None or limit == "max":
        return None
    try:
        total = int(limit)
        used = int(_read_cgroup("memory.current") or 0)
    except ValueError:
        return None
    cache = 0
    for line in (_read_cgroup("memory.stat") or "").splitlines():
        key, _, value = line.partition(" ")
        if key == "file":
            try:
                cache = int(value)
            except ValueError:
                cache = 0
            break
    return max(0, total - max(0, used - cache))


def available_bytes() -> int | None:
    """Memory the build may plan to use, or None when nothing is readable.

    The minimum of what the cgroup allows and what the kernel says is free:
    either can be the binding constraint, and being wrong in the optimistic
    direction is what the OOM killer punishes.
    """
    readable = [value for value in (_cgroup_available(), _meminfo_available()) if value is not None]
    return min(readable) if readable else None


def rss_snapshot() -> dict[str, int] | None:
    """This process's resident memory, in bytes: peak, anonymous, file-backed.

    From ``/proc/self/status``: ``VmHWM`` is the high-water mark of the
    resident set, ``RssAnon`` what is really ours right now and ``RssFile``
    the memmapped and shared pages the kernel can drop under pressure. The
    split is the point: a build parent that "touched 9.3 GiB" is a different
    problem if those are cube memmaps than if they are numpy temporaries.
    ``None`` where there is no procfs.
    """
    try:
        text = Path("/proc/self/status").read_text(encoding="utf-8")
    except OSError:
        return None
    wanted = {"VmHWM": "peak", "RssAnon": "anon", "RssFile": "file"}
    found: dict[str, int] = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if key in wanted:
            found[wanted[key]] = int(rest.split()[0]) * 1024
    return found if len(found) == len(wanted) else None


def cpu_budget() -> int:
    """Cores this process may actually use: cgroup quota first, affinity after.

    ``cpus: 3`` in compose is a CFS quota (``"300000 100000"`` = 3 cores), and
    a quota is invisible to both ``os.cpu_count()`` and the affinity mask.
    Informational only -- it names a number in the progress line, it never
    decides how many workers run.
    """
    quota = _read_cgroup("cpu.max")
    if quota is not None and not quota.startswith("max"):
        try:
            allowance, period = (int(part) for part in quota.split())
            return max(1, allowance // period)
        except ValueError:
            pass
    return len(os.sched_getaffinity(0))


def estimate_sweep_worker_bytes(
    sectors: int, tile_size: int, pad_px: int, *, habit_cubes: int = 0, full: bool = True
) -> int:
    """Peak memory of one horizon-sweep worker, deliberately over-estimated.

    Three terms, each an allocation in the tile's call tree: the three uint8
    output cubes it returns, the float32 surfaces it derives from the padded
    window, and the per-sector accumulators plus the ufunc temporaries the
    inner loop churns through. The parent holds one finished tile per worker
    while it writes them into the memmap, so the returned cubes are counted
    once more.

    Erring high is the whole point, and the margin got wider when the sweep
    dropped to float32 (fase 13 S2). Measured on a real tile of montilla-test
    (512 px, 64 sectors, 500 px of pad) by sampling ``/proc/self/statm``:
    float64 grew the process 113.0 MiB against 154.5 modelled (+37% of margin),
    float32 grows it 71.1 MiB against 125.9 (+77%). Note those 113 MiB are not
    the 87 MiB [[ADR-018]] recorded: the kernel has gained an accumulator and a
    whole cube since (ADR-017), so the two numbers do not measure the same
    sweep.

    ``habit_cubes`` counts the horizons by leaf habit (fase 14: evergreen, and
    deciduous when there is any), each one more output cube, one more float32
    surface of the padded window and one more accumulator with its
    temporary. ``full=False`` is the sweep of ADR-034, which no longer keeps
    the full horizon: one output cube, one float32 accumulator and its slope
    temporary fewer, and one uint8 copy of the landcover more (the
    vegetation-free classes the blocker is taken from).
    """
    window = tile_size + 2 * pad_px
    cubes = (2 + int(full) + habit_cubes) * sectors * tile_size * tile_size
    surfaces = (2 + habit_cubes) * window * window * 4 + (0 if full else window * window)
    working = (12 - (0 if full else 2) + 2 * habit_cubes) * tile_size * tile_size * 4
    in_flight = cubes  # the copy the parent holds while filing it away
    return cubes + surfaces + working + in_flight


TILES_STRIP_BYTES_PER_PIXEL: Final = 48
"""Peak bytes one render worker adds per pixel of the strip it is working on.

Since S8.3 a worker never holds a whole-city array: it produces an instant's
fields a strip of rows at a time into a stack on disk and warps from there,
so its peak follows the *strip*, not the city. Measured on Montilla
(2026-12-12, one instant, ``bench/s8_render_peaks.py`` sweeping the strip
height): ``VmHWM`` of 535, 553, 637, 941 and 1,190 MiB at strips of 2.2, 4.4,
6.5, 13.1 and 27.3 Mpx. The write phase holds a floor of ~530 MiB (GDAL's
cache, the warper, the PMTiles writer), and the fields phase grows 33 to 44 B
per strip pixel, not quite linearly. The line through the first and the
fourth point covers all five: 40 B per pixel over :data:`TILES_BASE_BYTES`,
11% above Montilla at its default strip.

The relief unit, which reads a halo of DSM rows and computes the hillshade
per strip, lands at the same height (635 MiB on Montilla). ``build_tiles``
still prints the peak it saw against this model at the end of every render.

Before S8.3 the model was 51 B per pixel of the *bbox*, measured on twelve
Montilla workers on 2026-09-04: 1.6 GiB a worker there, and 11.7 GiB in
Barcelona, which is what capped the phase at a few workers per machine.

The render by cause (fase 14, [[ADR-034]]) carries three horizon margins
instead of two, and its peaks came out above the 40 B and 2 B this model had
(2026-12-14, the self-check at the end of each render): Montilla 851.2 MiB
against 798.4 modelled (2,048-row strip, 3830 x 5370 px), Barcelona ~1,378
MiB against 1,198 (512 rows, 14508 x 16444). Solving the two for the two
coefficients gives 5.4 B more per strip pixel and 0.6 B more per city
pixel; rounded up to 48 and 3, Montilla sits 3% under the model and
Barcelona 7%.
"""
TILES_CITY_BYTES_PER_PIXEL: Final = 3
"""What the write phase still adds per pixel of the city's bbox.

The strip line above was calibrated on Montilla and predicted 743 MiB for a
Barcelona worker; Barcelona measured **1,098 MiB** (2026-12-12, one instant,
default 512-row strip). Its fields phase sat where the line said (622 MiB of
anonymous memory at 7.4 Mpx), but the write phase grew with the city: 490 MiB
of anonymous memory on Montilla, 1,003 on Barcelona. The PMTiles writer's tile
index accounts for ~150 MiB of that at most; the rest is not isolated. Two
bytes per bbox pixel cover it (Barcelona 1,198 MiB modelled, 9% over) and add
under 60 MiB to anything the size of Montilla.
"""
TILES_BASE_BYTES: Final = 460 * 1024 * 1024
"""What one render worker costs over its strip: interpreter, libraries, the
64 MiB GDAL block cache (``shade_raster.GDAL_CACHE_MB``), the warp buffers
and the PMTiles writer. The intercept of the line in
:data:`TILES_STRIP_BYTES_PER_PIXEL`; none of it grows with the city or the zoom.
"""


def estimate_tiles_worker_bytes(rows: int, cols: int) -> int:
    """Peak memory of one tile-render worker: one strip's fields plus the base.

    The strip is :func:`strips.strip_rows` rows of the city's full width, so
    the strip term grows with the width only past the 512-row floor (16,384
    columns); what still grows with the whole city is the write phase's small
    :data:`TILES_CITY_BYTES_PER_PIXEL`. The phase is now bound by cores and
    disk, not by RAM; see :func:`estimate_stack_disk_bytes`.
    """
    strip_px = strips.strip_rows(rows, cols) * cols
    return (
        TILES_STRIP_BYTES_PER_PIXEL * strip_px
        + TILES_CITY_BYTES_PER_PIXEL * rows * cols
        + TILES_BASE_BYTES
    )


MASK_DISTANCES_BYTES_PER_PIXEL: Final = 16
"""Bytes per city pixel of the render's one global computation, in the parent.

The roof and crown signed distances need the whole raster
(:func:`shade_raster.signed_distance_by_strips`): the feature transform, the
mask and the result, ~14 B per pixel, plus :data:`MASK_DISTANCES_STRIP_BYTES_PER_PIXEL`
of float64 temporaries per strip pixel. Measured 2026-12-12: 275, 626 and 776
MiB on montilla-test, Lucena and Montilla. After S8.3 this is the peak of a
whole render: 3.6 GiB measured in Barcelona, against 1.1 GiB per worker.
"""
MASK_DISTANCES_STRIP_BYTES_PER_PIXEL: Final = 32
MASK_DISTANCES_BASE_BYTES: Final = 256 * 1024 * 1024


def estimate_mask_distances_bytes(rows: int, cols: int) -> int:
    """Peak memory of computing the two signed distances once, in the parent."""
    strip_px = strips.strip_rows(rows, cols) * cols
    return (
        MASK_DISTANCES_BYTES_PER_PIXEL * rows * cols
        + MASK_DISTANCES_STRIP_BYTES_PER_PIXEL * strip_px
        + MASK_DISTANCES_BASE_BYTES
    )


STATE_RASTER_STRIP_BYTES_PER_PIXEL: Final = 32
STATE_RASTER_BASE_BYTES: Final = 256 * 1024 * 1024


def estimate_state_raster_bytes(rows: int, cols: int) -> int:
    """Peak memory of one :func:`shade_raster.compute_state_raster` pass.

    The 1 B per pixel it returns, plus one strip of interpolation. Measured
    2026-12-12: 248, 419 and 426 MiB on montilla-test, Lucena and Montilla
    (897 MiB on Montilla before S8.3, when the whole city was interpolated at
    once). The graph runs 83 of these in a row in one process.
    """
    strip_px = strips.strip_rows(rows, cols) * cols
    return rows * cols + STATE_RASTER_STRIP_BYTES_PER_PIXEL * strip_px + STATE_RASTER_BASE_BYTES


STACK_DISK_BYTES_PER_PIXEL: Final = 5 * 4 + 2
"""Disk one render unit's stack takes, per city pixel: five float32 fields and
two uint8 labels (an instant by causes, the largest unit since fase 14: the
margins without trees, of the evergreen and of the deciduous, the roof and the
crown distances, and the uncovered and nearest-crown-habit labels). ~5.2 GB in
Barcelona; an instant of artifacts from before fase 14 takes 18.
"""


def estimate_stack_disk_bytes(rows: int, cols: int) -> int:
    """Scratch disk one render worker holds while a unit is in flight."""
    return STACK_DISK_BYTES_PER_PIXEL * rows * cols


def workers_whose_stacks_stay_cached(rows: int, cols: int) -> int | None:
    """How many render workers before their stacks stop fitting in RAM; None if unreadable.

    Not a memory limit -- the stacks live on disk -- but a speed one. The warper
    rereads a unit's stack once per zoom, and while the stacks of every worker
    in flight fit in the page cache those rereads cost nothing. Past that they
    go to disk, and the kernel's share of the CPU climbs. Measured on Barcelona
    (2026-12-12, S8.4), 4.3 GB of stack per worker against ~50 GiB of cache: 8
    workers gave 20.3 instants an hour, 16 gave 28.5 and 31 gave 27.8, with a
    third of the CPU in the kernel. The knee sits where the stacks overflow
    the available RAM once, ~13 workers there; on Montilla this never binds.
    """
    available = available_bytes()
    if available is None:
        return None
    return max(1, available // estimate_stack_disk_bytes(rows, cols))


class ScratchSpaceError(ValueError):
    """The render's work directory cannot hold the stacks of the workers asked for."""


def check_scratch_space(path: Path, needed_bytes: int, hint: str = "") -> None:
    """Raise unless the filesystem under ``path`` has ``needed_bytes`` free.

    Since S8.3 every render worker keeps its unit's stack on disk, 18 B per
    city pixel, so a render that no longer runs out of memory can run out of
    disk instead -- 31 workers on Barcelona are ~135 GB of scratch at once. The
    check runs before the pool exists, like the memory one.
    """
    free = shutil.disk_usage(path).free
    if needed_bytes <= free:
        return
    raise ScratchSpaceError(
        f"the render needs about {needed_bytes / 2**30:.1f} GiB of scratch under {path} "
        f"but only {free / 2**30:.1f} GiB is free{hint}"
    )


def workers_that_fit(per_worker_bytes: int) -> int | None:
    """How many workers of that size the budget allows; None when unreadable.

    The same arithmetic :func:`check_worker_budget` enforces, exposed as a
    number so a planner can print it before anything is built.

    **Zero is a real answer.** A city big enough that one worker does not fit
    exists (a metropolitan area at 1 m/px puts tens of GiB in a single
    instant), and flooring this at 1 would report that case as "one fits",
    which is the opposite of the truth and the exact number a planner acts on.
    """
    available = available_bytes()
    if available is None:
        return None
    return int(available * HEADROOM) // per_worker_bytes


def warn_if_serial_is_tight(
    per_worker_bytes: int, say: Callable[[str], None] | None, hint: str = ""
) -> None:
    """Say so when even a serial run looks too big for this machine.

    Deliberately a warning and not a refusal. The estimates err high by design
    and the kernel has swap, so a serial run that the model dislikes may still
    finish; refusing would take away the last escape hatch on a tight box. What
    is not acceptable is silence: without this, a city whose single unit of
    work needs tens of GiB runs until the OOM killer ends it, with no warning
    that it was ever going to.
    """
    if say is None:
        return
    available = available_bytes()
    if available is None or per_worker_bytes <= int(available * HEADROOM):
        return
    say(
        f"warning: one unit of work needs about {per_worker_bytes / 2**30:.1f} GiB and only "
        f"{available / 2**30:.1f} GiB is available; this may be killed by the OOM killer{hint}"
    )


def check_worker_budget(workers: int, per_worker_bytes: int, hint: str = "") -> None:
    """Raise unless ``workers`` processes of that size fit in the memory available.

    Silence means either the run fits or the machine would not say -- an
    unreadable budget is not a reason to block a build that may well be fine.
    ``hint`` names whatever else the caller can turn down, as a bare phrase
    ("a smaller --tile-size"): the wording around it differs depending on
    whether lowering ``--workers`` is still an option at all.
    """
    available = available_bytes()
    if available is None:
        return
    budget = int(available * HEADROOM)
    if workers * per_worker_bytes <= budget:
        return
    fits = budget // per_worker_bytes
    if fits >= 1:
        advice = f"use --workers {fits} or fewer" + (f", or {hint}" if hint else "")
    else:
        # Nothing to turn down: one unit of work does not fit on this machine.
        # Saying "--workers 0 or fewer" would be nonsense, and saying
        # "--workers 1" would send the caller straight into the OOM killer.
        advice = "not even one worker fits; " + (
            f"try {hint}" if hint else "this needs a bigger machine"
        )
    raise MemoryBudgetError(
        f"--workers {workers} needs about {workers * per_worker_bytes / 2**30:.1f} GiB "
        f"({per_worker_bytes / 2**30:.1f} GiB each) but only {available / 2**30:.1f} GiB is "
        f"available; {advice}"
    )
