"""S8.0: fit memory against city size and predict Barcelona before it runs.

Reads what `s8_render_peaks.py` and `s8_watch_rss.py` left in
``data/bench/s8/`` plus the build's own ``phase`` events, and fits every peak
as ``base + bytes_per_px * px``:

- render units against the pixels of the **bbox** (what a tile worker loads);
- build phases against the pixels of the **padded** bbox (what the build bins
  and sweeps).

The line goes through the two extremes, montilla-test and Montilla, and the
city in between (Lucena) is the check: its residual says whether "linear in
pixels" is a model or a hope. Barcelona is predicted from that line; if its own
measurements exist (its build CSV, its rows in the render jsonl), they are
printed beside the prediction, never fed into the fit.

    uv run python bench/s8_fit.py
"""

import csv
import json
from datetime import datetime
from pathlib import Path

from shade_core.config import load_city
from shade_pipeline.grid import buffer_pixels, grid_shape, padded_bbox

OUT = Path("data/bench/s8")
FIT = ("montilla-test", "montilla")  # the line
CHECK = "lucena"  # the residual
TARGET = "barcelona"
MIB = 1024 * 1024
PHASES = ("lidar", "footprints", "binning", "footprint_override", "declutter", "sweep", "verify")
EVENTS = {
    "montilla-test": Path("data/s8/runs/montilla-test/build"),
    "lucena": Path("data/s8/runs/lucena/build"),
    "montilla": Path("data/s8/runs/montilla/build"),
    "barcelona": Path("data/runs/barcelona/build"),
}


def sizes(city: str) -> tuple[float, float]:
    """(bbox Mpx, padded Mpx) from the city file, exactly as the build pads."""
    config = load_city(Path("cities") / f"{city}.yaml")
    res = config.resolution_m
    rows, cols = grid_shape(config.bbox, res)
    pad = buffer_pixels(config.horizon_max_distance_m, res)
    prow, pcol = grid_shape(padded_bbox(config.bbox, res, pad), res)
    return rows * cols / 1e6, prow * pcol / 1e6


def line(points: dict[str, tuple[float, float]]) -> tuple[float, float]:
    """(base, per Mpx) through the two FIT cities."""
    (x0, y0), (x1, y1) = points[FIT[0]], points[FIT[1]]
    slope = (y1 - y0) / (x1 - x0)
    return y0 - slope * x0, slope


def pct(real: float, predicted: float) -> str:
    return "n/a" if predicted == 0 else f"{100 * (real - predicted) / predicted:+.1f}%"


def report(
    title: str, points: dict[str, tuple[float, float]], target_x: float, real: float | None
) -> float:
    base, slope = line(points)
    check = ""
    if CHECK in points:
        x, y = points[CHECK]
        predicted = base + slope * x
        check = f" | {CHECK} {y:.0f} vs {predicted:.0f} ({pct(y, predicted)})"
    target = base + slope * target_x
    real_text = "" if real is None else f" | real {real:.0f} ({pct(real, target)})"
    print(
        f"{title:34} {slope * MIB / 1e6:6.1f} B/px + {base:6.0f} MiB"
        f" -> {TARGET} {target:7.0f} MiB ({target / 1024:5.1f} GiB){check}{real_text}"
    )
    return target


def render_section() -> None:
    records: dict[tuple[str, str], list[dict]] = {}
    for line_text in (OUT / "render-peaks.jsonl").read_text().splitlines():
        record = json.loads(line_text)
        records.setdefault((record["city"], record["unit"]), []).append(record)
    target_x = sizes(TARGET)[0]
    units = sorted({unit for _city, unit in records}, key=lambda u: u)
    print(f"## Render units (x = bbox Mpx; {TARGET} {target_x:.1f} Mpx)\n")
    for unit in units:
        hwm = {
            city: (r[-1]["mpx"], r[-1]["hwm_b"] / MIB)
            for (city, u), r in records.items()
            if u == unit and city != TARGET
        }
        if not all(city in hwm for city in FIT):
            continue
        real = records.get((TARGET, unit))
        report(f"{unit} VmHWM", hwm, target_x, None if real is None else real[-1]["hwm_b"] / MIB)
        times = {
            city: (r[-1]["mpx"], sum(x["elapsed_s"] for x in r) / len(r))
            for (city, u), r in records.items()
            if u == unit and city != TARGET
        }
        base, slope = line(times)
        real_t = "" if real is None else f" | real {real[-1]['elapsed_s']:.0f} s"
        print(
            f"{'':34} time {slope:.2f} s/Mpx + {base:.1f} s -> {TARGET} "
            f"{base + slope * target_x:.0f} s{real_t}"
        )
        if "first" in records[(FIT[1], unit)][-1]:
            for phase in ("first", "second"):
                anon = {
                    city: (r[-1]["mpx"], r[-1][phase]["anon"] / MIB)
                    for (city, u), r in records.items()
                    if u == unit and city != TARGET
                }
                report(f"  {unit} anon, {phase} part", anon, target_x, None)
    print()


def build_rows(city: str) -> tuple[list[dict], list[tuple[float, str]]] | None:
    samples_path = OUT / f"build-{city}.csv"
    events_dir = EVENTS[city]
    jsonls = sorted(events_dir.glob("*.jsonl")) if events_dir.exists() else []
    if not samples_path.exists() or not jsonls:
        return None
    with samples_path.open() as handle:
        samples = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(handle)]
    ends = []
    for line_text in jsonls[-1].read_text().splitlines():
        event = json.loads(line_text)
        if event.get("kind") == "phase" and event.get("step") == "build":
            # ``at`` is truncated to the second: the phase ended within [at, at+1).
            ends.append((datetime.fromisoformat(event["at"]).timestamp() + 1.0, event["name"]))
    return samples, ends


def phase_peaks(samples: list[dict], ends: list[tuple[float, str]]) -> dict[str, dict]:
    """Each sample to exactly one phase: the first one not yet closed.

    Phases run one after another, so the end times alone partition the run;
    whatever happens before the first event is startup and goes to the first
    phase, whatever happens after the last one (writing metadata) to "other".
    The boundaries are fuzzy by a second, which only matters for phases that
    last less than that.
    """
    idle = samples[0]["system_used"] if "system_used" in samples[0] else 0.0
    peaks: dict[str, dict] = {}
    for sample in samples:
        name = next((n for end, n in ends if sample["t"] < end), "other")
        slot = peaks.setdefault(name, dict.fromkeys(METRICS, 0.0))
        values = {
            "parent_anon": sample["parent_anon"],
            "parent_file": sample["parent_file"],
            "children_anon": sample["children_anon"],
            "total_anon": sample["parent_anon"] + sample["children_anon"],
            "system": sample.get("system_used", idle) - idle,
        }
        for metric, value in values.items():
            slot[metric] = max(slot[metric], value / MIB)
    return peaks


METRICS = ("parent_anon", "parent_file", "children_anon", "total_anon", "system")


def build_section() -> None:
    target_x = sizes(TARGET)[1]
    measured: dict[str, dict[str, dict]] = {}
    for city in (*FIT, CHECK, TARGET):
        rows = build_rows(city)
        if rows is not None:
            measured[city] = phase_peaks(*rows)
    if not all(city in measured for city in FIT):
        print("## Build: not measured yet")
        return
    print(f"## Build phases (x = padded Mpx; {TARGET} {target_x:.1f} Mpx)\n")
    for city, peaks in measured.items():
        overall = max(p["total_anon"] for p in peaks.values())
        system = max(p["system"] for p in peaks.values())
        print(
            f"{city:14} padded {sizes(city)[1]:6.1f} Mpx  tree anon (PSS) peak {overall:7.0f} MiB"
            f"  machine +{system:7.0f} MiB"
        )
    print()
    gate = 0.0
    for name in (*PHASES, "other"):
        for metric in METRICS:
            points = {
                city: (sizes(city)[1], peaks[name][metric])
                for city, peaks in measured.items()
                if name in peaks and city != TARGET
            }
            real = measured.get(TARGET, {}).get(name, {}).get(metric)
            missing = [city for city in FIT if city not in points]
            if missing:
                # A phase shorter than the sampling interval leaves no sample
                # in the small city. Skipping it in silence is how the first
                # S8.0 prediction lost declutter, the real peak of Barcelona's
                # build (12.8 GiB): say so, and price it by the plain ratio of
                # the largest city, which is what got it right afterwards.
                if FIT[1] in points and metric == "total_anon":
                    x, y = points[FIT[1]]
                    predicted = y / x * target_x
                    real_text = (
                        "" if real is None else f" | real {real:.0f} ({pct(real, predicted)})"
                    )
                    print(
                        f"{name} {metric}: no samples in {', '.join(missing)}; ratio of "
                        f"{FIT[1]} {y * MIB / (x * 1e6):.1f} B/px -> {TARGET} {predicted:.0f} MiB"
                        f"{real_text}"
                    )
                    gate = max(gate, predicted)
                continue
            predicted = report(f"{name} {metric}", points, target_x, real)
            if metric == "total_anon":
                gate = max(gate, predicted)
    print(f"\nGATE: {TARGET} tree anon peak predicted {gate / 1024:.1f} GiB (limit 40)")


if __name__ == "__main__":
    render_section()
    build_section()
