"""Physical-host stability checks; no dataset access or inference."""
from __future__ import annotations

from collections import deque
from pathlib import Path
import time

CPU2_LIMIT = 1.0
OTHER_IDLE_LIMIT = 10.0
TEMPERATURE_LIMIT = 80000
TEMPERATURE_SPAN = 2000
STABILITY_SECONDS = 120.0
IDLE_SECONDS = 60.0
WAIT_SECONDS = 600.0


def cpu_ticks() -> dict[int, tuple[int, int]]:
    result = {}
    for line in Path("/proc/stat").read_text().splitlines():
        fields = line.split()
        if fields and fields[0] in {"cpu0", "cpu1", "cpu2", "cpu3"}:
            values = list(map(int, fields[1:9]))
            result[int(fields[0][3:])] = (sum(values), values[3] + values[4])
    if set(result) != set(range(4)):
        raise RuntimeError("Missing CPU counters")
    return result


def utilization(before: tuple[int, int], after: tuple[int, int]) -> float:
    total = after[0] - before[0]
    idle = after[1] - before[1]
    if total <= 0 or not 0 <= idle <= total:
        raise RuntimeError("Invalid CPU tick interval")
    return 100.0 * (total - idle) / total


def package_temperature() -> int:
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        if (zone / "type").read_text().strip() == "x86_pkg_temp":
            return int((zone / "temp").read_text().strip())
    raise RuntimeError("Missing x86_pkg_temp")


def throttle_counters() -> dict[str, int]:
    paths = [Path(f"/sys/devices/system/cpu/cpu{cpu}/thermal_throttle/{kind}_throttle_count")
             for cpu in range(4) for kind in ("core", "package")]
    return {str(path): int(path.read_text().strip()) for path in paths}


def assert_no_throttle(baseline: dict, current: dict) -> None:
    if current != baseline:
        raise RuntimeError(f"Thermal throttle counters changed: before={baseline}, after={current}")


def summarize_window(samples) -> dict:
    now, ticks, _ = samples[-1]
    first_time = samples[0][0]
    idle_start = next((sample for sample in reversed(samples)
                       if now - sample[0] >= IDLE_SECONDS), None)
    temps = [sample[2] for sample in samples]
    loads = ({str(cpu): utilization(idle_start[1][cpu], ticks[cpu]) for cpu in range(4)}
             if idle_start is not None else {})
    duration = now - first_time
    ready = (duration >= STABILITY_SECONDS and bool(loads)
             and loads["2"] <= CPU2_LIMIT
             and all(loads[str(cpu)] <= OTHER_IDLE_LIMIT for cpu in (0, 1, 3))
             and max(temps) <= TEMPERATURE_LIMIT and max(temps) - min(temps) <= TEMPERATURE_SPAN)
    return {"ready": ready, "temperature_window_seconds": duration,
            "cpu_window_seconds": now - idle_start[0] if idle_start else None,
            "temperature_min_millicelsius": min(temps), "temperature_max_millicelsius": max(temps),
            "cpu_utilization_percent": loads, "sample_count": len(samples)}


def wait_for_stability(baseline: dict) -> dict:
    started = time.monotonic()
    samples = deque()
    while True:
        now = time.monotonic()
        assert_no_throttle(baseline, throttle_counters())
        samples.append((now, cpu_ticks(), package_temperature()))
        while len(samples) > 1 and now - samples[1][0] >= STABILITY_SECONDS:
            samples.popleft()
        summary = summarize_window(samples)
        summary["elapsed_seconds"] = now - started
        if summary["ready"]:
            return summary
        if now - started >= WAIT_SECONDS:
            raise RuntimeError(f"ENVIRONMENT NOT READY: {summary}")
        time.sleep(min(1.0, WAIT_SECONDS - (now - started)))
