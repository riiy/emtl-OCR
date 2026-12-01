"""Physical-host stability checks; no dataset access or inference."""
from __future__ import annotations

from collections import deque
from pathlib import Path
import time
import threading

CPU2_LIMIT = 5.0
OTHER_IDLE_LIMIT = 10.0
TEMPERATURE_LIMIT = 80000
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
             and loads["0"] <= OTHER_IDLE_LIMIT
             and max(temps) <= TEMPERATURE_LIMIT)
    return {"ready": ready, "temperature_window_seconds": duration,
            "cpu_window_seconds": now - idle_start[0] if idle_start else None,
            "temperature_min_millicelsius": min(temps), "temperature_max_millicelsius": max(temps),
            "cpu_utilization_percent": loads, "sample_count": len(samples)}


def wait_for_stability(baseline: dict, samples=None, check_configuration=None) -> dict:
    started = time.monotonic()
    if samples is None:
        samples = deque()
    while True:
        now = time.monotonic()
        assert_no_throttle(baseline, throttle_counters())
        if check_configuration is not None:
            check_configuration()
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


class EnvironmentGuard:
    """One-second rolling CPU2 and thermal checks across all inference phases.

    Retain summary evidence, not the raw sample series. The guard inherits
    the controller's CPU 3 affinity; RSS monitoring remains on CPU 1.
    """
    def __init__(self, baseline, governors, samples, check_configuration=None):
        self.baseline = baseline
        self.governors = governors
        self.check_configuration = check_configuration
        self.samples = deque(samples)
        self.stop_event = threading.Event()
        self.error = None
        self.summary = {"sample_count": 0, "cpu2_60s_max_percent": None,
                        "temperature_min_millicelsius": None,
                        "temperature_max_millicelsius": None, "violation": None}
        self.thread = threading.Thread(target=self._run, name="environment-guard", daemon=True)

    def start(self):
        self.thread.start()

    def _sample(self):
        now = time.monotonic()
        assert_no_throttle(self.baseline, throttle_counters())
        if any(Path(path).read_text().strip() != "performance" for path in self.governors):
            raise RuntimeError("CPU governor changed during benchmark")
        if self.check_configuration is not None:
            self.check_configuration()
        ticks, temp = cpu_ticks(), package_temperature()
        self.samples.append((now, ticks, temp))
        while len(self.samples) > 1 and now - self.samples[1][0] >= IDLE_SECONDS:
            self.samples.popleft()
        s = self.summary
        s["sample_count"] += 1
        for key, fn in (("temperature_min_millicelsius", min), ("temperature_max_millicelsius", max)):
            s[key] = temp if s[key] is None else fn(s[key], temp)
        if temp > TEMPERATURE_LIMIT:
            raise RuntimeError(f"Package temperature exceeds 80 C: {temp}")
        first = self.samples[0]
        if now - first[0] >= IDLE_SECONDS:
            load = utilization(first[1][2], ticks[2])
            old = s["cpu2_60s_max_percent"]
            s["cpu2_60s_max_percent"] = load if old is None else max(old, load)
            s["last_cpu_window_seconds"] = now - first[0]
            if load > CPU2_LIMIT:
                raise RuntimeError(f"CPU 2 rolling utilization {load:.2f}% exceeds {CPU2_LIMIT:g}%")

    def _run(self):
        try:
            while not self.stop_event.is_set():
                self._sample()
                self.stop_event.wait(1.0)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.summary["violation"] = {"monotonic_seconds": time.monotonic(), "error": self.error}

    def check(self):
        if self.error:
            raise RuntimeError(self.error)

    def stop(self):
        self.stop_event.set()
        self.thread.join()
        return self.summary
