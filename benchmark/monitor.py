from __future__ import annotations

import argparse
import json
import os
import resource
import signal
import time
from pathlib import Path

_STOP = False


def _stop(_signum, _frame):
    global _STOP
    _STOP = True


def _rss_kib(pid: int) -> int | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except (OSError, ValueError):
        return None
    return None


def _cpu_stat(cpu: int) -> tuple[int, int] | None:
    try:
        line = next(x for x in Path("/proc/stat").read_text().splitlines() if x.startswith(f"cpu{cpu} "))
        values = [int(x) for x in line.split()[1:9]]
        return sum(values), values[3] + (values[4] if len(values) > 4 else 0)
    except (OSError, ValueError, StopIteration):
        return None


def _temperature() -> int | None:
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            if (zone / "type").read_text().strip() == "x86_pkg_temp":
                return int((zone / "temp").read_text().strip())
        except (OSError, ValueError):
            continue
    return None


def _frequency(cpu: int = 0) -> int | None:
    try:
        return int(Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq").read_text().strip())
    except (OSError, ValueError):
        return None


def _throttle() -> dict[str, int]:
    values = {}
    for path in Path("/sys/devices/system/cpu").glob("cpu[0-3]/thermal_throttle/*_throttle_count"):
        try:
            values[str(path)] = int(path.read_text().strip())
        except (OSError, ValueError):
            pass
    return values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--cpu", type=int, default=1)
    parser.add_argument("--interval", type=float, default=0.01)
    args = parser.parse_args()
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {args.cpu})
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    rss, temperatures, frequencies = [], [], []
    cpu_util = {cpu: [] for cpu in range(4)}
    throttle_start = _throttle()
    cpu_previous = {cpu: _cpu_stat(cpu) for cpu in range(4)}
    cpu_initial = dict(cpu_previous)
    started = time.monotonic()
    while not _STOP:
        value = _rss_kib(args.pid)
        if value is None:
            break
        rss.append(value)
        temp = _temperature()
        freq = _frequency(0)
        if temp is not None:
            temperatures.append(temp)
        if freq is not None:
            frequencies.append(freq)
        for cpu in range(4):
            current = _cpu_stat(cpu)
            previous = cpu_previous[cpu]
            if previous and current:
                total_delta = current[0] - previous[0]
                idle_delta = current[1] - previous[1]
                if total_delta > 0:
                    cpu_util[cpu].append(100.0 * (total_delta - idle_delta) / total_delta)
            cpu_previous[cpu] = current
        if len(rss) == 1:
            print(json.dumps({"type": "ready", "cpu_affinity": sorted(os.sched_getaffinity(0))}), flush=True)
        time.sleep(args.interval)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    cpu_final = {cpu: _cpu_stat(cpu) for cpu in range(4)}
    cpu_means = {}
    for cpu in range(4):
        first, last = cpu_initial[cpu], cpu_final[cpu]
        if first and last and last[0] > first[0]:
            cpu_means[cpu] = 100.0 * ((last[0] - first[0]) - (last[1] - first[1])) / (last[0] - first[0])
    throttle_end = _throttle()
    throttle_delta = {key: throttle_end.get(key, 0) - value for key, value in throttle_start.items()}
    result = {
        "pid": args.pid, "cpu": args.cpu,
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "interval_seconds": args.interval,
        "sample_count": len(rss), "rss_initial_mib": rss[0] / 1024 if rss else None,
        "rss_peak_mib": max(rss) / 1024 if rss else None, "rss_final_mib": rss[-1] / 1024 if rss else None,
        "temperature_millicelsius": {"first": temperatures[0], "min": min(temperatures), "max": max(temperatures), "last": temperatures[-1]} if temperatures else None,
        "cpu0_frequency_khz": {"first": frequencies[0], "min": min(frequencies), "max": max(frequencies), "last": frequencies[-1]} if frequencies else None,
        "cpu_utilization_percent": {str(cpu): {"mean": cpu_means[cpu], "max": max(values) if values else cpu_means[cpu]}
                                    for cpu, values in cpu_util.items() if cpu in cpu_means},
        "thermal_throttle_counter_delta": throttle_delta,
        "elapsed_seconds": time.monotonic() - started,
        "monitor_cpu_seconds": usage.ru_utime + usage.ru_stime,
    }
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
