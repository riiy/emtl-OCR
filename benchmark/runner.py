from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmark.plan import ENGINES, build_plan, load_test_ids, load_pilot_ids, write_plan
from benchmark.cpu_control import snapshot_cpu, apply_cpu, check_cpu, restore_cpu
from benchmark.final_preflight import verify_receipt, verify_ready_model, git_revision
from benchmark.isolation import check_isolation, sudo_identity
from benchmark.environment import CPU2_LIMIT, TEMPERATURE_LIMIT, assert_no_throttle, throttle_counters, wait_for_stability, package_temperature, EnvironmentGuard

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "models" / "tiny-cnn"
DEFAULT_ENV_ROOT = ROOT / "outputs" / "p4-benchmark" / "envs"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_cpu_stat(cpu: int) -> tuple[int, int]:
    fields = Path("/proc/stat").read_text().splitlines()
    line = next((item for item in fields if item.startswith(f"cpu{cpu} ")), None)
    if line is None:
        raise RuntimeError(f"CPU {cpu} is not present in /proc/stat")
    values = [int(x) for x in line.split()[1:]]
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return sum(values), idle


def cpu_utilization(cpu: int, seconds: float = 5.0) -> float:
    total_a, idle_a = _read_cpu_stat(cpu)
    time.sleep(seconds)
    total_b, idle_b = _read_cpu_stat(cpu)
    total_delta, idle_delta = total_b - total_a, idle_b - idle_a
    return 100.0 * (total_delta - idle_delta) / total_delta if total_delta > 0 else 100.0


def _thermal_counters() -> dict[str, int]:
    result = {}
    for path in Path("/sys/devices/system/cpu").glob("cpu[0-3]/thermal_throttle/*_throttle_count"):
        try:
            result[str(path)] = int(path.read_text().strip())
        except (OSError, ValueError):
            continue
    return result


def verify_host() -> dict[str, Any]:
    if not hasattr(platform, "freedesktop_os_release"):
        raise RuntimeError("Cannot identify the Ubuntu release")
    release = platform.freedesktop_os_release()
    if release.get("ID") != "ubuntu" or release.get("VERSION_ID") != "24.04":
        raise RuntimeError(f"Expected Ubuntu 24.04, found {release.get('PRETTY_NAME', release)}")
    if platform.machine() != "x86_64":
        raise RuntimeError(f"Expected x86_64, found {platform.machine()}")
    cpuinfo = Path("/proc/cpuinfo").read_text(errors="replace")
    model = next((line.split(":", 1)[1].strip() for line in cpuinfo.splitlines() if line.startswith("model name")), "unknown")
    if "i5-3210M" not in model:
        raise RuntimeError(f"Expected Intel Core i5-3210M host, found {model}")
    topology = {}
    for cpu in range(4):
        base = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            topology[str(cpu)] = {
                "core_id": (base / "core_id").read_text().strip(),
                "thread_siblings_list": (base / "thread_siblings_list").read_text().strip(),
            }
        except OSError as exc:
            raise RuntimeError(f"Cannot inspect CPU {cpu} topology: {exc}") from exc
    siblings = {cpu: set(re.split(r"[, -]", topology[str(cpu)]["thread_siblings_list"])) for cpu in range(4)}
    if siblings[0] != {"0", "2"} or siblings[2] != {"0", "2"} or siblings[1] != {"1", "3"} or siblings[3] != {"1", "3"}:
        raise RuntimeError(f"CPU SMT topology differs from the approved 0/2 and 1/3 pairs: {topology}")
    return {"ubuntu_release": release.get("PRETTY_NAME"), "architecture": platform.machine(),
            "cpu_model": model, "cpu_topology": topology}


def system_snapshot() -> dict[str, Any]:
    governors = {}
    frequencies = {}
    for policy in sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*")):
        try:
            governors[str(policy)] = (policy / "scaling_governor").read_text().strip()
        except OSError:
            pass
    for cpu in range(4):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
        try:
            frequencies[str(cpu)] = int(path.read_text().strip())
        except (OSError, ValueError):
            frequencies[str(cpu)] = None
    temperatures = {}
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            temperatures[str(zone)] = {
                "type": (zone / "type").read_text().strip(),
                "temp_millidegrees_c": int((zone / "temp").read_text().strip()),
            }
        except (OSError, ValueError):
            continue
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "cpu_count": os.cpu_count(),
        "loadavg": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        "governors": governors,
        "cpu_frequency_khz": frequencies,
        "thermal_zones": temperatures,
        "thermal_throttle_counters": _thermal_counters(),
    }


def _load_environment_locks(env_root: Path) -> dict[str, Any]:
    lock_root = env_root.parent / "environment-locks"
    current_python = sys.version.split()[0]
    locks = {}
    current_python_sha = sha256_file(Path(sys.executable).resolve())
    for engine in ENGINES:
        path = lock_root / f"{engine}.json"
        try:
            lock = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Missing or invalid environment lock for {engine}: {path}") from exc
        if lock.get("status") != "SMOKE_PASS" or not lock.get("wheel_manifest_complete"):
            raise RuntimeError(f"Environment lock for {engine} is not a complete smoke-passed wheel lock")
        if lock.get("host_python_version") != current_python or not str(lock.get("venv_python_version", "")).startswith(current_python):
            raise RuntimeError(f"{engine} does not use the same Python patch version as the benchmark controller")
        if lock.get("host_python_sha256") != current_python_sha:
            raise RuntimeError(f"{engine} was created from a different CPython binary")
        packages = lock.get("packages", {})
        if engine.startswith("ddddocr-"):
            expected = engine.split("-")[-1]
            if packages.get("ddddocr") != expected:
                raise RuntimeError(f"Expected ddddocr {expected} environment, found {packages.get('ddddocr')}")
            sessions = (lock.get("smoke_test", {}).get("engine_metadata") or {}).get("session_options", [])
            if not sessions or any(x.get("intra_op_num_threads") != 1 or x.get("inter_op_num_threads") != 1 for x in sessions):
                raise RuntimeError(f"{engine} smoke test did not prove ONNX Runtime single-thread settings")
        else:
            if packages.get("torch") is not None or packages.get("numpy") is not None:
                raise RuntimeError("tiny-CNN environment must not install PyTorch or NumPy")
        locks[engine] = lock
    return locks


def _check_dataset(dataset: Path, *, validation_pilot=False) -> tuple[list[str], dict[str, Any]]:
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ids = load_pilot_ids(dataset) if validation_pilot else load_test_ids(dataset)
    missing = [image_id for image_id in ids if not (dataset / "images" / f"{image_id}.jpg").is_file()]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} selected images")
    corrupt = [image_id for image_id in ids if sha256_file(dataset / "images" / f"{image_id}.jpg") != image_id]
    if corrupt:
        raise RuntimeError(f"SHA-256 filename mismatch for {len(corrupt)} selected images")
    return ids, {"manifest_sha256": sha256_file(manifest_path), "image_count": len(ids),
                 "dataset_split": "validation" if validation_pilot else "test",
                 "test_count": 0 if validation_pilot else len(ids),
                 "test_membership_sha256": manifest.get("test_membership_sha256")}


def _worker_start(engine: str, env_root: Path, model_dir: Path, log_path: Path, *, formal=False) -> tuple[subprocess.Popen, dict, int]:
    python = env_root / engine / "bin" / "python"
    if not python.is_file():
        raise RuntimeError(f"Missing environment interpreter: {python}; run tools/bootstrap_benchmark_envs.py first")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    log = log_path.open("ab")
    identity = sudo_identity() if formal else {}
    command = ["taskset", "-c", "0", str(python), "-m", "benchmark.worker", "--engine", engine, "--model-dir", str(model_dir), "--cpu", "0"]
    process_started_ns = time.perf_counter_ns()
    try:
        process = subprocess.Popen(
            command, cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=False,
            **identity,
        )
    except BaseException:
        log.close()
        raise
    process._benchmark_log = log
    process._benchmark_reader = WorkerLineReader(process.stdout)
    try:
        return process, _wait_ready(process, 180), process_started_ns
    except (Exception, KeyboardInterrupt):
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
        log.close()
        raise


class WorkerLineReader:
    """Read newline-delimited UTF-8 messages with one explicit byte buffer.

    Never mix select() on the pipe with buffered stream.readline(): a prior
    read can leave complete messages in Python while the OS pipe is empty.
    """

    def __init__(self, stream):
        self.fd = stream.fileno()
        self.pending = bytearray()

    def read_line(self, timeout: float) -> str:
        import select

        deadline = time.monotonic() + timeout
        while True:
            newline = self.pending.find(b"\n")
            if newline >= 0:
                raw = bytes(self.pending[:newline + 1])
                del self.pending[:newline + 1]
                return raw.decode("utf-8")
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.fd], [], [], remaining)[0]:
                raise TimeoutError(f"Engine worker produced no protocol response for {timeout:g} seconds")
            chunk = os.read(self.fd, 65536)
            if not chunk:
                if self.pending:
                    raise RuntimeError("Engine worker closed stdout with an incomplete protocol message")
                return ""
            self.pending.extend(chunk)


def _read_worker_line(process: subprocess.Popen, timeout: float = 1800.0) -> str:
    return process._benchmark_reader.read_line(timeout)

def _wait_ready(process: subprocess.Popen, timeout: float) -> dict:
    line = _read_worker_line(process, timeout)
    if not line:
        raise RuntimeError(f"Engine worker exited before READY (code={process.poll()})")
    ready_received_ns = time.perf_counter_ns()
    payload = json.loads(line)
    if payload.get("type") != "ready":
        raise RuntimeError(f"Engine startup failed: {payload}")
    if payload.get("cpu_affinity") != [0]:
        raise RuntimeError(f"OCR worker is not restricted to CPU 0: {payload.get('cpu_affinity')}")
    payload["_ready_received_ns"] = ready_received_ns
    return payload


def _send_batch(process: subprocess.Popen, paths: list[Path], on_record=None, *, timeout: float = 1800.0) -> list[dict]:
    if process.poll() is not None:
        raise RuntimeError(f"Engine worker already exited (code={process.returncode})")
    process.stdin.write((json.dumps({"cmd": "predict", "paths": [str(p) for p in paths]}) + "\n").encode("utf-8"))
    process.stdin.flush()
    records = []
    for index, path in enumerate(paths):
        try:
            line = _read_worker_line(process, timeout)
        except TimeoutError as exc:
            raise TimeoutError(f"Waiting for prediction {index + 1}/{len(paths)} ({path.stem}): {exc}") from exc
        if not line:
            raise RuntimeError(f"Engine process crashed mid-batch after {len(records)}/{len(paths)} images")
        payload = json.loads(line)
        if payload.get("type") != "prediction":
            raise RuntimeError(f"Unexpected worker response: {payload}")
        if payload.get("image_id") != path.stem:
            raise RuntimeError(f"Worker returned the wrong image ID: expected {path.stem}")
        records.append(payload)
        if on_record:
            on_record(payload)
    try:
        completion = _read_worker_line(process, timeout)
    except TimeoutError as exc:
        raise TimeoutError(f"Waiting for batch_complete after {len(records)}/{len(paths)} predictions: {exc}") from exc
    if not completion:
        raise RuntimeError("Engine process crashed before batch completion marker")
    marker = json.loads(completion)
    if marker.get("type") != "batch_complete" or marker.get("count") != len(paths):
        raise RuntimeError(f"Invalid batch completion marker: {marker}")
    return records


def _stop_worker(process: subprocess.Popen) -> None:
    try:
        if process.poll() is None:
            process.stdin.write(b'{"cmd":"shutdown"}\n')
            process.stdin.flush()
            process.wait(timeout=10)
    except Exception:
        process.kill()
        process.wait(timeout=5)
    finally:
        if getattr(process, "_benchmark_log", None):
            process._benchmark_log.close()


def _start_monitor(pid: int, run_dir: Path) -> subprocess.Popen:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    process = subprocess.Popen(
        [sys.executable, "-m", "benchmark.monitor", "--pid", str(pid), "--cpu", "1", "--interval", "0.01"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=False,
    )
    process._benchmark_reader = WorkerLineReader(process.stdout)
    try:
        line = _read_worker_line(process, 10)
        if not line:
            raise RuntimeError("RSS monitor exited before READY")
        ready = json.loads(line)
        if ready.get("type") != "ready" or ready.get("cpu_affinity") != [1]:
            raise RuntimeError(f"Invalid RSS monitor READY: {ready}")
        return process
    except BaseException:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=5)
        raise


def _stop_monitor(process: subprocess.Popen) -> dict:
    if process.poll() is None:
        process.send_signal(signal.SIGTERM)
    try:
        line = _read_worker_line(process, 10)
        process.wait(timeout=10)
        if process.returncode != 0 or not line:
            error = process.stderr.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"RSS monitor failed: {error.strip()}")
        result = json.loads(line)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        process.stdout.close()
        process.stderr.close()
    if result.get("cpu_affinity") != [1]:
        raise RuntimeError(f"RSS monitor is not restricted to CPU 1: {result.get('cpu_affinity')}")
    return result


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _restore_output_owner(run_dir: Path) -> None:
    uid_raw, gid_raw = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
    if not uid_raw or not gid_raw:
        return
    uid, gid = int(uid_raw), int(gid_raw)
    for path in sorted(run_dir.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        os.chown(path, uid, gid)
    os.chown(run_dir, uid, gid)


def _write_checksums(run_dir: Path) -> None:
    records = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path.name != "sha256-manifest.json":
            records[path.relative_to(run_dir).as_posix()] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    _write_json(run_dir / "sha256-manifest.json", {"algorithm": "SHA-256", "files": records})


def run_benchmark(args: argparse.Namespace) -> int:
    if not sys.platform.startswith("linux") or not Path("/sys/devices/system/cpu").exists():
        raise RuntimeError("Formal P4.2 Benchmark requires Linux with CPU sysfs and /proc")
    host_identity = verify_host()
    environment_locks = _load_environment_locks(args.env_root.resolve())
    if os.geteuid() != 0:
        raise RuntimeError("Run the formal Benchmark with sudo so CPU governors can be changed and restored")
    if (os.cpu_count() or 0) < 4:
        raise RuntimeError("The approved CPU 0-3 topology is unavailable")
    original_affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    dataset = args.dataset.resolve()
    receipt = None
    isolation = None
    if not args.validation_pilot:
        if not args.final_preflight:
            raise RuntimeError("Formal Test requires a PASS Final Preflight receipt and isolated runner")
        isolation = check_isolation(dataset)
        sudo_identity()
        receipt = verify_receipt(args.final_preflight, args.env_root, dataset, args.model_dir)
    revision = git_revision(labels_masked=not args.validation_pilot)
    ids, dataset_info = _check_dataset(dataset, validation_pilot=args.validation_pilot)
    plan = build_plan(dataset, args.seed, validation_pilot=args.validation_pilot)
    image_count = len(ids)
    run_dir = args.output_dir.resolve()
    if run_dir.exists() and any(run_dir.iterdir()):
        raise RuntimeError(f"Output directory is not empty: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)
    lock_destination = run_dir / "environment-locks"
    lock_destination.mkdir(exist_ok=True)
    for engine in ENGINES:
        shutil.copy2(args.env_root.resolve().parent / "environment-locks" / f"{engine}.json",
                     lock_destination / f"{engine}.json")
    if receipt is not None:
        shutil.copyfile(args.final_preflight, run_dir / "final-preflight.json")
    plan_sha = write_plan(run_dir / "execution-plan.json", plan)
    _write_json(run_dir / "run-metadata.json", {
        "status": "RUNNING", "run_kind": "validation_pilot" if args.validation_pilot else "formal_test",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed, "execution_plan_sha256": plan_sha, "dataset": dataset_info,
        "host_identity": host_identity,
        "environment_locks": {engine: {"host_python_version": environment_locks[engine]["host_python_version"],
                                        "packages": environment_locks[engine]["packages"],
                                        "wheel_manifest_complete": environment_locks[engine]["wheel_manifest_complete"]}
                              for engine in ENGINES},
        "labels_accessed_by_prediction_runner": False,
        "git_revision": revision, "isolation": isolation,
        "labels_git_blob": subprocess.check_output(["git", "-c", f"safe.directory={ROOT}", "rev-parse", "HEAD:datasets/labels.csv"], cwd=ROOT, text=True).strip() if receipt else None,
        "final_preflight_sha256": sha256_file(run_dir / "final-preflight.json") if receipt else None,
        "cpu_profile": "performance-no-turbo",
    })

    original_cpu = None
    active_cpu = None
    guard = None
    guard_summary = None
    workers: dict[str, subprocess.Popen] = {}
    failures = []
    event_stream = (run_dir / "run-events.jsonl").open("w", encoding="utf-8")

    def record_event(name: str, **fields: Any) -> None:
        event_stream.write(json.dumps({"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                       "event": name, **fields}, sort_keys=True, ensure_ascii=False) + "\n")
        event_stream.flush()

    memory = {engine: {"initialization_rss_mib": None, "post_warmup_rss_mib": None,
                       "peak_rss_mib": 0.0, "samples": 0, "monitor_cpu_seconds": 0.0,
                       "temperature_millicelsius": {"min": None, "max": None, "first": None, "last": None},
                       "cpu0_frequency_khz": {"min": None, "max": None, "first": None, "last": None},
                       "cpu2_utilization_percent_max": 0.0, "cpu2_utilization_percent_means": [],
                       "cpu_load_percent": {str(cpu): {"mean_values": [], "max": 0.0} for cpu in range(4)},
                       "thermal_throttle_counter_delta": {}}
              for engine in ENGINES}
    engine_metadata = {}
    cold_rows = []
    latency_path = run_dir / "latency.csv"
    prediction_path = run_dir / "predictions.csv"
    latency_file = latency_path.open("w", newline="", encoding="utf-8")
    prediction_file = prediction_path.open("w", newline="", encoding="utf-8")
    all_prediction_file = (run_dir / "predictions-all-rounds.csv").open("w", newline="", encoding="utf-8")
    latency_writer = csv.DictWriter(latency_file, fieldnames=["engine", "round", "image_id", "latency_ns", "error"])
    prediction_writer = csv.DictWriter(prediction_file, fieldnames=["engine", "image_id", "prediction", "raw_prediction", "error"])
    all_prediction_writer = csv.DictWriter(all_prediction_file, fieldnames=["engine", "round", "image_id", "prediction", "raw_prediction", "error"])
    latency_writer.writeheader()
    prediction_writer.writeheader()
    all_prediction_writer.writeheader()
    try:
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, {3})  # lightweight controller only; OCR and RSS have dedicated CPUs
        before = system_snapshot()
        throttle_baseline = throttle_counters()
        original_cpu = snapshot_cpu()
        _write_json(run_dir / "cpu-original.json", original_cpu)
        record_event("cpu_configuration_saved", original=original_cpu)
        active_cpu = apply_cpu(original_cpu)
        performance_snapshot = system_snapshot()
        record_event("cpu_configuration_set", active=active_cpu)
        samples = deque()
        stability = wait_for_stability(throttle_baseline, samples, lambda: check_cpu(active_cpu))
        guard = EnvironmentGuard(throttle_baseline, {}, samples, lambda: check_cpu(active_cpu))
        guard.start()
        idle_util = stability["cpu_utilization_percent"]["2"]
        record_event("preflight_complete", stability=stability, host_identity=host_identity)
        image_path = lambda image_id: dataset / "images" / f"{image_id}.jpg"

        def check_phase():
            guard.check()
            assert_no_throttle(throttle_baseline, throttle_counters())
            temp = package_temperature()
            if temp > TEMPERATURE_LIMIT:
                raise RuntimeError(f"Package temperature {temp / 1000:g} C exceeds 80 C")
            check_cpu(active_cpu)

        # Ten randomized cold-start blocks, each containing all three engines.
        for block in plan["cold_start_blocks"]:
            for order_index, engine in enumerate(block["engine_order"], start=1):
                check_phase()
                log_path = run_dir / "logs" / f"cold-{block['block']:02d}-{engine}.log"
                process = None
                record_event("cold_worker_start", engine=engine, block=block["block"], order_index=order_index, image_id=block["image_id"])
                try:
                    process, ready, process_started_ns = _worker_start(engine, args.env_root.resolve(), args.model_dir.resolve(), log_path, formal=receipt is not None)
                    cold_ns = ready["_ready_received_ns"] - process_started_ns
                    if receipt is not None:
                        verify_ready_model(engine, ready["metadata"], receipt)
                    record_event("cold_worker_ready", engine=engine, block=block["block"], pid=process.pid,
                                 cold_start_ns=cold_ns, metadata=ready["metadata"])
                    first = _send_batch(process, [image_path(block["image_id"])])[0]
                    check_phase()
                    record_event("cold_first_inference_complete", engine=engine, block=block["block"],
                                 image_id=block["image_id"], latency_ns=first["latency_ns"], error=first["error"])
                    cold_rows.append({"engine": engine, "block": block["block"], "order_index": order_index,
                                      "image_id": block["image_id"], "cold_start_ns": cold_ns,
                                      "first_inference_ns": first["latency_ns"], "first_inference_error": first["error"],
                                      "ready_metadata": ready["metadata"]})
                    _stop_worker(process)
                    record_event("cold_worker_shutdown", engine=engine, block=block["block"])
                except (Exception, KeyboardInterrupt) as exc:
                    failures.append({"timestamp_utc": datetime.now(timezone.utc).isoformat(), "stage": "cold_start",
                                     "engine": engine, "block": block["block"], "image_id": block["image_id"],
                                     "completed_images": 0, "expected_images": 1,
                                     "error": f"{type(exc).__name__}: {exc}"})
                    record_event("cold_start_failure", engine=engine, block=block["block"], error=f"{type(exc).__name__}: {exc}")
                    if process is not None:
                        _stop_worker(process)
                    raise
                finally:
                    with (run_dir / "cold-start.csv").open("w", newline="", encoding="utf-8") as cold_stream:
                        writer = csv.DictWriter(cold_stream, fieldnames=["engine", "block", "order_index", "image_id", "cold_start_ns", "first_inference_ns", "first_inference_error", "ready_metadata"])
                        writer.writeheader()
                        for row in cold_rows:
                            writer.writerow({**row, "ready_metadata": json.dumps(row["ready_metadata"], sort_keys=True)})

        # Keep one initialized process per engine alive across warmup and all five rounds.
        for engine in ENGINES:
            process, ready, _ = _worker_start(engine, args.env_root.resolve(), args.model_dir.resolve(),
                                               run_dir / "logs" / f"hot-{engine}.log", formal=receipt is not None)
            workers[engine] = process
            if receipt is not None:
                verify_ready_model(engine, ready["metadata"], receipt)
            engine_metadata[engine] = ready["metadata"]
            record_event("hot_worker_ready", engine=engine, pid=process.pid, metadata=ready["metadata"])
            memory[engine]["initialization_rss_mib"] = _rss_mib(process.pid)
            if memory[engine]["initialization_rss_mib"] is None:
                raise RuntimeError(f"Cannot read initialization RSS for {engine}")

        warmup_paths = [image_path(image_id) for image_id in plan["warmup_image_order"]]
        for engine in ENGINES:
            check_phase()
            record_event("warmup_started", engine=engine, images=image_count)
            warmup_errors = []
            def record_warmup_error(record):
                guard.check()
                if record["error"]:
                    warmup_errors.append({"image_id": record["image_id"], "error": record["error"]})
            _send_batch(workers[engine], warmup_paths, on_record=record_warmup_error)
            record_event("warmup_errors", engine=engine, errors=warmup_errors)
            memory[engine]["post_warmup_rss_mib"] = _rss_mib(workers[engine].pid)
            check_phase()
            record_event("warmup_completed", engine=engine, images=image_count,
                         post_warmup_rss_mib=memory[engine]["post_warmup_rss_mib"])
            if memory[engine]["post_warmup_rss_mib"] is None:
                raise RuntimeError(f"Cannot read post-warmup RSS for {engine}")

        # Verify all three persistent workers are actually idle before hot timing.
        def worker_ticks(pid):
            # comm may contain spaces; utime/stime are fields 14/15.
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            return int(fields[11]) + int(fields[12])
        idle_before = {engine: worker_ticks(p.pid) for engine,p in workers.items()}
        idle_start = time.monotonic()
        time.sleep(1)
        idle_seconds = time.monotonic() - idle_start
        idle_load = {engine: 100 * (worker_ticks(p.pid) - idle_before[engine]) / os.sysconf("SC_CLK_TCK") / idle_seconds
                     for engine,p in workers.items()}
        record_event("persistent_workers_idle_check", interval_seconds=idle_seconds, cpu_percent=idle_load)
        if any(value > 2.0 for value in idle_load.values()):
            raise RuntimeError(f"Persistent worker consumed CPU while idle: {idle_load}")
        check_phase()

        # Five randomized hot rounds. Each image's five timings remain paired by image ID.
        for round_info in plan["hot_rounds"]:
            for engine in round_info["engine_order"]:
                check_phase()
                process = workers[engine]
                monitor = _start_monitor(process.pid, run_dir)
                paths = [image_path(image_id) for image_id in round_info["image_order"]]
                record_event("hot_batch_started", engine=engine, round=round_info["round"], images=len(paths), pid=process.pid)

                persisted = {"count": 0}

                def persist_record(record):
                    persisted["count"] += 1
                    latency_writer.writerow({"engine": engine, "round": round_info["round"],
                                             "image_id": record["image_id"], "latency_ns": record["latency_ns"],
                                             "error": record["error"] or ""})
                    all_prediction_writer.writerow({"engine": engine, "round": round_info["round"],
                                                    "image_id": record["image_id"], "prediction": record["prediction"],
                                                    "raw_prediction": record["raw_prediction"], "error": record["error"] or ""})
                    if round_info["round"] == 1:
                        prediction_writer.writerow({"engine": engine, "image_id": record["image_id"],
                                                    "prediction": record["prediction"],
                                                    "raw_prediction": record["raw_prediction"],
                                                    "error": record["error"] or ""})
                    latency_file.flush()
                    prediction_file.flush()
                    all_prediction_file.flush()
                    guard.check()

                try:
                    try:
                        _send_batch(process, paths, on_record=persist_record)
                    except Exception as exc:
                        failures.append({"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                         "stage": "hot_round", "engine": engine, "round": round_info["round"],
                                         "completed_images": persisted["count"], "expected_images": image_count,
                                         "error": f"{type(exc).__name__}: {exc}"})
                        raise
                finally:
                    monitor_result = _stop_monitor(monitor)
                    if monitor_result.get("rss_peak_mib") is not None:
                        memory[engine]["peak_rss_mib"] = max(memory[engine]["peak_rss_mib"], monitor_result["rss_peak_mib"])
                    memory[engine]["samples"] += monitor_result.get("sample_count", 0)
                    memory[engine]["monitor_cpu_seconds"] += monitor_result.get("monitor_cpu_seconds", 0.0)
                    temp = monitor_result.get("temperature_millicelsius")
                    freq = monitor_result.get("cpu0_frequency_khz")
                    for source, target in ((temp, memory[engine]["temperature_millicelsius"]), (freq, memory[engine]["cpu0_frequency_khz"])):
                        if source:
                            target["first"] = target["first"] if target["first"] is not None else source["first"]
                            target["last"] = source["last"]
                            target["min"] = source["min"] if target["min"] is None else min(target["min"], source["min"])
                            target["max"] = source["max"] if target["max"] is None else max(target["max"], source["max"])
                    record_event("hot_batch_monitor_summary", engine=engine, round=round_info["round"], monitor=monitor_result)
                    if temp is None:
                        raise RuntimeError("Missing package temperature in hot-batch monitor")
                    if temp["max"] > TEMPERATURE_LIMIT:
                        raise RuntimeError(f"{engine} round {round_info['round']}: package temperature {temp['max'] / 1000:g} C exceeds 80 C")
                    if monitor_result.get("sample_count", 0) <= 0 or monitor_result.get("rss_peak_mib") is None:
                        raise RuntimeError("RSS monitor produced no usable samples")
                    cpu_load = monitor_result.get("cpu_utilization_percent", {})
                    if "2" not in cpu_load:
                        raise RuntimeError("CPU 2 utilization could not be sampled")
                    for cpu, usage in cpu_load.items():
                        memory[engine]["cpu_load_percent"][cpu]["mean_values"].append(usage["mean"])
                        memory[engine]["cpu_load_percent"][cpu]["max"] = max(memory[engine]["cpu_load_percent"][cpu]["max"], usage["max"])
                    cpu2 = cpu_load.get("2")
                    if cpu2:
                        memory[engine]["cpu2_utilization_percent_max"] = max(memory[engine]["cpu2_utilization_percent_max"], cpu2["max"])
                        memory[engine]["cpu2_utilization_percent_means"].append(cpu2["mean"])
                        # The continuous guard enforces rolling 60-second windows across batches.
                        guard.check()
                    for key, value in monitor_result.get("thermal_throttle_counter_delta", {}).items():
                        memory[engine]["thermal_throttle_counter_delta"][key] = memory[engine]["thermal_throttle_counter_delta"].get(key, 0) + value
                        if value > 0:
                            raise RuntimeError(f"Thermal throttling counter increased during hot run: {key} +{value}")
                    _write_json(run_dir / "memory.json", memory)
                    record_event("hot_batch_completed", engine=engine, round=round_info["round"],
                                 images=persisted["count"], monitor=monitor_result)
        check_phase()
        status = "COMPLETED"
        record_event("benchmark_predictions_completed")
    except (Exception, KeyboardInterrupt) as exc:
        failures.append({"timestamp_utc": datetime.now(timezone.utc).isoformat(), "stage": "benchmark",
                         "error": f"{type(exc).__name__}: {exc}"})
        record_event("benchmark_failure", error=f"{type(exc).__name__}: {exc}")
        status = "FAILED"
    finally:
        if guard is not None:
            guard_summary = guard.stop()
            if guard_summary["violation"] is not None:
                failures.append({"stage": "environment_guard", "error": guard_summary["violation"]["error"]})
                record_event("environment_guard_failure", **guard_summary["violation"])
        for engine, process in workers.items():
            try:
                _stop_worker(process)
                record_event("hot_worker_shutdown", engine=engine)
            except Exception as exc:
                failures.append({"timestamp_utc": datetime.now(timezone.utc).isoformat(), "stage": "worker_shutdown",
                                 "engine": engine, "error": f"{type(exc).__name__}: {exc}"})
                record_event("worker_shutdown_failure", engine=engine, error=f"{type(exc).__name__}: {exc}")
        latency_file.close()
        prediction_file.close()
        all_prediction_file.close()
        try:
            restore_errors = restore_cpu(original_cpu) if original_cpu is not None else []
        except Exception as exc:
            restore_errors = [f"CPU configuration restoration exception: {type(exc).__name__}: {exc}"]
        try:
            after = system_snapshot()
        except Exception as exc:
            after = {"snapshot_error": f"{type(exc).__name__}: {exc}"}
        restored_cpu = None
        if original_cpu is not None:
            try:
                restored_cpu = snapshot_cpu()
                if restored_cpu != original_cpu:
                    restore_errors.append("Final CPU configuration differs from saved original")
            except Exception as exc:
                restore_errors.append(f"Final CPU configuration readback failed: {exc}")
        record_event("cpu_configuration_restored", errors=restore_errors, restored=restored_cpu)
        if original_affinity is not None:
            try:
                os.sched_setaffinity(0, original_affinity)
                record_event("controller_affinity_restored", affinity=sorted(original_affinity))
            except OSError as exc:
                restore_errors.append(f"controller CPU affinity: {exc}")
        if failures:
            status = "FAILED"
        _write_json(run_dir / "environment.json", {
            "host_identity": host_identity,
            "before": before if "before" in locals() else None,
            "performance_governor": performance_snapshot if "performance_snapshot" in locals() else None,
            "cpu_configuration_original": original_cpu,
            "cpu_configuration_active": active_cpu,
            "cpu_configuration_restored": restored_cpu,
            "cpu_configuration_restore_errors": restore_errors,
            "after_restore": after,
            "cpu2_idle_utilization_percent_before_run": idle_util if "idle_util" in locals() else None,
            "cpu2_idle_threshold_percent": CPU2_LIMIT,
            "stability": stability if "stability" in locals() else None,
            "continuous_guard": guard_summary,
            "governor_restore_errors": restore_errors,
            "engine_metadata": engine_metadata,
        })
        _write_json(run_dir / "memory.json", memory)
        _write_json(run_dir / "failures.json", {"failures": failures})
        event_stream.close()
        metadata = json.loads((run_dir / "run-metadata.json").read_text(encoding="utf-8"))
        if restore_errors:
            status = "FAILED"
        metadata.update({"status": status, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                         "governor_restore_errors": restore_errors})
        _write_json(run_dir / "run-metadata.json", metadata)
        _write_checksums(run_dir)
        _restore_output_owner(run_dir)
    if restore_errors:
        raise RuntimeError("Benchmark ended but CPU configuration restoration failed: " + "; ".join(restore_errors))
    if status != "COMPLETED":
        cause = failures[-1]["error"] if failures else "unknown error"
        raise RuntimeError(f"Benchmark failed: {cause}; partial evidence preserved at {run_dir}")
    print(json.dumps({"status": status, "run_kind": metadata["run_kind"], "run_dir": str(run_dir)}))
    return 0


def _rss_mib(pid: int) -> float | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except (OSError, ValueError):
        return None
    return None


def check_environment_only() -> int:
    verify_host()
    if os.geteuid() != 0:
        raise RuntimeError("Use sudo for temporary governor changes")
    original_affinity = os.sched_getaffinity(0)
    original = None
    try:
        os.sched_setaffinity(0, {3})
        baseline = throttle_counters()
        original = snapshot_cpu()
        active = apply_cpu(original)
        summary = wait_for_stability(baseline, check_configuration=lambda: check_cpu(active))
    finally:
        errors = restore_cpu(original) if original is not None else []
        os.sched_setaffinity(0, original_affinity)
        if errors:
            raise RuntimeError(f"CPU configuration restoration failed: {errors}")
    print(json.dumps({**summary, "cpu_configuration_original": original,
                      "cpu_configuration_active": active,
                      "cpu_configuration_restored": snapshot_cpu()}, indent=2, sort_keys=True))
    return 0


def _interrupt_on_sigterm(signum, frame):
    # Use the same cleanup path as Ctrl-C. SIGKILL/power loss are not catchable.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt("SIGTERM")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the P4.2 three-engine Benchmark on the approved Ubuntu physical host.")
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--env-root", type=Path, default=DEFAULT_ENV_ROOT)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--final-preflight", type=Path, help="Required PASS receipt for formal Test")
    parser.add_argument("--validation-pilot", action="store_true", help="20 fixed Validation images; not formal Test evidence")
    parser.add_argument("--environment-only", action="store_true", help="Check physical host stability and restore governors; no dataset inference")
    args = parser.parse_args()
    previous = signal.signal(signal.SIGTERM, _interrupt_on_sigterm)
    try:
        if args.environment_only:
            return check_environment_only()
        if args.output_dir is None:
            base = ROOT / ("outputs" if args.validation_pilot else "results") / "p4-benchmark"
            prefix = "validation-pilot-" if args.validation_pilot else "run-"
            args.output_dir = base / (prefix + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
        return run_benchmark(args)
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())
