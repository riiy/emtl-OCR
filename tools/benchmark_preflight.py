from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.runner import verify_host


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only P4.2 physical-host preflight; does not read labels.csv or change CPU settings.")
    parser.add_argument("--env-root", type=Path, default=ROOT / "outputs" / "p4-benchmark" / "envs")
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets")
    args = parser.parse_args()
    manifest = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
    test_ids = manifest["baseline_membership"]["test"]
    try:
        host_identity = verify_host()
        host_error = None
    except Exception as exc:
        host_identity = None
        host_error = f"{type(exc).__name__}: {exc}"
    host_python_version = sys.version.split()[0]
    host_python_sha256 = hashlib.sha256(Path(sys.executable).resolve().read_bytes()).hexdigest()
    result = {
        "platform": platform.platform(), "python": sys.version,
        "host_python_version": host_python_version, "host_python_sha256": host_python_sha256,
        "python_311": sys.version_info[:2] == (3, 11),
        "host_identity": host_identity, "host_error": host_error,
        "cpu_count": os.cpu_count(),
        "cpu_topology": {},
        "governors": {}, "frequencies_khz": {}, "thermal_zones": {},
        "test_images": len(test_ids), "test_images_present": all((args.dataset / "images" / f"{x}.jpg").is_file() for x in test_ids),
        "labels_file_opened": False,
        "environments": {},
    }
    for cpu in range(4):
        base = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            result["cpu_topology"][str(cpu)] = {
                "core_id": (base / "core_id").read_text().strip(),
                "thread_siblings_list": (base / "thread_siblings_list").read_text().strip(),
            }
        except OSError:
            result["cpu_topology"][str(cpu)] = None
        freq = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
        try:
            result["frequencies_khz"][str(cpu)] = int(freq.read_text())
        except (OSError, ValueError):
            result["frequencies_khz"][str(cpu)] = None
    for policy in sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*")):
        try:
            result["governors"][str(policy)] = (policy / "scaling_governor").read_text().strip()
        except OSError:
            pass
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            result["thermal_zones"][str(zone)] = {
                "type": (zone / "type").read_text().strip(),
                "temp_millidegrees_c": int((zone / "temp").read_text()),
            }
        except (OSError, ValueError):
            pass
    for engine in ("tiny-cnn", "ddddocr-1.4.11", "ddddocr-1.6.1"):
        python = args.env_root / engine / "bin" / "python"
        result["environments"][engine] = {"python_exists": python.is_file(), "path": str(python)}
    lock_root = args.env_root.parent / "environment-locks"
    result["environment_locks"] = {}
    for engine in ("tiny-cnn", "ddddocr-1.4.11", "ddddocr-1.6.1"):
        lock_path = lock_root / f"{engine}.json"
        try:
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
            engine_metadata = lock.get("smoke_test", {}).get("engine_metadata") or {}
            sessions = engine_metadata.get("session_options", [])
            threads_ok = (engine == "tiny-cnn") or bool(sessions) and all(
                item.get("intra_op_num_threads") == 1 and item.get("inter_op_num_threads") == 1 for item in sessions)
            packages = lock.get("packages", {})
            python_same = lock.get("host_python_version") == host_python_version and str(lock.get("venv_python_version", "")).startswith(host_python_version)
            version_ok = (engine == "tiny-cnn" or packages.get("ddddocr") == engine.split("-")[-1])
            tiny_boundary_ok = (engine != "tiny-cnn" or packages.get("torch") is None and packages.get("numpy") is None)
            result["environment_locks"][engine] = {"exists": True, "status": lock.get("status"),
                                                   "wheel_manifest_complete": lock.get("wheel_manifest_complete"),
                                                   "threads_ok": threads_ok, "python_same": python_same,
                                                   "package_version_ok": version_ok, "tiny_runtime_boundary_ok": tiny_boundary_ok,
                                                   "python": lock.get("host_python_version"),
                                                   "python_sha256": lock.get("host_python_sha256"),
                                                   "python_sha_same": lock.get("host_python_sha256") == host_python_sha256,
                                                   "packages": packages}
        except (OSError, json.JSONDecodeError):
            result["environment_locks"][engine] = {"exists": False, "status": "MISSING"}
    result["ready"] = bool(result["python_311"] and host_identity and result["cpu_count"] and result["cpu_count"] >= 4
                            and result["test_images"] == 200 and result["test_images_present"]
                            and all(v["python_exists"] for v in result["environments"].values())
                            and all(v.get("python_sha_same") for v in result["environment_locks"].values())
                            and all(v["status"] == "SMOKE_PASS" and v["wheel_manifest_complete"] and v["threads_ok"]
                                    and v["python_same"] and v["package_version_ok"] and v["tiny_runtime_boundary_ok"]
                                    for v in result["environment_locks"].values()))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
