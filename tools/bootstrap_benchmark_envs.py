from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPECS = {
    "tiny-cnn": {"package": "Pillow", "version": None},
    "ddddocr-1.4.11": {"package": "ddddocr", "version": "1.4.11"},
    "ddddocr-1.6.1": {"package": "ddddocr", "version": "1.6.1"},
}


def run(command: list[str], *, capture: bool = False) -> str:
    result = subprocess.run(command, cwd=ROOT, check=True, text=True,
                            stdout=subprocess.PIPE if capture else None,
                            stderr=subprocess.STDOUT if capture else None)
    return result.stdout.strip() if capture else ""


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Create isolated P4.2 engine environments using the host Ubuntu Python 3.11.* interpreter.")
    parser.add_argument("--python", default="python3.11", help="Python 3.11 executable from Ubuntu/ APT")
    parser.add_argument("--env-root", type=Path, default=ROOT / "outputs" / "p4-benchmark" / "envs")
    parser.add_argument("--lock-root", type=Path, default=ROOT / "outputs" / "p4-benchmark" / "environment-locks")
    args = parser.parse_args()

    interpreter = shutil.which(args.python) or (str(Path(args.python).resolve()) if Path(args.python).is_file() else None)
    if not interpreter:
        raise SystemExit(f"Cannot find {args.python}; install Ubuntu Python 3.11 and python3.11-venv first")
    version = run([interpreter, "-c", "import sys; print('.'.join(map(str, sys.version_info[:3])))"], capture=True)
    if not version.startswith("3.11."):
        raise SystemExit(f"Expected Python 3.11.*, found {version}")

    args.env_root.mkdir(parents=True, exist_ok=True)
    args.lock_root.mkdir(parents=True, exist_ok=True)
    validation_ids = __import__("json").loads((ROOT / "datasets" / "manifest.json").read_text())["baseline_membership"]["validation"]
    smoke_image = ROOT / "datasets" / "images" / f"{validation_ids[0]}.jpg"
    failures = []

    for engine, spec in SPECS.items():
        previous_lock = args.lock_root / f"{engine}.json"
        if previous_lock.exists():
            previous_lock.unlink()
        env_dir = args.env_root / engine
        if env_dir.exists():
            shutil.rmtree(env_dir)
        subprocess.run([interpreter, "-m", "venv", str(env_dir)], cwd=ROOT, check=True)
        python = env_dir / "bin" / "python"
        package_spec = spec["package"] + (f"=={spec['version']}" if spec["version"] else "")
        run([str(python), "-m", "pip", "install", package_spec])
        freeze = run([str(python), "-m", "pip", "freeze", "--all"], capture=True).splitlines()
        smoke_code = (
            "from pathlib import Path; from benchmark.engines import load_engine; "
            f"e=load_engine({engine!r}, Path('models/tiny-cnn')); "
            f"r=e.predict(Path({str(smoke_image)!r})); "
            "assert isinstance(r, str); import json; print('P4_SMOKE_METADATA='+json.dumps(e.metadata, sort_keys=True)); print('P4_SMOKE_OK')"
        )
        smoke_ok = False
        smoke_output = ""
        try:
            smoke_output = run([str(python), "-c", smoke_code], capture=True)
            smoke_ok = "P4_SMOKE_OK" in smoke_output
        except subprocess.CalledProcessError as exc:
            smoke_output = str(exc)
        package_code = "import importlib.metadata as m,json\nnames=['Pillow','ddddocr','onnxruntime','numpy','torch']\nout={}\nfor n in names:\n try: out[n]=m.version(n)\n except m.PackageNotFoundError: out[n]=None\nprint(json.dumps(out))"
        packages = json.loads(run([str(python), "-c", package_code], capture=True))
        wheel_manifest = {}
        wheel_manifest_complete = False
        wheel_download_error = None
        if smoke_ok:
            with tempfile.TemporaryDirectory() as wheel_temp:
                requirements_file = Path(wheel_temp) / "resolved-requirements.txt"
                requirements_file.write_text("\n".join(freeze) + "\n", encoding="utf-8")
                try:
                    run([str(python), "-m", "pip", "download", "--no-deps", "--only-binary=:all:",
                         "--dest", wheel_temp, "-r", str(requirements_file)])
                    for wheel in sorted(Path(wheel_temp).glob("*.whl")):
                        wheel_manifest[wheel.name] = {"bytes": wheel.stat().st_size, "sha256": digest(wheel)}
                    expected_wheels = sum(1 for line in freeze if "==" in line and not line.startswith("#"))
                    wheel_manifest_complete = len(wheel_manifest) == expected_wheels
                    if not wheel_manifest_complete:
                        wheel_download_error = f"Expected {expected_wheels} wheels, downloaded {len(wheel_manifest)}"
                except subprocess.CalledProcessError as exc:
                    wheel_download_error = str(exc)
        smoke_metadata = None
        for output_line in smoke_output.splitlines():
            if output_line.startswith("P4_SMOKE_METADATA="):
                smoke_metadata = json.loads(output_line.split("=", 1)[1])
        lock = {
            "schema_version": 1,
            "status": "SMOKE_PASS" if smoke_ok else "SMOKE_FAIL",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "engine": engine,
            "host_python_version": version,
            "host_python_executable": str(Path(interpreter).resolve()),
            "host_python_sha256": digest(Path(interpreter).resolve()),
            "venv_python_version": run([str(python), "-c", "import sys; print(sys.version)"], capture=True),
            "host_platform": platform.platform(),
            "python_executable": str(python.resolve()),
            "packages": packages,
            "pip_freeze_all": freeze,
            "smoke_test": {"dataset_split": "validation", "image_id": validation_ids[0], "passed": smoke_ok,
                           "engine_metadata": smoke_metadata, "output": smoke_output[-4000:]},
            "wheel_sha256": wheel_manifest,
            "wheel_manifest_complete": wheel_manifest_complete,
            "wheel_download_error": wheel_download_error,
            "note": "Resolved versions and wheel hashes are captured after installation and successful Validation-split smoke inference; no transitive versions were pinned before compatibility was tested.",
        }
        if smoke_ok and wheel_manifest_complete:
            (args.lock_root / f"{engine}.json").write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        else:
            failures.append(engine)
            if smoke_ok:
                lock["status"] = "WHEEL_HASH_INCOMPLETE"
            probe_dir = args.lock_root / "failed-probes"
            probe_dir.mkdir(exist_ok=True)
            (probe_dir / f"{engine}.json").write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"{engine}: {'PASS' if smoke_ok and wheel_manifest_complete else 'FAIL'}; Python {version}; packages={packages}")

    if failures:
        raise SystemExit("Environment smoke test failed for: " + ", ".join(failures))
    print(f"Environment records written to {args.lock_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
