"""P4.2 freeze verification shared by the preparation and formal runner."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from benchmark.plan import ENGINES

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_ARCHIVE_SHA = "633473ef6dee5ecbe7e88b4391a748256d734190fcece1ba3e27188836d8fa82"
REFERENCE_CSV_SHA = "9137de2c9e6a17ac99b8cd430d151ce50a2390af372efe53975fea26f19853bf"
REFERENCE_PREDICTIONS_SHA = "bde2f8b222b007c08969a2f10259876dbe2544e8c9dd95a6541271f55e27a3e3"
PILOT_MANIFEST_SHA = "773203add69d90e99ca959e215dc56d3a5964c0c86085b0654e620cc6a9a1a2e"
WEIGHTS_SHA = "af16f7a9461be7eea58c60400a2fcc92476e15c67a6afb73d2a7f4b54dcbd642"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(command, *, capture=False, env=None, unprivileged=False):
    identity = {}
    if unprivileged and os.geteuid() == 0:
        from benchmark.isolation import sudo_identity
        identity = sudo_identity()
    return subprocess.run([str(x) for x in command], cwd=ROOT, check=True, text=True,
                          stdout=subprocess.PIPE if capture else None,
                          stderr=subprocess.PIPE if capture else None, env=env, **identity).stdout


def git_revision(*, labels_masked=False):
    command = ["git", "-c", f"safe.directory={ROOT}", "-C", str(ROOT)]
    head = run([*command, "rev-parse", "HEAD"], capture=True).strip()
    paths = ["benchmark", "tools", "inference", "models", "datasets"]
    if labels_masked:
        paths.append(":(exclude)datasets/labels.csv")
    run([*command, "diff", "--quiet", "HEAD", "--", *paths])
    return head


def canonical_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def normalized_freeze(lines):
    result = {}
    for line in lines:
        name, separator, version = line.partition("==")
        if not separator or not name or not version or canonical_name(name) in result:
            raise ValueError(f"Non-exact or duplicate package pin: {line!r}")
        result[canonical_name(name)] = version
    return result


def installed_versions(python):
    # Query distribution metadata rather than pip freeze's origin-dependent
    # serialization (PEP 610 local wheel URLs are not version pins).
    code = ("import importlib.metadata as m, json; "
            "print(json.dumps([[d.metadata['Name'], d.version] for d in m.distributions()]))")
    rows = json.loads(run([python, "-I", "-c", code], capture=True, unprivileged=True))
    return normalized_freeze([f"{name}=={version}" for name, version in rows])


def verify_python(python, lock):
    if sha256(Path(python).resolve()) != lock["host_python_sha256"]:
        raise RuntimeError(f"Interpreter binary differs from Pilot: {python}")
    version = run([python, "-c", "import sys; print(sys.version.split()[0])"], capture=True, unprivileged=True).strip()
    if version != lock["host_python_version"]:
        raise RuntimeError(f"Interpreter version differs from Pilot: {python}")


def verify_environment(python, lock):
    verify_python(python, lock)
    if installed_versions(python) != normalized_freeze(lock["pip_freeze_all"]):
        raise RuntimeError(f"Package freeze differs from Pilot: {python}")
    run([python, "-I", "-m", "pip", "--isolated", "check"], unprivileged=True)


def checked_wheels(lock, directory):
    directory = Path(directory)
    records = lock["wheel_sha256"]
    if not lock.get("wheel_manifest_complete") or len(records) != len(normalized_freeze(lock["pip_freeze_all"])):
        raise ValueError("Incomplete wheel lock")
    actual = {p.name for p in directory.glob("*.whl")}
    if actual != set(records):
        raise RuntimeError("Wheel filenames differ from Pilot lock")
    for name, expected in records.items():
        p = directory / name
        if p.stat().st_size != expected["bytes"] or sha256(p) != expected["sha256"]:
            raise RuntimeError(f"Wheel bytes differ from Pilot: {name}")
    return [directory / name for name in sorted(records)]


def hashed_requirements(lock):
    pins = normalized_freeze(lock["pip_freeze_all"])
    wheels = {}
    for filename, record in lock["wheel_sha256"].items():
        if Path(filename).name != filename or not filename.endswith(".whl"):
            raise ValueError("Invalid wheel filename")
        name, version, *_ = filename.split("-")
        name = canonical_name(name)
        if name in wheels or pins.get(name) != version:
            raise ValueError(f"Wheel does not match exact pin: {filename}")
        wheels[name] = record["sha256"]
    if set(wheels) != set(pins):
        raise ValueError("Wheel lock does not cover exact pins")
    return "".join(f"{name}=={pins[name]} --hash=sha256:{wheels[name]}\n" for name in sorted(pins))


def model_identity(metadata, *, hash_files=True):
    if metadata["engine"] == "tiny-cnn":
        if metadata.get("weights_sha256") != WEIGHTS_SHA:
            raise RuntimeError("Frozen tiny-CNN weight hash mismatch")
        return [{"sha256": WEIGHTS_SHA, "bytes": 334944}]
    result = []
    for session in metadata.get("session_options", []):
        if (session["intra_op_num_threads"], session["inter_op_num_threads"]) != (1, 1):
            raise RuntimeError("Actual ORT session is not single-threaded")
        if session["providers"] != ["CPUExecutionProvider"]:
            raise RuntimeError("Unexpected execution providers")
        model = session["model"]
        path = model.get("path")
        identity = {"bytes": model["bytes"], "path": path}
        if path and hash_files:
            p = Path(path)
            if p.stat().st_size != model["bytes"]:
                raise RuntimeError("Loaded model size changed")
            identity["sha256"] = sha256(p)
        elif not path:
            identity["sha256"] = model["sha256"]
        result.append(identity)
    if not result:
        raise RuntimeError("No verified ORT model")
    return result


def comparable_models(models):
    return [{k:v for k,v in item.items() if k != "path"} for item in models]


def verify_ready_model(engine, metadata, receipt):
    if metadata.get("engine") != engine:
        raise RuntimeError(f"Worker engine identity mismatch: {engine}")
    expected = receipt["engines"][engine]["rebuilt_models"]
    actual = model_identity(metadata, hash_files=False)
    if len(actual) != len(expected):
        raise RuntimeError(f"Session count differs from freeze: {engine}")
    for a,b in zip(actual,expected):
        if any(a.get(k) != b.get(k) for k in a):
            raise RuntimeError(f"Loaded model differs from freeze: {engine}")


def verify_receipt(path, env_root, dataset, model_dir):
    path, env_root, dataset, model_dir = map(lambda p: Path(p).resolve(), (path, env_root, dataset, model_dir))
    receipt = json.loads(path.read_text())
    if receipt.get("status") != "PASS" or receipt.get("schema_version") != 1:
        raise RuntimeError("Final Preflight did not PASS")
    if receipt["git_revision"] != git_revision(labels_masked=True):
        raise RuntimeError("Git revision differs from Final Preflight")
    if Path(receipt["env_root"]) != env_root or Path(receipt["model_dir"]) != model_dir:
        raise RuntimeError("Environment/model path differs from Final Preflight")
    if sha256(dataset / "manifest.json") != PILOT_MANIFEST_SHA or receipt["manifest_sha256"] != PILOT_MANIFEST_SHA:
        raise RuntimeError("Dataset differs from Pilot")
    if sha256(model_dir / "weights.bin") != WEIGHTS_SHA:
        raise RuntimeError("Frozen weight hash differs")
    if receipt.get("validation", {}).get("prediction_agreement") != 220 or receipt["validation"].get("correct") != 210:
        raise RuntimeError("Missing full Validation equivalence")
    if receipt["validation"].get("prediction_sha256") != REFERENCE_PREDICTIONS_SHA:
        raise RuntimeError("Validation prediction digest differs")
    for name, expected in receipt["model_files"].items():
        if sha256(model_dir / name) != expected:
            raise RuntimeError(f"Frozen model file changed: {name}")
    for engine in ENGINES:
        entry = receipt["engines"][engine]
        if any(entry.get(key) != "PASS" for key in ("pip_check", "exact_freeze", "offline_install")):
            raise RuntimeError(f"Missing completed environment checks: {engine}")
        lock_path = env_root.parent / "environment-locks" / f"{engine}.json"
        if sha256(lock_path) != entry["lock_sha256"]:
            raise RuntimeError(f"Lock changed: {engine}")
        lock = json.loads(lock_path.read_text())
        verify_environment(env_root / engine / "bin/python", lock)
        for model in entry["rebuilt_models"]:
            if model.get("path") and sha256(model["path"]) != model["sha256"]:
                raise RuntimeError(f"ONNX model bytes changed: {engine}")
    return receipt
