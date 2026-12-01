"""Rebuild exact Pilot environments from verified wheels; use Validation only."""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.final_preflight import (REFERENCE_ARCHIVE_SHA, REFERENCE_CSV_SHA,
    REFERENCE_PREDICTIONS_SHA, PILOT_MANIFEST_SHA, WEIGHTS_SHA, checked_wheels,
    hashed_requirements, sha256, git_revision, run, verify_environment,
    verify_python, model_identity, comparable_models)
from benchmark.plan import ENGINES


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def footprint(root):
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink())


def probe(engine, model_dir, images):
    from benchmark.engines import load_engine
    from benchmark.worker import normalize_prediction
    predictions = {}
    with contextlib.redirect_stdout(sys.stderr):
        instance = load_engine(engine, model_dir)
        for path in images:
            if sha256(path) != path.stem:
                raise RuntimeError(f"Image bytes differ from manifest: {path}")
            raw = instance.predict_bytes(path.read_bytes())
            normalized, original, error = normalize_prediction(raw)
            predictions[path.stem] = {"prediction": normalized, "raw_prediction": original, "error": error}
        start = time.process_time_ns()
        time.sleep(1)
        idle_cpu_ns = time.process_time_ns() - start
    return {"metadata": instance.metadata, "models": model_identity(instance.metadata),
            "predictions": predictions, "idle_process_cpu_ns": idle_cpu_ns}


def call_probe(python, engine, model_dir, images, destination):
    # Argument list contains only Validation image paths, never labels.
    output = run([python, __file__, "--probe-engine", engine, "--model-dir", model_dir,
                  "--probe-output", destination, *images], capture=True)
    return json.loads(destination.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-run", type=Path)
    parser.add_argument("--reference-zip", type=Path)
    parser.add_argument("--source-env-root", type=Path, default=ROOT / "outputs/p4-benchmark/envs")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reuse-wheelhouse", type=Path,
                        help="Reuse complete, hash-verified engine wheel sets from an earlier attempt")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/tiny-cnn")
    parser.add_argument("--probe-engine", choices=ENGINES, help=argparse.SUPPRESS)
    parser.add_argument("--probe-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("images", nargs="*", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.probe_engine:
        write_json(args.probe_output, probe(args.probe_engine, args.model_dir, args.images))
        return 0
    if not args.pilot_run or not args.reference_zip:
        parser.error("--pilot-run and --reference-zip required")
    if sys.version_info[:2] != (3,11) or os.geteuid() == 0:
        raise SystemExit("Use the existing Python 3.11 controller as the normal user, not sudo")
    out = (args.output_dir or ROOT / "outputs/p4-benchmark" / ("final-preflight-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))).resolve()
    out.mkdir(parents=True, exist_ok=False)
    env_root, lock_root = out / "envs", out / "environment-locks"
    env_root.mkdir()
    lock_root.mkdir()
    receipt = {"schema_version": 1, "status": "RUNNING", "engines": {}, "env_root": str(env_root)}
    destination = out / "final-preflight.json"
    write_json(destination, receipt)
    try:
        receipt["git_revision"] = git_revision()
        model_dir = args.model_dir.resolve()
        receipt["model_dir"] = str(model_dir)
        receipt["model_files"] = {p.name: sha256(p) for p in sorted(model_dir.iterdir()) if p.is_file()}
        if receipt["model_files"].get("weights.bin") != WEIGHTS_SHA:
            raise RuntimeError("Frozen tiny-CNN weights differ")
        dataset = ROOT / "datasets"
        receipt["manifest_sha256"] = sha256(dataset / "manifest.json")
        if receipt["manifest_sha256"] != PILOT_MANIFEST_SHA:
            raise RuntimeError("Dataset manifest differs from Pilot")
        membership = json.loads((dataset / "manifest.json").read_text())["baseline_membership"]
        ids = membership["validation"]
        if len(ids) != 220 or len(set(ids)) != 220 or set(ids) & set(membership["test"]):
            raise RuntimeError("Validation membership differs or overlaps Test")
        images = [dataset / "images" / f"{i}.jpg" for i in ids]
        if sha256(args.reference_zip) != REFERENCE_ARCHIVE_SHA:
            raise RuntimeError("P4.1 reference ZIP hash mismatch")
        with zipfile.ZipFile(args.reference_zip) as archive:
            payload = archive.read("validation-predictions.csv")
        if hashlib.sha256(payload).hexdigest() != REFERENCE_CSV_SHA:
            raise RuntimeError("P4.1 reference CSV hash mismatch")
        reference = {r["image_id"]: r for r in csv.DictReader(io.StringIO(payload.decode("utf-8")))}
        if set(reference) != set(ids):
            raise RuntimeError("Reference and Validation membership differ")
        pilot = args.pilot_run.resolve()
        checks = json.loads((pilot / "sha256-manifest.json").read_text())["files"]
        def verified(name):
            path = pilot / name
            if sha256(path) != checks[name]["sha256"] or path.stat().st_size != checks[name]["bytes"]:
                raise RuntimeError(f"Pilot evidence differs: {name}")
            return path
        meta = json.loads(verified("run-metadata.json").read_text())
        if meta["status"] != "COMPLETED" or meta["run_kind"] != "validation_pilot" or meta["cpu_profile"] != "performance-no-turbo":
            raise RuntimeError("Need the successful no-Turbo Validation Pilot")
        if meta["dataset"]["manifest_sha256"] != PILOT_MANIFEST_SHA or meta.get("governor_restore_errors"):
            raise RuntimeError("Pilot dataset or restoration mismatch")
        if json.loads(verified("failures.json").read_text())["failures"]:
            raise RuntimeError("Pilot contains failures")
        receipt["pilot_metadata_sha256"] = sha256(verified("run-metadata.json"))
        for engine in ENGINES:
            print(f"Preparing {engine}", flush=True)
            lock_path = verified(f"environment-locks/{engine}.json")
            lock = json.loads(lock_path.read_text())
            if lock.get("status") != "SMOKE_PASS" or lock["engine"] != engine:
                raise RuntimeError(f"Invalid Pilot lock: {engine}")
            verify_python(sys.executable, lock)
            original = args.source_env_root.resolve() / engine / "bin/python"
            verify_environment(original, lock)
            wheels = out / "wheelhouse" / engine
            wheels.mkdir(parents=True)
            req = out / f"{engine}-requirements.txt"
            req.write_text(hashed_requirements(lock), encoding="utf-8")
            # Reuse only complete verified sets; never modify previous attempts.
            source = args.reuse_wheelhouse.resolve() / engine if args.reuse_wheelhouse else None
            reused = bool(source and source.is_dir() and
                          {p.name for p in source.glob("*.whl")} == set(lock["wheel_sha256"]))
            if reused:
                for wheel in checked_wheels(lock, source):
                    shutil.copyfile(wheel, wheels / wheel.name)
                print(f"Reused verified wheels for {engine}", flush=True)
            else:
                run([original, "-I", "-m", "pip", "--isolated", "download", "--no-deps",
                     "--only-binary=:all:", "--require-hashes", "-r", req, "--dest", wheels])
            verified_wheels = checked_wheels(lock, wheels)
            venv = env_root / engine
            run([sys.executable, "-m", "venv", venv])
            rebuilt = venv / "bin/python"
            # Install named exact pins using only the verified local wheel set.
            run([rebuilt, "-I", "-m", "pip", "--isolated", "install", "--no-index", "--no-deps",
                 "--only-binary=:all:", "--require-hashes", "--find-links", wheels,
                 "--force-reinstall", "-r", req])
            verify_environment(rebuilt, lock)
            shutil.copyfile(lock_path, lock_root / f"{engine}.json")
            original_probe = call_probe(original, engine, model_dir, images[:1], out / f"{engine}-original-probe.json")
            rebuilt_probe = call_probe(rebuilt, engine, model_dir,
                                       images if engine == "tiny-cnn" else images[:1], out / f"{engine}-rebuilt-probe.json")
            if comparable_models(original_probe["models"]) != comparable_models(rebuilt_probe["models"]):
                raise RuntimeError(f"Rebuilt model bytes differ from original: {engine}")
            if original_probe["predictions"][ids[0]] != rebuilt_probe["predictions"][ids[0]]:
                raise RuntimeError(f"Rebuilt smoke output differs: {engine}")
            smoke_error = rebuilt_probe["predictions"][ids[0]]["error"]
            if smoke_error not in (None, "invalid_prediction_format"):
                raise RuntimeError(f"Rebuilt smoke inference failed: {engine}: {smoke_error}")
            receipt["engines"][engine] = {"lock_sha256": sha256(lock_path),
                "original_models": original_probe["models"], "rebuilt_models": rebuilt_probe["models"],
                "installed_environment_logical_bytes": footprint(venv),
                "wheel_bytes": sum(p.stat().st_size for p in verified_wheels),
                "wheelhouse_reused": reused,
                "idle_process_cpu_ns": rebuilt_probe["idle_process_cpu_ns"],
                "pip_check": "PASS", "exact_freeze": "PASS", "offline_install": "PASS"}
            if engine == "tiny-cnn":
                rows = []
                for i in ids:
                    pred = rebuilt_probe["predictions"][i]
                    ref = reference[i]
                    rows.append({"image_id": i, "label": ref["label"], "reference": ref["reference_prediction"],
                                 "prediction": pred["prediction"], "error": pred["error"] or ""})
                with (out / "validation-equivalence.csv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                pairs = sorted((r["image_id"], r["prediction"]) for r in rows)
                digest = hashlib.sha256(json.dumps(pairs,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()
                receipt["validation"] = {"images": 220, "reference_archive_sha256": REFERENCE_ARCHIVE_SHA,
                    "prediction_agreement": sum(r["prediction"] == r["reference"] and not r["error"] for r in rows),
                    "correct": sum(r["prediction"] == r["label"] and not r["error"] for r in rows),
                    "prediction_sha256": digest, "test_predictions": 0}
                write_json(out / "validation-equivalence.json", receipt["validation"])
                if receipt["validation"]["prediction_agreement"] != 220 or receipt["validation"]["correct"] != 210 or digest != REFERENCE_PREDICTIONS_SHA:
                    raise RuntimeError("Full Validation equivalence failed")
            write_json(destination, receipt)
        receipt["status"] = "PASS"
        print(f"Final Preflight evidence: {destination}", flush=True)
        return 0
    except BaseException as exc:
        receipt["status"] = "FAIL"
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        if hasattr(exc, "stderr") and exc.stderr:
            receipt["subprocess_stderr"] = exc.stderr[-8000:]
        raise
    finally:
        write_json(destination, receipt)


if __name__ == "__main__":
    raise SystemExit(main())
