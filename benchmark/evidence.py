"""Verify frozen prediction files and execution-plan coverage before label access."""
import csv
import hashlib
import json
from pathlib import Path
from benchmark.plan import build_plan


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_frozen_run(run_dir, dataset, metadata, *, validation_pilot=False):
    run_dir, dataset = Path(run_dir), Path(dataset)
    checksums = json.loads((run_dir / "sha256-manifest.json").read_text())["files"]
    for name in ("execution-plan.json", "run-metadata.json", "environment.json", "memory.json",
                 "failures.json", "predictions.csv", "predictions-all-rounds.csv", "latency.csv", "cold-start.csv"):
        path = run_dir / name
        expected = checksums.get(name, {})
        if not path.is_file() or digest(path) != expected.get("sha256") or path.stat().st_size != expected.get("bytes"):
            raise ValueError(f"Frozen evidence mismatch: {name}")
    if digest(dataset / "manifest.json") != metadata["dataset"]["manifest_sha256"]:
        raise ValueError("Dataset manifest mismatch")
    plan = json.loads((run_dir / "execution-plan.json").read_text())
    if digest(run_dir / "execution-plan.json") != metadata["execution_plan_sha256"]:
        raise ValueError("Execution plan hash mismatch")
    if plan != build_plan(dataset, metadata["seed"], validation_pilot=validation_pilot):
        raise ValueError("Execution plan differs from deterministic plan")
    if json.loads((run_dir / "failures.json").read_text())["failures"]:
        raise ValueError("Run contains infrastructure failures")
    def read(name):
        with (run_dir / name).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))
    expected_hot = [(e, str(r["round"]), i) for r in plan["hot_rounds"]
                    for e in r["engine_order"] for i in r["image_order"]]
    all_rows, latency = read("predictions-all-rounds.csv"), read("latency.csv")
    for name, rows in (("predictions-all-rounds.csv", all_rows), ("latency.csv", latency)):
        keys = [(r["engine"], r["round"], r["image_id"]) for r in rows]
        if keys != expected_hot:
            raise ValueError(f"Unexpected order, duplicate or missing row: {name}")
    if any(int(r["latency_ns"]) <= 0 for r in latency):
        raise ValueError("Nonpositive inference timing")
    if any(a["error"] != b["error"] for a,b in zip(all_rows, latency)):
        raise ValueError("Prediction/latency error mismatch")
    first = [{k:v for k,v in row.items() if k != "round"} for row in all_rows if row["round"] == "1"]
    if read("predictions.csv") != first:
        raise ValueError("First-round frozen records differ")
    expected_cold = [(e, str(b["block"]), str(i), b["image_id"]) for b in plan["cold_start_blocks"]
                     for i,e in enumerate(b["engine_order"],1)]
    cold = read("cold-start.csv")
    if [(r["engine"],r["block"],r["order_index"],r["image_id"]) for r in cold] != expected_cold:
        raise ValueError("Cold-start coverage/order mismatch")
    if any(int(r["cold_start_ns"]) <= 0 or int(r["first_inference_ns"]) <= 0 for r in cold):
        raise ValueError("Nonpositive cold timing")
    return {"hot_rows": len(expected_hot), "cold_rows": len(cold), "first_round_rows": len(first)}
