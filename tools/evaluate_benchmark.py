from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.plan import ENGINES, load_test_ids, load_pilot_ids
from benchmark.statistics import exact_mcnemar_pvalue, holm_adjust, percentile, wilson_interval, accuracy_details, prediction_category
from benchmark.evidence import check_frozen_run

PAIRS = (("tiny-cnn", "ddddocr-1.4.11"), ("tiny-cnn", "ddddocr-1.6.1"), ("ddddocr-1.4.11", "ddddocr-1.6.1"))


def sha256(path: Path) -> str:
    h = hashlib.sha256(path.read_bytes())
    return h.hexdigest()


def bootstrap_ci(values: dict[str, list[int]], *, iterations: int = 10_000, seed: int = 20261203, image_count: int = 200) -> dict:
    ids = sorted(values)
    if len(ids) != image_count or any(len(values[x]) != 5 for x in ids):
        raise ValueError(f"Expected five latency samples for each of {image_count} images")
    rng = random.Random(seed)
    distributions = {"mean_ns": [], "p50_ns": [], "p95_ns": []}
    flat = [float(v) for image_id in ids for v in values[image_id]]
    observed = {"mean_ns": sum(flat) / len(flat), "p50_ns": percentile(flat, .5), "p95_ns": percentile(flat, .95)}
    for _ in range(iterations):
        chosen = [ids[rng.randrange(image_count)] for _ in range(image_count)]
        sample = [float(v) for image_id in chosen for v in values[image_id]]
        distributions["mean_ns"].append(sum(sample) / len(sample))
        distributions["p50_ns"].append(percentile(sample, .5))
        distributions["p95_ns"].append(percentile(sample, .95))
    return {metric: {"estimate_ns": observed[metric], "ci95_ns": [percentile(samples, .025), percentile(samples, .975)]}
            for metric, samples in distributions.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate frozen P4.2 predictions; this is the only program that reads labels.csv.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets")
    parser.add_argument("--validation-pilot", action="store_true", help="Explicitly evaluate Validation pilot evidence, not Test")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    metadata = json.loads((run_dir / "run-metadata.json").read_text(encoding="utf-8"))
    if metadata.get("status") != "COMPLETED" or metadata.get("governor_restore_errors"):
        raise SystemExit("Refusing to evaluate an incomplete/failed run or one with CPU governor restoration errors")
    run_kind = "validation_pilot" if args.validation_pilot else "formal_test"
    if metadata.get("run_kind") != run_kind:
        raise SystemExit("Run kind does not match evaluation mode")
    image_count = 20 if args.validation_pilot else 200
    cold_count = 2 if args.validation_pilot else 10
    coverage = check_frozen_run(run_dir, args.dataset, metadata, validation_pilot=args.validation_pilot)
    checksum_file = json.loads((run_dir / "sha256-manifest.json").read_text(encoding="utf-8"))
    prediction_path = run_dir / "predictions.csv"
    expected = checksum_file["files"].get("predictions.csv", {}).get("sha256")
    if not expected or sha256(prediction_path) != expected:
        raise SystemExit("Frozen predictions.csv SHA-256 does not match the run manifest")
    for filename in ("predictions-all-rounds.csv", "latency.csv", "cold-start.csv"):
        expected_file = checksum_file["files"].get(filename, {}).get("sha256")
        if not expected_file or sha256(run_dir / filename) != expected_file:
            raise SystemExit(f"Frozen {filename} SHA-256 does not match the run manifest")

    test_ids = set(load_pilot_ids(args.dataset) if args.validation_pilot else load_test_ids(args.dataset))
    labels = {}
    if not args.validation_pilot:
        if not metadata.get("isolation", {}).get("labels_masked") or not metadata.get("final_preflight_sha256"):
            raise SystemExit("Missing formal isolation or preflight evidence")
        proof = run_dir / "final-preflight.json"
        if sha256(proof) != metadata["final_preflight_sha256"]:
            raise SystemExit("Final Preflight receipt changed")
        label_bytes = (args.dataset / "labels.csv").read_bytes()
        blob = hashlib.sha1(f"blob {len(label_bytes)}\0".encode() + label_bytes).hexdigest()
        if blob != metadata["labels_git_blob"]:
            raise SystemExit("Authoritative labels differ from recorded Git object")
    with (args.dataset / "labels.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["image_id"] in test_ids:
                if row["image_id"] in labels:
                    raise SystemExit("Duplicate authoritative label")
                labels[row["image_id"]] = row["label"]
    if set(labels) != test_ids or any(len(v) != 4 or not v.isascii() or not v.isdigit() for v in labels.values()):
        raise SystemExit("Authoritative labels do not exactly cover the selected dataset split")

    predictions = {engine: {} for engine in ENGINES}
    with prediction_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            engine, image_id = row["engine"], row["image_id"]
            if engine not in predictions or image_id not in test_ids or image_id in predictions[engine]:
                raise SystemExit(f"Unexpected or duplicate prediction row: {engine}/{image_id}")
            predictions[engine][image_id] = row
    if any(set(rows) != test_ids for rows in predictions.values()):
        raise SystemExit("Each engine must have exactly one frozen prediction for every selected image")

    accuracy = {}
    error_rows = []
    for engine, rows in predictions.items():
        correct = sum(rows[i]["prediction"] == labels[i] for i in test_ids)
        low, high = wilson_interval(correct, image_count)
        accuracy[engine] = {"correct": correct, "total": image_count, "accuracy": correct / image_count,
                            "wilson_95": [low, high], **accuracy_details(rows, labels), "tiny_cnn_gate": (correct >= 180) if engine == "tiny-cnn" and not args.validation_pilot else None}
        for image_id, row in rows.items():
            if row["prediction"] != labels[image_id]:
                error_rows.append({"engine": engine, "image_id": image_id, "label": labels[image_id],
                                   "prediction": row["prediction"], "raw_prediction": row["raw_prediction"], "error": row["error"], "category": prediction_category(row, labels[image_id])})

    all_predictions = {engine: {} for engine in ENGINES}
    with (run_dir / "predictions-all-rounds.csv").open(newline="", encoding="utf-8") as stream:
        seen = set()
        for row in csv.DictReader(stream):
            engine, image_id, round_number = row["engine"], row["image_id"], int(row["round"])
            key = (engine, image_id, round_number)
            if engine not in all_predictions or image_id not in test_ids or not 1 <= round_number <= 5 or key in seen:
                raise SystemExit(f"Unexpected or duplicate repeated prediction row: {key}")
            seen.add(key)
            all_predictions[engine].setdefault(image_id, {})[round_number] = row["prediction"]
    consistency = {}
    for engine in ENGINES:
        if set(all_predictions[engine]) != test_ids or any(len(v) != 5 for v in all_predictions[engine].values()):
            raise SystemExit(f"Expected five predictions per Test image for {engine}")
        for image_id in test_ids:
            if all_predictions[engine][image_id][1] != predictions[engine][image_id]["prediction"]:
                raise SystemExit(f"First-round prediction mismatch between frozen files: {engine}/{image_id}")
        stable = sum(len(set(v.values())) == 1 for v in all_predictions[engine].values())
        consistency[engine] = {"stable_images": stable, "total_images": image_count, "stability_rate": stable / image_count,
                               "round_correct": [sum(all_predictions[engine][i][r] == labels[i] for i in test_ids) for r in range(1,6)],
                               "round_accuracy": [sum(all_predictions[engine][i][r] == labels[i] for i in test_ids)/image_count for r in range(1,6)]}

    comparisons = []
    raw_p = []
    for left, right in PAIRS:
        left_only = sum(predictions[left][i]["prediction"] == labels[i] and predictions[right][i]["prediction"] != labels[i] for i in test_ids)
        right_only = sum(predictions[right][i]["prediction"] == labels[i] and predictions[left][i]["prediction"] != labels[i] for i in test_ids)
        p = exact_mcnemar_pvalue(left_only, right_only)
        raw_p.append(p)
        comparisons.append({"left": left, "right": right,
                            "accuracy_difference_percentage_points": 100 * (accuracy[left]["accuracy"] - accuracy[right]["accuracy"]),
                            "left_only_correct": left_only, "right_only_correct": right_only,
                            "discordant_images": left_only + right_only,
                            "prediction_disagreements": sum(predictions[left][i]["prediction"] != predictions[right][i]["prediction"] for i in test_ids),
                            "mcnemar_exact_p": p})
    adjusted = holm_adjust(raw_p)
    for item, value in zip(comparisons, adjusted):
        item["holm_adjusted_p"] = value
        item["significant_at_fwer_0_05"] = value < .05

    latencies = {engine: {} for engine in ENGINES}
    latency_rows = []
    with (run_dir / "latency.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            latency_rows.append(row)
            engine, image_id = row["engine"], row["image_id"]
            latencies[engine].setdefault(image_id, []).append(int(row["latency_ns"]))
    if any(set(rows) != test_ids or any(len(v) != 5 for v in rows.values()) for rows in latencies.values()):
        raise SystemExit("Latency data must contain exactly five rounds for every engine/image pair")

    cold = {engine: [] for engine in ENGINES}
    with (run_dir / "cold-start.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["engine"] in cold:
                cold[row["engine"]].append(row)
    cold_summary = {}
    for engine, rows in cold.items():
        if len(rows) != cold_count:
            raise SystemExit(f"Expected {cold_count} independent cold starts for {engine}; found {len(rows)}")
        starts = [float(row["cold_start_ns"]) for row in rows]
        firsts = [float(row["first_inference_ns"]) for row in rows]
        cold_summary[engine] = {
            "cold_start_mean_ns": sum(starts) / len(starts), "cold_start_p50_ns": percentile(starts, .5),
            "cold_start_p95_ns": percentile(starts, .95),
            "first_inference_mean_ns": sum(firsts) / len(firsts),
            "first_inference_p50_ns": percentile(firsts, .5),
            "first_inference_p95_ns": percentile(firsts, .95),
        }

    performance = {}
    for engine in ENGINES:
        flat = [x for image_id in sorted(test_ids) for x in latencies[engine][image_id]]
        round_totals = [sum(int(row["latency_ns"]) for row in latency_rows if row["engine"] == engine and int(row["round"]) == round_number)
                        for round_number in range(1, 6)]
        mean_round_seconds = (sum(round_totals) / len(round_totals)) / 1e9
        performance[engine] = {
            "mean_latency_ns": sum(flat) / len(flat), "p50_latency_ns": percentile([float(x) for x in flat], .5),
            "p95_latency_ns": percentile([float(x) for x in flat], .95),
            "mean_image_round_seconds": mean_round_seconds,
            "five_rounds_total_seconds": sum(flat) / 1e9,
            "images_per_second": image_count / mean_round_seconds,
            "round_mean_latency_ns": [total / image_count for total in round_totals],
            "bootstrap_95_ci": bootstrap_ci(latencies[engine], image_count=image_count),
        }

    latency_comparisons = []
    latency_raw_p = []
    from benchmark.statistics import bootstrap_latency
    for index, (left, right) in enumerate(PAIRS):
        result = bootstrap_latency(latencies[left], latencies[right], iterations=10_000, seed=20261210 + index, image_count=image_count)
        mean_p = result["difference_left_minus_right"]["mean_ns"]["two_sided_bootstrap_p"]
        latency_raw_p.append(mean_p)
        latency_comparisons.append({"left": left, "right": right, "bootstrap": result})
    latency_adjusted = holm_adjust(latency_raw_p)
    for item, value in zip(latency_comparisons, latency_adjusted):
        item["mean_latency_holm_adjusted_p"] = value
        item["mean_latency_significant_at_fwer_0_05"] = value < .05

    (run_dir / "errors.csv").write_text("", encoding="utf-8")
    with (run_dir / "errors.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["engine", "image_id", "label", "prediction", "raw_prediction", "error", "category"])
        writer.writeheader()
        writer.writerows(error_rows)
    result = {
        "schema_version": 2, "frozen_coverage": coverage, "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "prediction_sha256": expected, "run_kind": run_kind, "image_count": image_count,
        "test_count": 0 if args.validation_pilot else image_count, "accuracy": accuracy,
        "accuracy_pairwise_exact_mcnemar": comparisons,
        "prediction_consistency_across_five_rounds": consistency,
        "cold_start_and_first_inference": cold_summary,
        "performance": performance, "performance_pairwise_paired_bootstrap": latency_comparisons,
        "memory": json.loads((run_dir / "memory.json").read_text(encoding="utf-8")),
        "environment": json.loads((run_dir / "environment.json").read_text(encoding="utf-8")),
        "performance_statistics": {"bootstrap_iterations": 10_000, "confidence_level": .95,
                                   "primary_metric": "mean_latency_ns", "holm_family_error_rate": .05,
                                   "sampling_unit": "image; five repeated timings remain clustered",
                                   "mean_p_method": "centered two-sided bootstrap with plus-one correction",
                                   "intervals": "unadjusted percentile intervals, conditional on fixed dataset/host/rounds"},
        "accuracy_statistics": {"interval": "95% Wilson", "paired_test": "exact McNemar", "holm_family_error_rate": .05},
        "limitations": ["Validation pilot only; no formal claims or gate." if args.validation_pilot else "Public fixed Test set; not a confidential blind test.",
                        "ddddOCR native defaults are retained except ONNX Runtime intra/inter-op threads are set to one.",
                        "Mean latency is the primary performance metric; P50/P95 are secondary."],
    }
    (run_dir / "statistics.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_lines = ["# P4.2 Validation Pilot (not formal Test)" if args.validation_pilot else "# P4.2 Three-Engine Benchmark Report", "", "**Status: completed prediction run; statistical evaluation generated.**", "",
                    "## Accuracy", "", f"| Engine | Correct / {image_count} | Accuracy | 95% Wilson CI |", "|---|---:|---:|---:|"]
    for engine in ENGINES:
        item = accuracy[engine]
        report_lines.append(f"| {engine} | {item['correct']}/{image_count} | {item['accuracy']:.2%} | {item['wilson_95'][0]:.2%}–{item['wilson_95'][1]:.2%} |")
    report_lines += ["", "## Character and leading-zero accuracy", "",
                     "| Engine | Character accuracy | Leading zero correct / total | Invalid or exception |", "|---|---:|---:|---:|"]
    for engine in ENGINES:
        item = accuracy[engine]
        report_lines.append(f"| {engine} | {item['character_accuracy']:.2%} | {item['leading_zero_correct']}/{item['leading_zero_total']} | {item['invalid_or_exception_count']} |")
    report_lines += ["", "Character accuracy = max(0, 1 - total Levenshtein edits / reference characters); exceptions and non-string outputs count as empty. Leading-zero accuracy is exact image accuracy on labels starting with zero. See errors.csv for categories and statistics.json for all five round accuracies."]
    report_lines += ["", "## Cold start and first inference", "", "| Engine | Cold-start mean (ms) | First inference mean (ms) |", "|---|---:|---:|"]
    for engine in ENGINES:
        item = cold_summary[engine]
        report_lines.append(f"| {engine} | {item['cold_start_mean_ns']/1e6:.3f} | {item['first_inference_mean_ns']/1e6:.3f} |")
    report_lines += ["", "## Hot inference", "", "| Engine | Mean ms (95% CI) | P50 ms (95% CI) | P95 ms (95% CI) | Mean round s | Images/s |", "|---|---:|---:|---:|---:|---:|"]
    for engine in ENGINES:
        item = performance[engine]
        ci = item["bootstrap_95_ci"]
        report_lines.append(f"| {engine} | {item['mean_latency_ns']/1e6:.3f} ({ci['mean_ns']['ci95_ns'][0]/1e6:.3f}–{ci['mean_ns']['ci95_ns'][1]/1e6:.3f}) | {item['p50_latency_ns']/1e6:.3f} ({ci['p50_ns']['ci95_ns'][0]/1e6:.3f}–{ci['p50_ns']['ci95_ns'][1]/1e6:.3f}) | {item['p95_latency_ns']/1e6:.3f} ({ci['p95_ns']['ci95_ns'][0]/1e6:.3f}–{ci['p95_ns']['ci95_ns'][1]/1e6:.3f}) | {item['mean_image_round_seconds']:.3f} | {item['images_per_second']:.3f} |")
    report_lines += ["", "## Accuracy comparisons", "", "| Pair | Difference (pp) | Discordant correctness | Raw p | Holm p |", "|---|---:|---:|---:|---:|"]
    for item in comparisons:
        report_lines.append(f"| {item['left']} vs {item['right']} | {item['accuracy_difference_percentage_points']:.2f} | {item['left_only_correct']} / {item['right_only_correct']} | {item['mcnemar_exact_p']:.6g} | {item['holm_adjusted_p']:.6g} |")
    report_lines += ["", "## Mean latency comparisons", "", "| Pair | Difference ms | 95% Bootstrap CI ms | Raw p | Holm p |", "|---|---:|---:|---:|---:|"]
    for item in latency_comparisons:
        metric = item["bootstrap"]["difference_left_minus_right"]["mean_ns"]
        report_lines.append(f"| {item['left']} vs {item['right']} | {metric['estimate_ns']/1e6:.3f} | {metric['ci95_ns'][0]/1e6:.3f}–{metric['ci95_ns'][1]/1e6:.3f} | {metric['two_sided_bootstrap_p']:.6g} | {item['mean_latency_holm_adjusted_p']:.6g} |")
    report_lines += ["", "## Prediction consistency", "", f"| Engine | Stable images / {image_count} | Stability |", "|---|---:|---:|"]
    for engine in ENGINES:
        item = consistency[engine]
        report_lines.append(f"| {engine} | {item['stable_images']}/{image_count} | {item['stability_rate']:.2%} |")
    report_lines += ["", "## Memory and environment", "", "| Engine | Init RSS MiB | Post-warmup MiB | Peak RSS MiB | CPU 2 mean max (%) |", "|---|---:|---:|---:|---:|"]
    memory_data = result["memory"]
    for engine in ENGINES:
        item = memory_data[engine]
        cpu2_means = item.get("cpu2_utilization_percent_means", [])
        cpu2_mean_max = max(cpu2_means) if cpu2_means else float("nan")
        report_lines.append(f"| {engine} | {item['initialization_rss_mib']:.2f} | {item['post_warmup_rss_mib']:.2f} | {item['peak_rss_mib']:.2f} | {cpu2_mean_max:.2f} |")
    report_lines += ["", "## Interpretation", "", ("Validation pilot only; do not use these numbers as formal Test evidence. " if args.validation_pilot else "The fixed Test set is public. ") + "Results characterize this dataset and the recorded physical host only. ddddOCR native defaults are retained except for the disclosed ONNX Runtime single-thread cap. See statistics.json and environment.json for detailed evidence.", ""]
    report_lines += ["", "## CPU configuration", "", "CPU profile: " + str(metadata.get("cpu_profile", "legacy/unspecified")) + ". See environment.json for original, active and restored CPU settings."]
    (run_dir / "report.md").write_text("\n".join(report_lines), encoding="utf-8")
    manifest = json.loads((run_dir / "sha256-manifest.json").read_text(encoding="utf-8"))
    for path in (run_dir / "errors.csv", run_dir / "statistics.json", run_dir / "report.md"):
        manifest["files"][path.name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    (run_dir / "sha256-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"accuracy": accuracy, "statistics": str(run_dir / "statistics.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
