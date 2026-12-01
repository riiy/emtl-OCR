from __future__ import annotations

import math
import random
from typing import Iterable


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("invalid binomial counts")
    p = successes / total
    z2 = z * z
    denominator = 1 + z2 / total
    center = (p + z2 / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z2 / (4 * total * total)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def exact_mcnemar_pvalue(left_only: int, right_only: int) -> float:
    n = left_only + right_only
    if n == 0:
        return 1.0
    k = min(left_only, right_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def holm_adjust(pvalues: Iterable[float]) -> list[float]:
    values = list(pvalues)
    if any(not 0 <= p <= 1 for p in values):
        raise ValueError("p-values must be between zero and one")
    order = sorted(range(len(values)), key=values.__getitem__)
    adjusted = [0.0] * len(values)
    running = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def percentile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("cannot calculate percentile of empty data")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def bootstrap_latency(left: dict[str, list[int]], right: dict[str, list[int]], *,
                      iterations: int = 10_000, seed: int = 20261202, image_count: int = 200) -> dict:
    if iterations < 1 or image_count < 1:
        raise ValueError("Positive iterations and image_count required")
    ids = sorted(left)
    if set(left) != set(right) or len(ids) != image_count:
        raise ValueError(f"paired bootstrap requires {image_count} shared images, found {len(ids)}")
    if any(len(left[i]) != 5 or len(right[i]) != 5 for i in ids):
        raise ValueError("each image must have exactly five latency observations")
    rng = random.Random(seed)
    observed = {}
    for name, data in (("left", left), ("right", right)):
        flat = [float(x) for image_id in ids for x in data[image_id]]
        observed[name] = {
            "mean_ns": sum(flat) / len(flat),
            "p50_ns": percentile(flat, 0.50),
            "p95_ns": percentile(flat, 0.95),
        }
    samples = {metric: [] for metric in ("mean_ns", "p50_ns", "p95_ns")}
    for _ in range(iterations):
        chosen = [ids[rng.randrange(len(ids))] for _ in ids]
        left_values = [float(v) for image_id in chosen for v in left[image_id]]
        right_values = [float(v) for image_id in chosen for v in right[image_id]]
        for metric, q in (("mean_ns", None), ("p50_ns", 0.50), ("p95_ns", 0.95)):
            if q is None:
                delta = sum(left_values) / len(left_values) - sum(right_values) / len(right_values)
            else:
                delta = percentile(left_values, q) - percentile(right_values, q)
            samples[metric].append(delta)
    result = {"iterations": iterations, "seed": seed, "left": observed["left"], "right": observed["right"], "difference_left_minus_right": {}}
    for metric, values in samples.items():
        low, high = percentile(values, 0.025), percentile(values, 0.975)
        metric_result = {
            "estimate_ns": observed["left"][metric] - observed["right"][metric],
            "ci95_ns": [low, high],
        }
        if metric == "mean_ns":
            # Center the bootstrap differences at the observed estimate to
            # approximate the null of zero mean difference. The +1 correction
            # makes finite Monte Carlo resolution explicit.
            estimate = metric_result["estimate_ns"]
            exceed = sum(abs(v - estimate) >= abs(estimate) for v in values)
            metric_result["two_sided_bootstrap_p"] = (exceed + 1) / (iterations + 1)
            metric_result["p_method"] = "centered paired image-cluster bootstrap; two-sided absolute tail; plus-one correction"
        result["difference_left_minus_right"][metric] = metric_result
    return result


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j-1] + (a != b)))
        previous = current
    return previous[-1]


def prediction_category(row: dict, label: str) -> str:
    error = row.get("error") or ""
    raw = row.get("raw_prediction", "").strip()
    if error == "invalid_prediction_type":
        return "invalid_type"
    if error and error != "invalid_prediction_format":
        return "inference_exception"
    if not raw:
        return "empty"
    if not raw.isascii() or not raw.isdigit():
        return "non_ascii_digits"
    if len(raw) != 4:
        return "length_mismatch"
    return "correct" if row["prediction"] == label and not error else "wrong_digits"


def accuracy_details(rows: dict, labels: dict) -> dict:
    if set(rows) != set(labels) or not labels:
        raise ValueError("Predictions and labels must cover the same nonempty set")
    categories = {}
    edits = 0
    leading = [i for i, label in labels.items() if label.startswith("0")]
    for image_id, label in labels.items():
        row = rows[image_id]
        category = prediction_category(row, label)
        categories[category] = categories.get(category, 0) + 1
        # Preserve actual string for character accuracy, including wrong
        # lengths; exceptions and non-string outputs count as empty.
        raw = "" if category in ("invalid_type", "inference_exception") else row["raw_prediction"].strip()
        edits += edit_distance(label, raw)
    total_chars = sum(map(len, labels.values()))
    zero_correct = sum(rows[i]["prediction"] == labels[i] and not rows[i].get("error") for i in leading)
    return {"character_accuracy": max(0.0, 1 - edits / total_chars),
            "character_edit_distance": edits, "reference_characters": total_chars,
            "leading_zero_total": len(leading), "leading_zero_correct": zero_correct,
            "leading_zero_accuracy": zero_correct / len(leading) if leading else None,
            "error_categories": categories,
            "invalid_or_exception_count": sum(v for k, v in categories.items() if k not in ("correct", "wrong_digits"))}
