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
            metric_result["two_sided_bootstrap_p"] = min(1.0, 2 * min(
                sum(v <= 0 for v in values) / iterations,
                sum(v >= 0 for v in values) / iterations,
            ))
        result["difference_left_minus_right"][metric] = metric_result
    return result
