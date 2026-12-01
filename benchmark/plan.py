from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

ENGINES = ("tiny-cnn", "ddddocr-1.4.11", "ddddocr-1.6.1")


def load_test_ids(dataset_dir: Path) -> list[str]:
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    ids = manifest["baseline_membership"]["test"]
    if len(ids) != 200 or len(set(ids)) != 200:
        raise ValueError("The fixed Test split must contain exactly 200 unique images")
    return list(ids)


def build_plan(dataset_dir: Path, seed: int = 20261201) -> dict[str, Any]:
    ids = load_test_ids(dataset_dir)
    rng = random.Random(seed)
    cold_blocks = []
    for block in range(10):
        cold_blocks.append({
            "block": block + 1,
            "engine_order": rng.sample(list(ENGINES), len(ENGINES)),
            "image_id": rng.choice(ids),
        })
    hot_rounds = []
    for round_number in range(1, 6):
        hot_rounds.append({
            "round": round_number,
            "engine_order": rng.sample(list(ENGINES), len(ENGINES)),
            "image_order": rng.sample(ids, len(ids)),
        })
    return {
        "schema_version": 1,
        "seed": seed,
        "engines": list(ENGINES),
        "test_count": 200,
        "cold_start_blocks": cold_blocks,
        "warmup_image_order": rng.sample(ids, len(ids)),
        "hot_rounds": hot_rounds,
        "randomization": "Python random.Random(seed); plan generated before execution",
    }


def canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def write_plan(path: Path, plan: dict[str, Any]) -> str:
    payload = canonical_json_bytes(plan)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()
