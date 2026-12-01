from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import time
from pathlib import Path

from benchmark.engines import load_engine


def emit(value: dict) -> None:
    sys.stdout.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def normalize_prediction(raw: object) -> tuple[str, str, str | None]:
    if not isinstance(raw, str):
        return "", repr(raw), "invalid_prediction_type"
    normalized = raw.strip()
    if re.fullmatch(r"[0-9]{4}", normalized):
        return normalized, raw, None
    return "", raw, "invalid_prediction_format"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=0)
    args = parser.parse_args()

    try:
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, {args.cpu})
        with contextlib.redirect_stdout(sys.stderr):
            engine = load_engine(args.engine, args.model_dir)
        emit({"type": "ready", "pid": os.getpid(), "engine": args.engine,
              "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
              "metadata": engine.metadata})
    except Exception as exc:
        emit({"type": "startup_error", "error": f"{type(exc).__name__}: {exc}"})
        return 2

    for line in sys.stdin:
        try:
            command = json.loads(line)
            if command.get("cmd") == "shutdown":
                emit({"type": "shutdown"})
                return 0
            if command.get("cmd") != "predict":
                raise ValueError("Unknown worker command")
            paths = command.get("paths")
            if not isinstance(paths, list):
                raise ValueError("paths must be a list")
            for raw_path in paths:
                path = Path(raw_path)
                # Read the original image bytes outside the inference timer.
                # A failed input read is an infrastructure failure.
                data = path.read_bytes()
                with contextlib.redirect_stdout(sys.stderr):
                    started = time.perf_counter_ns()
                    try:
                        raw = engine.predict_bytes(data)
                    except Exception as exc:
                        elapsed = time.perf_counter_ns() - started
                        prediction, original = "", ""
                        error = f"{type(exc).__name__}: {exc}"
                    else:
                        elapsed = time.perf_counter_ns() - started
                        prediction, original, error = normalize_prediction(raw)
                emit({
                    "type": "prediction", "image_id": path.stem,
                    "prediction": prediction, "raw_prediction": original,
                    "latency_ns": elapsed, "error": error,
                })
            emit({"type": "batch_complete", "count": len(paths)})
        except Exception as exc:
            emit({"type": "command_error", "error": f"{type(exc).__name__}: {exc}"})
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
