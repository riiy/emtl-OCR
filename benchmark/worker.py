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
                started = time.perf_counter_ns()
                try:
                    with contextlib.redirect_stdout(sys.stderr):
                        raw = engine.predict(path)
                    elapsed = time.perf_counter_ns() - started
                    text = raw if isinstance(raw, str) else str(raw)
                    valid = re.fullmatch(r"[0-9]{4}", text) is not None
                    emit({
                        "type": "prediction", "image_id": path.stem,
                        "prediction": text if valid else "", "raw_prediction": text,
                        "latency_ns": elapsed, "error": None if valid else "invalid_prediction_format",
                    })
                except Exception as exc:
                    elapsed = time.perf_counter_ns() - started
                    emit({
                        "type": "prediction", "image_id": path.stem,
                        "prediction": "", "raw_prediction": "", "latency_ns": elapsed,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
            emit({"type": "batch_complete", "count": len(paths)})
        except Exception as exc:
            emit({"type": "command_error", "error": f"{type(exc).__name__}: {exc}"})
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
