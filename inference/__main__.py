from __future__ import annotations

import argparse
import json
from pathlib import Path

from inference.runtime import load_model


def main() -> int:
    parser = argparse.ArgumentParser(description="Run frozen tiny-CNN inference on one local image.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path("models/tiny-cnn"))
    args = parser.parse_args()

    model = load_model(args.model_dir)
    prediction = model.predict_path(args.image)
    print(json.dumps({"prediction": prediction.text}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
