from __future__ import annotations

import argparse
import csv
import json
import math
import struct
import sys
from pathlib import Path

import torch
import PIL
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference.runtime import TinyCNN, decode_logits, preprocess_image as pure_preprocess
from training.data import preprocess_image as reference_preprocess
from training.models import TinyCaptchaCNN

EXPECTED_VALIDATION_IMAGES = 220
EXPECTED_VALIDATION_CORRECT = 210
ATOL = 1e-4
RTOL = 1e-5


def _load_reference_model(model_dir: Path) -> TinyCaptchaCNN:
    metadata = json.loads((model_dir / "weights.json").read_text(encoding="utf-8"))
    raw = (model_dir / metadata["weights_file"]).read_bytes()
    state = {}
    for item in metadata["tensors"]:
        count = math.prod(item["shape"])
        values = struct.unpack("<" + "f" * count, raw[item["offset"]:item["offset"] + item["nbytes"]])
        state[item["name"]] = torch.tensor(values, dtype=torch.float32).reshape(item["shape"])
    model = TinyCaptchaCNN("C").cpu().eval()
    model.load_state_dict(state, strict=True)
    return model


def validate(dataset_dir: Path, model_dir: Path, output_dir: Path) -> dict:
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    validation_records = [item for item in manifest["images"] if item["split"] == "validation"]
    if len(validation_records) != EXPECTED_VALIDATION_IMAGES:
        raise AssertionError(f"Expected 220 Validation images, found {len(validation_records)}")
    validation_ids = {item["image_id"] for item in validation_records}

    labels = {}
    with (dataset_dir / "labels.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["image_id", "label"]:
            raise AssertionError("labels.csv must contain exactly image_id,label")
        for row in reader:
            image_id = row["image_id"]
            if image_id in validation_ids:
                label = row["label"]
                if len(label) != 4 or not label.isascii() or not label.isdigit():
                    raise AssertionError(f"Invalid four-digit Validation label for {image_id}")
                labels[image_id] = label
    if set(labels) != validation_ids:
        raise AssertionError("Validation labels are incomplete")

    runtime = TinyCNN.load(model_dir)
    reference = _load_reference_model(model_dir)
    runtime_weights = runtime._tensors
    reference_state = reference.state_dict()
    for name, tensor in reference_state.items():
        expected = torch.tensor(runtime_weights[name], dtype=torch.float32).reshape(tensor.shape)
        if not torch.equal(tensor, expected):
            raise AssertionError(f"PyTorch reference weight differs from exported tensor: {name}")

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "validation-predictions.csv"
    total_logits = 0
    max_abs_diff = 0.0
    max_tolerance_ratio = 0.0
    exact_preprocessing = True
    exact_predictions = True
    correct = 0
    leading_zero_truth = 0
    leading_zero_exact = 0

    with predictions_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "image_id", "label", "reference_prediction", "pure_python_prediction",
                "prediction_match", "reference_correct", "leading_zero_label",
            ],
        )
        writer.writeheader()
        for record in validation_records:
            image_id = record["image_id"]
            image_path = dataset_dir / record["path"]
            with Image.open(image_path) as source:
                image = source.copy()

            pure_values = pure_preprocess(image)
            pure_tensor = torch.tensor(pure_values, dtype=torch.float32).reshape(3, 24, 64)
            reference_tensor = reference_preprocess(image)
            if not torch.equal(pure_tensor, reference_tensor):
                exact_preprocessing = False
                raise AssertionError(f"Preprocessing mismatch for {image_id}")

            with torch.no_grad():
                reference_logits = reference(reference_tensor.unsqueeze(0))[0]
            pure_logits = runtime.predict_logits(image)
            pure_flat = [value for position in pure_logits for value in position]
            reference_flat = reference_logits.reshape(-1).tolist()
            for actual, expected in zip(pure_flat, reference_flat):
                difference = abs(actual - expected)
                tolerance = ATOL + RTOL * abs(expected)
                max_abs_diff = max(max_abs_diff, difference)
                max_tolerance_ratio = max(max_tolerance_ratio, difference / tolerance if tolerance else 0.0)
                total_logits += 1
                if difference > tolerance:
                    raise AssertionError(
                        f"Logit mismatch for {image_id}: actual={actual}, reference={expected}, "
                        f"difference={difference}, tolerance={tolerance}"
                    )

            reference_prediction = "".join(str(int(value)) for value in reference_logits.argmax(dim=1).tolist())
            pure_prediction = decode_logits(pure_logits)
            prediction_match = reference_prediction == pure_prediction
            if not prediction_match:
                exact_predictions = False
                raise AssertionError(
                    f"Prediction mismatch for {image_id}: pure={pure_prediction}, reference={reference_prediction}"
                )
            is_correct = pure_prediction == labels[image_id]
            correct += int(is_correct)
            is_leading_zero = labels[image_id].startswith("0")
            if is_leading_zero:
                leading_zero_truth += 1
                leading_zero_exact += int(is_correct)
            writer.writerow({
                "image_id": image_id,
                "label": labels[image_id],
                "reference_prediction": reference_prediction,
                "pure_python_prediction": pure_prediction,
                "prediction_match": prediction_match,
                "reference_correct": is_correct,
                "leading_zero_label": is_leading_zero,
            })

    if correct != EXPECTED_VALIDATION_CORRECT:
        raise AssertionError(
            f"Frozen Validation accuracy changed: expected {EXPECTED_VALIDATION_CORRECT}/220, got {correct}/220"
        )

    summary = {
        "format": "emtl-ocr-p4-validation-equivalence-v1",
        "split": "validation",
        "test_split_accessed": False,
        "images": EXPECTED_VALIDATION_IMAGES,
        "reference_correct_images": correct,
        "pure_python_correct_images": correct,
        "reference_accuracy": correct / EXPECTED_VALIDATION_IMAGES,
        "pure_python_accuracy": correct / EXPECTED_VALIDATION_IMAGES,
        "prediction_agreement": EXPECTED_VALIDATION_IMAGES,
        "prediction_agreement_images": EXPECTED_VALIDATION_IMAGES,
        "prediction_agreement_rate": 1.0,
        "logits_compared": total_logits,
        "logits_atol": ATOL,
        "logits_rtol": RTOL,
        "max_absolute_logit_difference": max_abs_diff,
        "max_tolerance_ratio": max_tolerance_ratio,
        "preprocessing_exact": exact_preprocessing,
        "predictions_exact": exact_predictions,
        "leading_zero_validation_images": leading_zero_truth,
        "leading_zero_correct_images": leading_zero_exact,
        "weights_sha256": runtime.metadata["weights_sha256"],
        "source_checkpoint_sha256": runtime.metadata["source_checkpoint"]["sha256"],
        "pytorch_version": str(torch.__version__),
        "pillow_version": PIL.__version__,
    }
    (output_dir / "validation-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare pure-Python Model C with a PyTorch reference on Validation only.")
    parser.add_argument("--dataset", type=Path, default=Path("datasets"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/tiny-cnn"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/p4-validation"))
    args = parser.parse_args()
    result = validate(args.dataset, args.model_dir, args.output_dir)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
