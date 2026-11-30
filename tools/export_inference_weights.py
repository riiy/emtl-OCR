from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.models import TinyCaptchaCNN, parameter_count

EXPECTED_CHECKPOINT_SHA256 = "fbf479448f20a6b862900639fd9bf90d84d9931f61ced880b56680e76b525516"
EXPECTED_CHECKPOINT_BYTES = 341205
EXPECTED_PARAMETERS = 83736
TENSOR_ORDER = (
    "conv1.weight", "conv1.bias",
    "conv2.weight", "conv2.bias",
    "conv3.weight", "conv3.bias",
    "fc1.weight", "fc1.bias",
    "fc2.weight", "fc2.bias",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_checkpoint(checkpoint_path: Path, output_dir: Path) -> dict:
    if checkpoint_path.stat().st_size != EXPECTED_CHECKPOINT_BYTES:
        raise ValueError("Checkpoint byte count does not match the frozen P3 artifact")
    checkpoint_sha256 = sha256_file(checkpoint_path)
    if checkpoint_sha256 != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA-256 does not match the frozen P3 artifact")

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if payload.get("format") != "emtl-ocr-p3-checkpoint-v1":
        raise ValueError("Unsupported P3 checkpoint format")
    if (
        payload.get("model_name") != "C"
        or payload.get("seed") != 20261128
        or payload.get("epoch") != 58
        or payload.get("model_parameters") != EXPECTED_PARAMETERS
    ):
        raise ValueError("Checkpoint metadata does not match the frozen Model C selection")

    model = TinyCaptchaCNN("C").cpu()
    model.load_state_dict(payload["model_state_dict"], strict=True)
    if parameter_count(model) != EXPECTED_PARAMETERS:
        raise ValueError("Loaded model parameter count mismatch")

    chunks: list[bytes] = []
    descriptors: list[dict] = []
    offset = 0
    for name in TENSOR_ORDER:
        tensor = model.state_dict()[name].detach().cpu().contiguous()
        if tensor.dtype != torch.float32:
            raise ValueError(f"Expected float32 tensor: {name}")
        values = tensor.reshape(-1).tolist()
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError(f"Non-finite value in tensor: {name}")
        chunk = struct.pack("<" + "f" * len(values), *values)
        shape = list(tensor.shape)
        descriptors.append({
            "name": name,
            "shape": shape,
            "dtype": "float32",
            "offset": offset,
            "nbytes": len(chunk),
            "sha256": sha256_bytes(chunk),
        })
        chunks.append(chunk)
        offset += len(chunk)

    weights = b"".join(chunks)
    if len(weights) != EXPECTED_PARAMETERS * 4:
        raise ValueError("Exported weights size does not match parameter count")
    weights_sha256 = sha256_bytes(weights)

    metadata = {
        "format": "emtl-ocr-tiny-cnn-weights-v1",
        "model": "C",
        "seed": 20261128,
        "best_epoch": 58,
        "parameter_count": EXPECTED_PARAMETERS,
        "source_checkpoint": {
            "path": "outputs/p3/ubuntu-x86_64/model-c/seed-20261128/best.pt",
            "bytes": EXPECTED_CHECKPOINT_BYTES,
            "sha256": EXPECTED_CHECKPOINT_SHA256,
            "model": "C",
            "seed": 20261128,
            "best_epoch": 58,
            "validation_accuracy": payload["validation_accuracy"],
            "validation_correct_images": 210,
            "validation_images": 220,
        },
        "architecture": {
            "input_shape": [3, 24, 64],
            "convolution_channels": [3, 8, 16, 32],
            "kernel_size": 3,
            "stride": 2,
            "padding": 1,
            "hidden_features": 96,
            "output_shape": [4, 10],
        },
        "preprocessing": {
            "color_mode": "RGB",
            "resize": [64, 24],
            "resampling": "BILINEAR",
            "normalization": "(255 - pixel) / 255",
            "tensor_layout": "CHW",
            "tensor_dtype": "float32",
        },
        "weight_encoding": "raw-float32-little-endian",
        "weights_file": "weights.bin",
        "weights_bytes": len(weights),
        "weights_sha256": weights_sha256,
        "tensors": descriptors,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    weights_path = output_dir / "weights.bin"
    metadata_path = output_dir / "weights.json"
    weights_tmp = output_dir / "weights.bin.tmp"
    metadata_tmp = output_dir / "weights.json.tmp"
    weights_tmp.write_bytes(weights)
    metadata_tmp.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    weights_tmp.replace(weights_path)
    metadata_tmp.replace(metadata_path)
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description="Export the frozen P3 Model C checkpoint to raw float32 weights.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("models/tiny-cnn"))
    args = parser.parse_args()
    metadata = export_checkpoint(args.checkpoint, args.output_dir)
    print(json.dumps({
        "weights_file": str(args.output_dir / "weights.bin"),
        "weights_bytes": metadata["weights_bytes"],
        "weights_sha256": metadata["weights_sha256"],
        "parameter_count": metadata["parameter_count"],
        "source_checkpoint_sha256": metadata["source_checkpoint"]["sha256"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
