from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

WEIGHTS_FORMAT = "emtl-ocr-tiny-cnn-weights-v1"
SOURCE_CHECKPOINT_SHA256 = "fbf479448f20a6b862900639fd9bf90d84d9931f61ced880b56680e76b525516"
SOURCE_CHECKPOINT_BYTES = 341205
PARAMETER_COUNT = 83736
INPUT_SIZE = (64, 24)
INPUT_SHAPE = (3, 24, 64)
OUTPUT_SHAPE = (4, 10)

TENSOR_SHAPES = {
    "conv1.weight": (8, 3, 3, 3),
    "conv1.bias": (8,),
    "conv2.weight": (16, 8, 3, 3),
    "conv2.bias": (16,),
    "conv3.weight": (32, 16, 3, 3),
    "conv3.bias": (32,),
    "fc1.weight": (96, 768),
    "fc1.bias": (96,),
    "fc2.weight": (40, 96),
    "fc2.bias": (40,),
}
TENSOR_ORDER = tuple(TENSOR_SHAPES)


@dataclass(frozen=True)
class Prediction:
    text: str
    digits: tuple[int, int, int, int]
    logits: tuple[tuple[float, ...], ...]


def _float32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def preprocess_image(image: Image.Image) -> tuple[float, ...]:
    """Match P3 preprocessing: RGB, BILINEAR 64x24, inverse float32 scaling, CHW."""
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL.Image.Image")
    resized = image.convert("RGB").resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    pixels = resized.load()
    planes: list[list[float]] = [[], [], []]
    for y in range(24):
        for x in range(64):
            red, green, blue = pixels[x, y]
            planes[0].append(_float32((255 - red) / 255.0))
            planes[1].append(_float32((255 - green) / 255.0))
            planes[2].append(_float32((255 - blue) / 255.0))
    return tuple(planes[0] + planes[1] + planes[2])


def decode_logits(logits: tuple[tuple[float, ...], ...] | list[list[float]]) -> str:
    if len(logits) != 4:
        raise ValueError("Expected logits for exactly four digit positions")
    digits: list[str] = []
    for position in logits:
        if len(position) != 10:
            raise ValueError("Each digit position must contain exactly 10 logits")
        if not all(math.isfinite(float(value)) for value in position):
            raise ValueError("Logits must contain only finite values")
        digits.append(str(max(range(10), key=lambda digit: position[digit])))
    return "".join(digits)


def _relu(values: list[float]) -> list[float]:
    return [value if value > 0.0 else 0.0 for value in values]


def _conv2d(
    values: list[float],
    weights: tuple[float, ...],
    bias: tuple[float, ...],
    *,
    in_channels: int,
    out_channels: int,
    in_height: int,
    in_width: int,
) -> tuple[list[float], int, int]:
    kernel = 3
    stride = 2
    padding = 1
    out_height = (in_height + 2 * padding - kernel) // stride + 1
    out_width = (in_width + 2 * padding - kernel) // stride + 1
    output = [0.0] * (out_channels * out_height * out_width)
    input_plane = in_height * in_width
    output_plane = out_height * out_width
    kernel_plane = kernel * kernel

    for out_channel in range(out_channels):
        weight_channel_base = out_channel * in_channels * kernel_plane
        output_channel_base = out_channel * output_plane
        channel_bias = bias[out_channel]
        for out_y in range(out_height):
            input_y_base = out_y * stride - padding
            for out_x in range(out_width):
                input_x_base = out_x * stride - padding
                accumulator = channel_bias
                for in_channel in range(in_channels):
                    input_channel_base = in_channel * input_plane
                    weight_kernel_base = weight_channel_base + in_channel * kernel_plane
                    for kernel_y in range(kernel):
                        input_y = input_y_base + kernel_y
                        if input_y < 0 or input_y >= in_height:
                            continue
                        input_row_base = input_channel_base + input_y * in_width
                        weight_row_base = weight_kernel_base + kernel_y * kernel
                        for kernel_x in range(kernel):
                            input_x = input_x_base + kernel_x
                            if 0 <= input_x < in_width:
                                accumulator += (
                                    values[input_row_base + input_x]
                                    * weights[weight_row_base + kernel_x]
                                )
                value = _float32(accumulator)
                if value < 0.0:
                    value = 0.0
                output[output_channel_base + out_y * out_width + out_x] = value

    return output, out_height, out_width


def _linear(
    values: list[float],
    weights: tuple[float, ...],
    bias: tuple[float, ...],
    *,
    in_features: int,
    out_features: int,
    relu: bool,
) -> list[float]:
    output: list[float] = []
    for out_index in range(out_features):
        offset = out_index * in_features
        accumulator = bias[out_index]
        for in_index in range(in_features):
            accumulator += weights[offset + in_index] * values[in_index]
        value = _float32(accumulator)
        if relu and value < 0.0:
            value = 0.0
        output.append(value)
    return output


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_metadata(model_dir: Path) -> tuple[dict[str, Any], bytes]:
    metadata_path = model_dir / "weights.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read model metadata: {metadata_path}") from exc

    if metadata.get("format") != WEIGHTS_FORMAT:
        raise ValueError("Unsupported weights format")
    if metadata.get("model") != "C":
        raise ValueError("Only the frozen Model C checkpoint is supported")
    if metadata.get("parameter_count") != PARAMETER_COUNT:
        raise ValueError("Unexpected model parameter count")

    source = metadata.get("source_checkpoint")
    if not isinstance(source, dict):
        raise ValueError("Missing source checkpoint identity")
    if (
        source.get("sha256") != SOURCE_CHECKPOINT_SHA256
        or source.get("bytes") != SOURCE_CHECKPOINT_BYTES
        or source.get("model") != "C"
        or source.get("seed") != 20261128
        or source.get("best_epoch") != 58
    ):
        raise ValueError("Weights do not identify the approved frozen P3 checkpoint")

    if metadata.get("weight_encoding") != "raw-float32-little-endian":
        raise ValueError("Unsupported weight encoding")
    if metadata.get("weights_file") != "weights.bin":
        raise ValueError("Unexpected weights file name")

    try:
        raw = (model_dir / "weights.bin").read_bytes()
    except OSError as exc:
        raise ValueError("Cannot read weights.bin") from exc

    if len(raw) != metadata.get("weights_bytes"):
        raise ValueError("Weights byte count mismatch")
    if _sha256(raw) != metadata.get("weights_sha256"):
        raise ValueError("Weights SHA-256 mismatch")
    return metadata, raw


class TinyCNN:
    """Pure Python + Pillow inference for the frozen P3 Model C checkpoint."""

    def __init__(self, tensors: dict[str, tuple[float, ...]], metadata: dict[str, Any]):
        self._tensors = tensors
        self.metadata = metadata

    @classmethod
    def load(cls, model_dir: str | Path) -> "TinyCNN":
        directory = Path(model_dir)
        metadata, raw = _load_metadata(directory)
        descriptors = metadata.get("tensors")
        if not isinstance(descriptors, list):
            raise ValueError("Tensor descriptors must be a list")

        if [item.get("name") for item in descriptors] != list(TENSOR_ORDER):
            raise ValueError("Tensor names or order do not match Model C")

        tensors: dict[str, tuple[float, ...]] = {}
        expected_offset = 0
        for descriptor in descriptors:
            if not isinstance(descriptor, dict):
                raise ValueError("Invalid tensor descriptor")
            name = descriptor.get("name")
            if name not in TENSOR_SHAPES:
                raise ValueError(f"Unknown tensor name: {name!r}")
            shape = TENSOR_SHAPES[name]
            count = math.prod(shape)
            byte_count = count * 4
            offset = descriptor.get("offset")
            if descriptor.get("shape") != list(shape):
                raise ValueError(f"Unexpected tensor shape for {name}")
            if descriptor.get("dtype") != "float32":
                raise ValueError(f"Unexpected tensor dtype for {name}")
            if offset != expected_offset or descriptor.get("nbytes") != byte_count:
                raise ValueError(f"Invalid tensor offset or byte count for {name}")
            chunk = raw[offset:offset + byte_count]
            if len(chunk) != byte_count:
                raise ValueError(f"Truncated tensor data for {name}")
            if _sha256(chunk) != descriptor.get("sha256"):
                raise ValueError(f"Tensor SHA-256 mismatch for {name}")
            values = struct.unpack("<" + "f" * count, chunk)
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Non-finite tensor value in {name}")
            tensors[name] = values
            expected_offset += byte_count

        if expected_offset != len(raw) or expected_offset != PARAMETER_COUNT * 4:
            raise ValueError("Tensor inventory does not cover the complete weights file")
        return cls(tensors, metadata)

    def predict_logits(self, image: Image.Image) -> tuple[tuple[float, ...], ...]:
        values = list(preprocess_image(image))
        values, height, width = _conv2d(
            values, self._tensors["conv1.weight"], self._tensors["conv1.bias"],
            in_channels=3, out_channels=8, in_height=24, in_width=64,
        )
        values, height, width = _conv2d(
            values, self._tensors["conv2.weight"], self._tensors["conv2.bias"],
            in_channels=8, out_channels=16, in_height=height, in_width=width,
        )
        values, height, width = _conv2d(
            values, self._tensors["conv3.weight"], self._tensors["conv3.bias"],
            in_channels=16, out_channels=32, in_height=height, in_width=width,
        )
        if (height, width) != (3, 8):
            raise AssertionError("Unexpected Model C convolution output shape")
        values = _linear(
            values, self._tensors["fc1.weight"], self._tensors["fc1.bias"],
            in_features=768, out_features=96, relu=True,
        )
        values = _linear(
            values, self._tensors["fc2.weight"], self._tensors["fc2.bias"],
            in_features=96, out_features=40, relu=False,
        )
        return tuple(tuple(values[position * 10:(position + 1) * 10]) for position in range(4))

    def predict_image(self, image: Image.Image) -> Prediction:
        logits = self.predict_logits(image)
        text = decode_logits(logits)
        return Prediction(text=text, digits=tuple(int(char) for char in text), logits=logits)

    def predict_path(self, image_path: str | Path) -> Prediction:
        with Image.open(image_path) as image:
            return self.predict_image(image)


def load_model(model_dir: str | Path) -> TinyCNN:
    return TinyCNN.load(model_dir)
