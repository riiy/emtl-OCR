from __future__ import annotations

import hashlib
import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference.runtime import (
    PARAMETER_COUNT,
    SOURCE_CHECKPOINT_BYTES,
    SOURCE_CHECKPOINT_SHA256,
    TENSOR_ORDER,
    TENSOR_SHAPES,
    TinyCNN,
    decode_logits,
    preprocess_image,
)


def _write_zero_model(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    raw = bytes(PARAMETER_COUNT * 4)
    descriptors = []
    offset = 0
    for name in TENSOR_ORDER:
        shape = list(TENSOR_SHAPES[name])
        count = math.prod(shape)
        size = count * 4
        chunk = raw[offset:offset + size]
        descriptors.append({
            "name": name,
            "shape": shape,
            "dtype": "float32",
            "offset": offset,
            "nbytes": size,
            "sha256": hashlib.sha256(chunk).hexdigest(),
        })
        offset += size
    (model_dir / "weights.bin").write_bytes(raw)
    metadata = {
        "format": "emtl-ocr-tiny-cnn-weights-v1",
        "model": "C",
        "seed": 20261128,
        "best_epoch": 58,
        "parameter_count": PARAMETER_COUNT,
        "source_checkpoint": {
            "sha256": SOURCE_CHECKPOINT_SHA256,
            "bytes": SOURCE_CHECKPOINT_BYTES,
            "model": "C",
            "seed": 20261128,
            "best_epoch": 58,
        },
        "weight_encoding": "raw-float32-little-endian",
        "weights_file": "weights.bin",
        "weights_bytes": len(raw),
        "weights_sha256": hashlib.sha256(raw).hexdigest(),
        "tensors": descriptors,
    }
    (model_dir / "weights.json").write_text(json.dumps(metadata), encoding="utf-8")


class InferenceRuntimeTests(unittest.TestCase):
    def test_preprocess_shape_and_inverse_normalization(self):
        white = preprocess_image(Image.new("RGB", (101, 36), "white"))
        black = preprocess_image(Image.new("RGB", (101, 36), "black"))
        self.assertEqual(len(white), 3 * 24 * 64)
        self.assertTrue(all(value == 0.0 for value in white))
        self.assertTrue(all(value == 1.0 for value in black))

    def test_decode_preserves_four_digits_and_leading_zero(self):
        logits = [[0.0] * 10 for _ in range(4)]
        logits[0][0] = 1.0
        logits[1][4] = 1.0
        logits[2][2] = 1.0
        logits[3][7] = 1.0
        self.assertEqual(decode_logits(logits), "0427")

    def test_decode_rejects_invalid_shapes_and_non_finite_values(self):
        with self.assertRaises(ValueError):
            decode_logits([[0.0] * 10] * 3)
        with self.assertRaises(ValueError):
            decode_logits([[0.0] * 9] * 4)
        invalid = [[0.0] * 10 for _ in range(4)]
        invalid[2][5] = float("nan")
        with self.assertRaises(ValueError):
            decode_logits(invalid)

    def test_load_and_predict_with_valid_model(self):
        with tempfile.TemporaryDirectory() as temp:
            model_dir = Path(temp) / "model"
            _write_zero_model(model_dir)
            model = TinyCNN.load(model_dir)
            prediction = model.predict_image(Image.new("RGB", (64, 24), "white"))
            self.assertEqual(prediction.text, "0000")
            self.assertEqual(prediction.digits, (0, 0, 0, 0))
            self.assertEqual(len(prediction.logits), 4)

    def test_repository_frozen_model_loads_and_predicts(self):
        model = TinyCNN.load(ROOT / "models" / "tiny-cnn")
        self.assertEqual(model.metadata["parameter_count"], PARAMETER_COUNT)
        self.assertEqual(model.metadata["weights_bytes"], PARAMETER_COUNT * 4)
        prediction = model.predict_image(Image.new("RGB", (101, 36), (120, 80, 40)))
        self.assertEqual(len(prediction.text), 4)
        self.assertTrue(prediction.text.isascii() and prediction.text.isdigit())

    def test_weights_digest_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            model_dir = Path(temp) / "model"
            _write_zero_model(model_dir)
            corrupted = bytearray((model_dir / "weights.bin").read_bytes())
            corrupted[0] ^= 0x01
            (model_dir / "weights.bin").write_bytes(corrupted)
            with self.assertRaisesRegex(ValueError, "Weights SHA-256 mismatch"):
                TinyCNN.load(model_dir)

    def test_wrong_checkpoint_identity_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            model_dir = Path(temp) / "model"
            _write_zero_model(model_dir)
            metadata_path = model_dir / "weights.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["source_checkpoint"]["sha256"] = "0" * 64
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "approved frozen P3 checkpoint"):
                TinyCNN.load(model_dir)

    def test_runtime_import_does_not_load_torch_or_numpy(self):
        import PIL

        site_packages = str(Path(PIL.__file__).resolve().parent.parent)
        code = (
            f"import sys; sys.path.insert(0, {site_packages!r}); "
            f"sys.path.insert(0, {str(ROOT)!r}); "
            "import inference.runtime; "
            "assert 'torch' not in sys.modules; "
            "assert 'numpy' not in sys.modules"
        )
        subprocess.run([sys.executable, "-S", "-c", code], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
