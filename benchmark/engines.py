from __future__ import annotations

import importlib
import importlib.metadata
import io
import hashlib
import os
from pathlib import Path
from typing import Any


class TinyCNNEngine:
    def __init__(self, model_dir: Path):
        from inference.runtime import load_model

        self.model = load_model(model_dir)
        self.metadata = {
            "engine": "tiny-cnn",
            "model_format": self.model.metadata.get("format"),
            "weights_sha256": self.model.metadata.get("weights_sha256"),
            "runtime_dependencies": ["Python standard library", "Pillow"],
        }

    def predict_bytes(self, data: bytes) -> str:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as image:
            return self.model.predict_image(image).text

    def predict(self, image_path: Path) -> str:
        return self.predict_bytes(image_path.read_bytes())


def make_single_thread_session_factory(ort, session_records: list[dict[str, Any]]):
    original_factory = ort.InferenceSession

    def configured_factory(*args: Any, **kwargs: Any):
        if kwargs.get("sess_options") is not None or (len(args) > 1 and args[1] is not None):
            raise RuntimeError("ddddOCR supplied its own SessionOptions; refusing an ambiguous thread configuration")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        if len(args) > 1:
            args = (args[0], options, *args[2:])
            kwargs.pop("sess_options", None)
        else:
            kwargs["sess_options"] = options
        session = original_factory(*args, **kwargs)
        actual = session.get_session_options()
        source = args[0] if args else kwargs.get("path_or_bytes")
        if isinstance(source, (str, os.PathLike)):
            path = Path(source).resolve(strict=True)
            model = {"path": str(path), "bytes": path.stat().st_size}
        elif isinstance(source, bytes):
            model = {"path": None, "bytes": len(source), "sha256": hashlib.sha256(source).hexdigest()}
        else:
            raise RuntimeError("Cannot identify the loaded ONNX model")
        session_records.append({
            "intra_op_num_threads": actual.intra_op_num_threads,
            "inter_op_num_threads": actual.inter_op_num_threads,
            "providers": session.get_providers(),
            "model": model,
        })
        return session

    return original_factory, configured_factory


class DdddOCREngine:
    def __init__(self, expected_version: str):
        import onnxruntime as ort

        actual_version = importlib.metadata.version("ddddocr")
        if actual_version != expected_version:
            raise RuntimeError(f"Expected ddddocr {expected_version}, found {actual_version}")

        session_records: list[dict[str, Any]] = []
        original_factory, configured_factory = make_single_thread_session_factory(ort, session_records)
        # Patch only the ONNX Runtime factory during ddddOCR construction. No ddddOCR
        # source files are changed; its model, preprocessing and decoder remain native.
        ort.InferenceSession = configured_factory
        try:
            ddddocr = importlib.import_module("ddddocr")
            self.ocr = ddddocr.DdddOcr()
        finally:
            ort.InferenceSession = original_factory

        if not session_records:
            raise RuntimeError("No ONNX Runtime session was observed during ddddOCR initialization")
        if any(item["intra_op_num_threads"] != 1 or item["inter_op_num_threads"] != 1 for item in session_records):
            raise RuntimeError("ONNX Runtime single-thread configuration was not applied")
        self.metadata = {
            "engine": f"ddddocr-{expected_version}",
            "ddddocr_version": actual_version,
            "onnxruntime_version": importlib.metadata.version("onnxruntime"),
            "session_options": session_records,
            "native_defaults_preserved_except": ["ONNX Runtime intra_op_num_threads=1", "ONNX Runtime inter_op_num_threads=1"],
        }

    def predict_bytes(self, data: bytes) -> str:
        return self.ocr.classification(data)

    def predict(self, image_path: Path) -> str:
        return self.predict_bytes(image_path.read_bytes())


def load_engine(name: str, model_dir: Path):
    if name == "tiny-cnn":
        return TinyCNNEngine(model_dir)
    if name == "ddddocr-1.4.11":
        return DdddOCREngine("1.4.11")
    if name == "ddddocr-1.6.1":
        return DdddOCREngine("1.6.1")
    raise ValueError(f"Unknown engine: {name}")
