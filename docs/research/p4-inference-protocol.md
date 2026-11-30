# P4.1 Inference Protocol

**Status:** COMPLETED — independently reviewed and merged in PR #8  
**Scope:** Frozen P3 Model C only  
**Platform for formal equivalence gate:** Ubuntu 24.04 x86_64  
**Test split:** Reserved; this protocol does not evaluate it

## 1. Source checkpoint

The only accepted source is the P3 frozen checkpoint:

- Platform: Ubuntu x86_64
- Model: C
- Seed: 20261128
- Best epoch: 58
- Parameters: 83,736
- Size: 341,205 bytes
- SHA-256: `fbf479448f20a6b862900639fd9bf90d84d9931f61ced880b56680e76b525516`

The export tool rejects any checkpoint whose size or SHA-256 differs. It also checks the P3 checkpoint format and frozen model/seed/epoch metadata, loads the state dictionary with `strict=True`, and checks the parameter count and finite float32 values.

No retraining, architecture change, quantization, or weight adjustment is permitted.

## 2. Export format

The model is distributed as:

- `models/tiny-cnn/weights.bin`
- `models/tiny-cnn/weights.json`

`weights.bin` stores raw little-endian IEEE-754 float32 values, contiguous in the following order:

1. `conv1.weight`
2. `conv1.bias`
3. `conv2.weight`
4. `conv2.bias`
5. `conv3.weight`
6. `conv3.bias`
7. `fc1.weight`
8. `fc1.bias`
9. `fc2.weight`
10. `fc2.bias`

The JSON manifest records source checkpoint identity, model metadata, preprocessing, architecture, tensor names/shapes/dtypes/offsets/byte counts, per-tensor SHA-256, and the complete binary SHA-256.

Expected raw weight size is `83,736 * 4 = 334,944` bytes.

The exporter is a development-time tool and may use PyTorch. It is not imported by the inference runtime.

## 3. Model architecture

The frozen Model C has the following computation:

- Input: `(3, 24, 64)` RGB CHW.
- Conv2d: 3 → 8, kernel 3, stride 2, padding 1, bias enabled, ReLU.
- Conv2d: 8 → 16, kernel 3, stride 2, padding 1, bias enabled, ReLU.
- Conv2d: 16 → 32, kernel 3, stride 2, padding 1, bias enabled, ReLU.
- Flatten: 32 × 3 × 8 = 768.
- Linear: 768 → 96, bias enabled, ReLU.
- Linear: 96 → 40, bias enabled.
- Reshape: `(4, 10)`.

No BatchNorm, Dropout, softmax, quantization, or post-processing is applied.

## 4. Preprocessing

For each input image:

1. Convert to RGB.
2. Resize to 64 × 24 with Pillow BILINEAR resampling.
3. Convert each channel to float32 using `(255 - pixel) / 255`.
4. Arrange channel-first (CHW).

The four output positions are decoded independently using argmax over ten digit logits. The result is always a four-character ASCII digit string. Do not convert it to an integer; leading zeroes are significant.

## 5. Runtime dependency boundary

The `inference` package may import only Python standard-library modules and Pillow. It must not import or require NumPy, PyTorch, TensorFlow, ONNX Runtime, or another third-party numerical package.

The runtime validates the metadata format, frozen checkpoint identity, binary size and SHA-256, tensor inventory, tensor shapes, offsets, per-tensor SHA-256, and finite values before inference.

## 6. Validation equivalence gate

Run on Ubuntu 24.04 x86_64 with the P3 locked reference environment (Python 3.12.16, PyTorch 2.14.1 CPU Generic, NumPy 2.3.3, Pillow 13.0.0).

The gate uses only the fixed 220-image Validation split:

- Preprocessed float32 tensors must match the P3 preprocessing implementation exactly.
- PyTorch reference logits and pure-Python logits must satisfy `atol=1e-4`, `rtol=1e-5`.
- All 220 decoded predictions must match exactly.
- Reproduced whole-image Validation accuracy must remain 210/220 (95.455%).
- The prediction string must remain four digits, including leading zeroes.
- The report must identify the exact source checkpoint and exported weight hashes.
- The runtime import check must show that importing `inference.runtime` does not import PyTorch or NumPy.

The reference model is reconstructed from the exported float32 tensors and loaded strictly into the unchanged P3 `TinyCaptchaCNN("C")` definition. The export tool separately verifies the original Checkpoint hash and strict state-dictionary load before producing those tensors.

A failed gate blocks P4.2. Do not inspect, predict, or evaluate the Test split as part of P4.1. Do not change the frozen model or thresholds to make the gate pass.

## 7. Commands

Export (development/training environment):

```bash
python tools/export_inference_weights.py \
  --checkpoint /path/to/p3-frozen-best.pt \
  --output-dir models/tiny-cnn
```

Run the independent runtime:

```bash
python -m inference path/to/image.jpg --model-dir models/tiny-cnn
```

Run Validation equivalence (P3 locked environment):

```bash
python tools/validate_inference.py \
  --dataset datasets \
  --model-dir models/tiny-cnn \
  --output-dir outputs/p4-validation
```

Run runtime-only unit tests in a Pillow-only environment:

```bash
python -m unittest discover -s tests -p 'test_inference_runtime.py' -v
```

## 8. Phase boundary

P4.1 ended after the code, exported model, runtime-only tests, formal Validation equivalence, dependency isolation, independent Review, PR #8 merge, and post-merge CI all passed. Merge commit: `009eed057bc9282ddb52214a421214899b7f1ce5`. P4.2 remains a separately authorized phase; it has not started and is not run by these tools or workflows.
